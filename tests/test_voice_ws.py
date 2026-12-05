"""纯语音对话 WS 协议测试：句子级流水线 + 播放进度截断（听到才算数）+ 思考期打断。

不依赖真实麦克风/模型/网络：FakeSession 驱动状态机事件，agent/STT/TTS 全 mock，
但 WebSocket 协议、转录落库、打断事实注入走真实代码路径。
"""
import asyncio
import io
import json
import os
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np

_test_data = tempfile.TemporaryDirectory(prefix='robot-ws-tests-')
os.environ.setdefault('ROBOT_DATA_DIR', _test_data.name)
os.environ.setdefault('ROBOT_LLM_API_KEY', '')
from fastapi.testclient import TestClient
from app.main import (app, agent, voice, llm, heard_text, interrupted_notes, interjection_relevant,
                      STUDY_MODE_PRINCIPLE, study_related)
from app import agent_store, bailian, identity, realtime, speaker, study
from app.config import settings
from app.db import init_db, list_turns, list_events
from app.harness import explicit_confirmation
from app.voice import split_sentences


def make_wav(seconds=0.1, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b'\x00\x00' * int(seconds * rate))
    return buf.getvalue()


class FakeSession:
    """按脚本回放 accept() 事件；set_state 映射与真实 VoiceSession 一致。"""

    def __init__(self, script):
        self.script = script
        self.calls = 0
        self.state = 'idle'
        self.engaged = False

    def accept(self, samples):
        i = self.calls
        self.calls += 1
        events = self.script[i] if i < len(self.script) else []
        for ev in events:
            if ev['type'] in ('wake', 'barge_in'):
                self.engaged = True
                self.state = 'capturing'
            elif ev['type'] == 'endpoint':
                self.state = 'processing'
        return events

    def set_state(self, state):
        if state == 'listening':
            self.state = 'engaged_listening' if self.engaged else 'idle'
        else:
            self.state = state

    def disengage(self):
        self.engaged = False
        self.state = 'idle'

    def reject_barge(self):
        self.state = 'speaking'


def endpoint_event():
    return [{'type': 'endpoint', 'pcm': np.zeros(1600, dtype=np.float32)}]


class SplitSentencesTests(unittest.TestCase):
    def test_basic_split(self):
        self.assertEqual(split_sentences('这是第一句话。这是第二句话。'), ['这是第一句话。', '这是第二句话。'])

    def test_short_fragment_not_split(self):
        # 与前端同口径：不足 5 字符的碎句不单独切
        self.assertEqual(split_sentences('好。我是阿伴。'), ['好。我是阿伴。'])

    def test_tail_without_punctuation(self):
        self.assertEqual(split_sentences('这是第一句话。尾巴'), ['这是第一句话。', '尾巴'])

    def test_no_punctuation_whole(self):
        self.assertEqual(split_sentences('你好呀'), ['你好呀'])

    def test_empty(self):
        self.assertEqual(split_sentences(''), [])
        self.assertEqual(split_sentences('   '), [])


class HeardTextTests(unittest.TestCase):
    def setUp(self):
        self.turn = {'sentences': ['一二三。', '四五六。'], 'durations': [1.0, 1.0],
                     'reply': '一二三。四五六。'}

    def test_full_played(self):
        self.assertEqual(heard_text(self.turn, 2, 0), '一二三。四五六。')

    def test_partial_within_sentence(self):
        self.assertEqual(heard_text(self.turn, 1, 0.5), '一二三。四五')

    def test_nothing_played(self):
        self.assertEqual(heard_text(self.turn, 0, 0), '')
        self.assertEqual(heard_text(None, 0, 0), '')

    def test_missing_progress_fields(self):
        self.assertEqual(heard_text(self.turn, None, None), '')
        self.assertEqual(heard_text(self.turn, 1, None), '一二三。')

    def test_clamped(self):
        self.assertEqual(heard_text(self.turn, 99, 0), '一二三。四五六。')
        self.assertEqual(heard_text(self.turn, -1, 0), '')
        self.assertEqual(heard_text(self.turn, 0, 5), '一二三。')

    def test_duration_not_yet_known(self):
        turn = {'sentences': ['一二三。', '四五六。'], 'durations': [1.0], 'reply': '一二三。四五六。'}
        self.assertEqual(heard_text(turn, 1, 0.5), '一二三。')


class VoiceWsTests(unittest.TestCase):
    def setUp(self):
        # 每用例独立临时库：部分套件运行时 config 可能已绑定生产 data_dir，
        # 不隔离 DB_PATH 会把测试数据写进生产库（2026-12-05 实测教训）
        self.tmp = tempfile.TemporaryDirectory(prefix='robot-ws-case-')
        self.addCleanup(self.tmp.cleanup)
        p = patch('app.db.DB_PATH', Path(self.tmp.name) / 'robot.db')
        p.start()
        self.addCleanup(p.stop)
        init_db()
        agent_store.init_agent_db()
        study.init_study_db()  # .env 可能开着 study_enabled：闸门每轮都查会话表
        self.client = TestClient(app, headers={'X-Robot-Client': 'test'})
        interrupted_notes.clear()
        self.session = 'ws-test-' + self._testMethodName
        self.scope = identity.current(self.session)['scope_key']

    def _patches(self, fake, run_mock):
        return [
            patch.object(realtime.RealtimeVoiceService, 'available', return_value=True),
            patch.object(realtime.RealtimeVoiceService, 'create_session', return_value=fake),
            patch.object(speaker.voiceprint, 'available', return_value=False),
            patch.object(bailian, 'stt_transcribe', return_value='你好'),
            patch.object(voice, 'synthesize', return_value=make_wav(0.1)),
            patch.object(agent, 'run', new=run_mock),
        ]

    def test_sentence_pipeline_and_playback_truncation(self):
        """逐句下发；打断后转录只记听到的部分，下一轮注入"没听到什么"。"""
        fake = FakeSession([endpoint_event(), endpoint_event()])
        run_mock = AsyncMock(side_effect=[
            {'reply': '这是第一句话。这是第二句话。', 'drafts': []},
            {'reply': '好的。', 'drafts': []},
        ])
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._patches(fake, run_mock):
                p.start()
                self.addCleanup(p.stop)
            self.assertEqual(ws.receive_json()['type'], 'ready')
            ws.send_bytes(b'\x00\x00' * 1600)
            self.assertEqual(ws.receive_json()['type'], 'state')  # thinking
            self.assertEqual(ws.receive_json()['type'], 'transcript')
            reply = ws.receive_json()
            self.assertEqual(reply['type'], 'reply')
            self.assertEqual(reply['text'], '这是第一句话。这是第二句话。')
            chunks = ws.receive_json()
            self.assertEqual(chunks, {'type': 'reply_audio', 'chunks': 2})
            self.assertEqual(ws.receive_json()['state'], 'speaking')
            self.assertIsInstance(ws.receive_bytes(), bytes)
            self.assertIsInstance(ws.receive_bytes(), bytes)
            # 第一句播完、第二句播到一半（0.05s/0.1s）时被打断
            ws.send_json({'type': 'playback_done', 'played_chunks': 1, 'partial_seconds': 0.05})
            self.assertEqual(ws.receive_json()['type'], 'state')  # back_to_listening
            turns = list_turns(self.scope)
            self.assertEqual(turns[-2]['text'], '你好')
            self.assertEqual(turns[-1]['text'], '这是第一句话。这是第')
            note = interrupted_notes.get(self.session)
            self.assertEqual(note, {'heard': '这是第一句话。这是第', 'not_heard': '二句话。'})
            interrupted = [e for e in list_events() if e['type'] == 'reply_interrupted']
            self.assertEqual(interrupted[0]['payload']['trigger'], 'stop')
            self.assertEqual(interrupted[0]['payload']['not_heard_chars'], len('二句话。'))
            # 下一轮：打断事实必须进模型上下文，且只用一次
            ws.send_bytes(b'\x00\x00' * 1600)
            self.assertEqual(ws.receive_json()['type'], 'state')
            self.assertEqual(ws.receive_json()['type'], 'transcript')
            ws.receive_json()  # reply
            ws.receive_json()  # reply_audio
            ws.receive_json()  # speaking
            ws.receive_bytes()
            ws.send_json({'type': 'playback_done', 'played_chunks': 1, 'partial_seconds': 0})
            ws.receive_json()
            extra = run_mock.call_args_list[1].kwargs.get('extra_app_state')
            self.assertEqual(extra, {'interrupted_last_reply': {'heard': '这是第一句话。这是第', 'not_heard': '二句话。'}})
            self.assertNotIn(self.session, interrupted_notes)
            self.assertEqual(list_turns(self.scope)[-1]['text'], '好的。')

    def test_full_playback_records_whole_reply(self):
        fake = FakeSession([endpoint_event()])
        run_mock = AsyncMock(return_value={'reply': '这是第一句话。这是第二句话。', 'drafts': []})
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._patches(fake, run_mock):
                p.start()
                self.addCleanup(p.stop)
            ws.receive_json()  # ready
            ws.send_bytes(b'\x00\x00' * 1600)
            for _ in range(5):
                ws.receive_json()
            ws.receive_bytes()
            ws.receive_bytes()
            ws.send_json({'type': 'playback_done', 'played_chunks': 2, 'partial_seconds': 0})
            ws.receive_json()
            self.assertEqual(list_turns(self.scope)[-1]['text'], '这是第一句话。这是第二句话。')
            self.assertNotIn(self.session, interrupted_notes)

    def _natural_barge_patches(self, fake, run_mock, identify_result, enrolled=True):
        ps = self._patches(fake, run_mock)
        ps += [
            patch.object(speaker.voiceprint, 'available', return_value=True),
            patch.object(speaker.voiceprint, 'enrolled', return_value=enrolled),
            patch.object(speaker.voiceprint, 'identify',
                         **({'side_effect': identify_result} if callable(identify_result)
                            else {'return_value': identify_result})),
        ]
        return ps

    def _run_natural_barge_turn(self, ws, fake):
        """走完一轮到 speaking，再喂音频触发 duck+自然打断；返回收到的消息类型序列。"""
        self.assertEqual(ws.receive_json()['type'], 'ready')
        ws.send_bytes(b'\x00\x00' * 1600)
        types = []
        for _ in range(5):
            types.append(ws.receive_json()['type'])
        ws.receive_bytes()
        ws.receive_bytes()
        ws.send_bytes(b'\x00\x00' * 1600)  # 说话期直接开口（自然打断脚本）
        return types

    def test_natural_barge_rejected_by_voiceprint(self):
        """声纹否决：只 duck→unduck，不停播、不取消在途任务、不发 barge_in。"""
        fake = FakeSession([endpoint_event(),
                            [{'type': 'duck'}, {'type': 'barge_in', 'natural': True,
                                                'pcm': np.zeros(16000, dtype=np.float32)}]])
        run_mock = AsyncMock(return_value={'reply': '这是第一句话。这是第二句话。', 'drafts': []})

        def identify(samples, threshold=0.55):
            # 轮级声纹辨认（0.1s 测试音频）认出家人放行；打断闸门（1s 预缓冲）否决
            if len(samples) >= 16000:
                return None
            return {'person_id': 1, 'name': '爸爸', 'score': 0.9}

        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._natural_barge_patches(fake, run_mock, identify):
                p.start()
                self.addCleanup(p.stop)
            self._run_natural_barge_turn(ws, fake)
            self.assertEqual(ws.receive_json()['type'], 'duck')
            self.assertEqual(ws.receive_json()['type'], 'unduck')
            self.assertEqual(fake.state, 'speaking')  # 回滚，播放继续
            # 自然播完照常结算全文
            ws.send_json({'type': 'playback_done', 'played_chunks': 2, 'partial_seconds': 0})
            self.assertEqual(ws.receive_json()['type'], 'state')
            self.assertEqual(list_turns(self.scope)[-1]['text'], '这是第一句话。这是第二句话。')
            self.assertNotIn(self.session, interrupted_notes)
            self.assertTrue(any(e['type'] == 'barge_rejected' for e in list_events()))

    def test_natural_barge_accepted_by_voiceprint(self):
        """声纹放行：barge_in 停播，按实际进度截断转录。"""
        fake = FakeSession([endpoint_event(),
                            [{'type': 'duck'}, {'type': 'barge_in', 'natural': True,
                                                'pcm': np.zeros(16000, dtype=np.float32)}]])
        run_mock = AsyncMock(return_value={'reply': '这是第一句话。这是第二句话。', 'drafts': []})
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._natural_barge_patches(fake, run_mock, {'person_id': 1, 'name': '爸爸', 'score': 0.9}):
                p.start()
                self.addCleanup(p.stop)
            self._run_natural_barge_turn(ws, fake)
            self.assertEqual(ws.receive_json()['type'], 'duck')
            self.assertEqual(ws.receive_json()['type'], 'barge_in')
            ws.send_json({'type': 'playback_done', 'played_chunks': 1, 'partial_seconds': 0})
            ws.send_json({'type': 'stop'})  # 打断后已在 capturing，用 stop 收口同步
            self.assertEqual(ws.receive_json()['type'], 'state')
            self.assertEqual(list_turns(self.scope)[-1]['text'], '这是第一句话。')
            self.assertEqual(interrupted_notes.get(self.session),
                             {'heard': '这是第一句话。', 'not_heard': '这是第二句话。'})
            interrupted = [e for e in list_events() if e['type'] == 'reply_interrupted']
            self.assertEqual(interrupted[0]['payload']['trigger'], 'natural')

    def test_natural_barge_without_voiceprint_enrolled(self):
        """未录入声纹：闸门跳过，自然打断直接生效（优雅降级）。"""
        fake = FakeSession([endpoint_event(),
                            [{'type': 'barge_in', 'natural': True,
                              'pcm': np.zeros(16000, dtype=np.float32)}]])
        run_mock = AsyncMock(return_value={'reply': '这是第一句话。这是第二句话。', 'drafts': []})
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._natural_barge_patches(fake, run_mock, None, enrolled=False):
                p.start()
                self.addCleanup(p.stop)
            self._run_natural_barge_turn(ws, fake)
            self.assertEqual(ws.receive_json()['type'], 'barge_in')
            ws.send_json({'type': 'playback_done', 'played_chunks': 0, 'partial_seconds': 0})
            ws.send_json({'type': 'stop'})
            self.assertEqual(ws.receive_json()['type'], 'state')
            self.assertEqual(interrupted_notes.get(self.session),
                             {'heard': '', 'not_heard': '这是第一句话。这是第二句话。'})

    def _bind_person(self, name):
        from app.db import connection
        with connection() as c:
            c.execute("INSERT INTO people(name,created_at) VALUES(?,?)", (name, '2026-01-01T00:00:00+08:00'))
            pid = c.execute("SELECT id FROM people WHERE name=?", (name,)).fetchone()['id']
        identity.select(self.session, pid, 'manual')
        return pid

    def _interjection_patches(self, fake, run_mock, identify_result, verdict=None, stt='先写完作业再玩'):
        ps = self._patches(fake, run_mock)
        ps += [
            patch.object(speaker.voiceprint, 'available', return_value=True),
            patch.object(speaker.voiceprint, 'enrolled', return_value=True),
            patch.object(speaker.voiceprint, 'identify', return_value=identify_result),
            patch.object(bailian, 'stt_transcribe', return_value=stt),
        ]
        if verdict is not None:
            ps += [patch.object(llm, '_client', object()),  # enabled=True，走真实判定路径
                   patch.object(llm, 'stream_messages', return_value=iter([verdict]))]
        return ps

    def test_family_interjection_same_topic_joins(self):
        """家人插话+话题相关：加入当前对话，转录/模型上下文标注是谁说的。"""
        pid = self._bind_person('爸爸-' + self._testMethodName)
        fake = FakeSession([endpoint_event()])
        run_mock = AsyncMock(return_value={'reply': '好的。', 'drafts': []})
        mom = {'person_id': pid + 100, 'name': '妈妈', 'score': 0.9}
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._interjection_patches(fake, run_mock, mom, verdict='相关'):
                p.start()
                self.addCleanup(p.stop)
            ws.receive_json()  # ready
            ws.send_bytes(b'\x00\x00' * 1600)
            ws.receive_json()  # thinking
            transcript = ws.receive_json()
            self.assertEqual(transcript['text'], '妈妈（插话）：先写完作业再玩')
            ws.receive_json()  # reply
            ws.receive_json()  # reply_audio
            ws.receive_json()  # speaking
            ws.receive_bytes()
            ws.send_json({'type': 'playback_done', 'played_chunks': 1, 'partial_seconds': 0})
            ws.receive_json()
            self.assertEqual(run_mock.call_args.args[1], '妈妈（插话）：先写完作业再玩')
            self.assertEqual(run_mock.call_args.kwargs.get('extra_app_state'), {'interjection_speaker': '妈妈'})
            scope = identity.current(self.session)['scope_key']
            self.assertEqual(list_turns(scope)[-2]['text'], '妈妈（插话）：先写完作业再玩')
            joined = [e for e in list_events() if e['type'] == 'interjection_joined']
            self.assertEqual(joined[0]['payload']['speaker'], '妈妈')

    def test_family_interjection_off_topic_ignored(self):
        """家人插话+话题无关：不回应、不进对话、不调模型。"""
        pid = self._bind_person('爸爸-' + self._testMethodName)
        fake = FakeSession([endpoint_event()])
        run_mock = AsyncMock(return_value={'reply': '不该出现。', 'drafts': []})
        mom = {'person_id': pid + 100, 'name': '妈妈', 'score': 0.9}
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._interjection_patches(fake, run_mock, mom, verdict='不相关', stt='晚上吃什么'):
                p.start()
                self.addCleanup(p.stop)
            ws.receive_json()  # ready
            ws.send_bytes(b'\x00\x00' * 1600)
            ws.receive_json()  # thinking
            ignored = ws.receive_json()
            self.assertEqual(ignored['type'], 'ignored')
            self.assertEqual(ignored['reason'], 'off_topic')
            self.assertEqual(ignored['speaker'], '妈妈')
            ws.receive_json()  # back_to_listening
            run_mock.assert_not_called()
            scope = identity.current(self.session)['scope_key']
            self.assertEqual(list_turns(scope), [])
            self.assertTrue(any(e['type'] == 'interjection_ignored' for e in list_events()))

    def test_stranger_ignored_before_stt(self):
        """非家人：云端识别之前就过滤（隐私边界：陌生人音频不上云）。"""
        self._bind_person('爸爸-' + self._testMethodName)
        fake = FakeSession([endpoint_event()])
        run_mock = AsyncMock()
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._interjection_patches(fake, run_mock, None):
                p.start()
                self.addCleanup(p.stop)
            with patch.object(bailian, 'stt_transcribe', side_effect=AssertionError('陌生人音频不应送云端识别')):
                ws.receive_json()  # ready
                ws.send_bytes(b'\x00\x00' * 1600)
                ws.receive_json()  # thinking
                ignored = ws.receive_json()
                self.assertEqual(ignored['type'], 'ignored')
                self.assertEqual(ignored['reason'], 'not_me')
                ws.receive_json()
            run_mock.assert_not_called()

    def test_current_speaker_skips_topic_gate(self):
        """当前成员本人说话：不触发话题判定（本人随时可以换话题）。"""
        pid = self._bind_person('爸爸-' + self._testMethodName)
        fake = FakeSession([endpoint_event()])
        run_mock = AsyncMock(return_value={'reply': '好的。', 'drafts': []})
        dad = {'person_id': pid, 'name': '爸爸', 'score': 0.95}
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._interjection_patches(fake, run_mock, dad, stt='换个话题聊天气'):
                p.start()
                self.addCleanup(p.stop)
            with patch.object(llm, 'stream_messages', side_effect=AssertionError('本人说话不应触发话题判定')):
                ws.receive_json()  # ready
                ws.send_bytes(b'\x00\x00' * 1600)
                ws.receive_json()  # thinking
                transcript = ws.receive_json()
                self.assertEqual(transcript['text'], '换个话题聊天气')
                ws.receive_json()  # reply
                ws.receive_json()  # reply_audio
                ws.receive_json()  # speaking
                ws.receive_bytes()
                ws.send_json({'type': 'playback_done', 'played_chunks': 1, 'partial_seconds': 0})
                ws.receive_json()
            self.assertEqual(run_mock.call_args.args[1], '换个话题聊天气')
            self.assertIsNone(run_mock.call_args.kwargs.get('extra_app_state'))

    def test_interjection_cannot_confirm_draft(self):
        """安全：带插话标注的'确认'不命中整句确认集合，家人不能替当前成员确认提醒。"""
        self.assertFalse(explicit_confirmation('妈妈（插话）：确认'))
        self.assertFalse(explicit_confirmation('妈妈（插话）：好的'))
        self.assertTrue(explicit_confirmation('确认'))

    def _study_patches(self, fake, run_mock, verdict, stt_text):
        ps = self._patches(fake, run_mock)
        ps += [
            patch.object(settings, 'study_enabled', True),
            patch.object(speaker.voiceprint, 'available', return_value=False),
            patch.object(bailian, 'stt_transcribe', return_value=stt_text),
            patch.object(llm, '_client', object()),  # enabled=True，走真实判定路径
            patch.object(llm, 'stream_messages', return_value=iter([verdict])),
        ]
        return ps

    def _consume_reply(self, ws):
        reply = ws.receive_json()
        self.assertEqual(reply['type'], 'reply')
        chunks = ws.receive_json()
        self.assertEqual(chunks['type'], 'reply_audio')
        ws.receive_json()  # speaking
        for _ in range(chunks['chunks']):
            ws.receive_bytes()
        ws.send_json({'type': 'playback_done', 'played_chunks': chunks['chunks'], 'partial_seconds': 0})
        ws.receive_json()  # state
        return reply

    def test_study_mode_offtopic_principle_to_model_and_logged(self):
        """学习时间聊无关的：原则指令进模型（怎么督促由模型按上下文决定），
        判定器后台只记分心，不拦内容。"""
        pid = self._bind_person('孩子-' + self._testMethodName)
        study.init_study_db()
        sess = study.start_session(pid)
        fake = FakeSession([endpoint_event()])
        run_mock = AsyncMock(return_value={'reply': '故事先存起来，写完这页我陪你。', 'drafts': []})
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._study_patches(fake, run_mock, '不相关', '给我讲个故事'):
                p.start()
                self.addCleanup(p.stop)
            ws.receive_json()  # ready
            ws.send_bytes(b'\x00\x00' * 1600)
            ws.receive_json()  # thinking
            self.assertEqual(ws.receive_json()['text'], '给我讲个故事')
            reply = self._consume_reply(ws)
            self.assertEqual(reply['text'], '故事先存起来，写完这页我陪你。')
            extra = run_mock.call_args.kwargs.get('extra_app_state')
            self.assertEqual(extra['app_instruction'], STUDY_MODE_PRINCIPLE)
            self.assertEqual(extra['study_mode']['本次会话分心次数'], 0)
            for _ in range(40):  # 后台分心记录是并行任务，等它落库
                if study.offtopic_count(sess['id']) >= 1:
                    break
                time.sleep(0.05)
            self.assertEqual(study.offtopic_count(sess['id']), 1)
            mirror = [e for e in list_events() if e['type'] == 'study_offtopic']
            self.assertEqual(mirror[0]['payload']['person_id'], pid)

    def test_study_mode_offtopic_count_in_context(self):
        """分心次数作为状态事实进上下文：模型据此自己升级'小目标'（原则里有），
        不再是罐头话术。"""
        pid = self._bind_person('孩子-' + self._testMethodName)
        study.init_study_db()
        sess = study.start_session(pid)
        study.record_offtopic(sess['id'], '玩1')
        study.record_offtopic(sess['id'], '玩2')
        fake = FakeSession([endpoint_event()])
        run_mock = AsyncMock(return_value={'reply': '我们定个小目标好不好？', 'drafts': []})
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._study_patches(fake, run_mock, '不相关', '陪我玩游戏'):
                p.start()
                self.addCleanup(p.stop)
            ws.receive_json()
            ws.send_bytes(b'\x00\x00' * 1600)
            ws.receive_json()
            ws.receive_json()
            self._consume_reply(ws)
            extra = run_mock.call_args.kwargs.get('extra_app_state')
            self.assertEqual(extra['study_mode']['本次会话分心次数'], 2)
            self.assertIn('小目标', extra['app_instruction'])

    def test_study_mode_study_question_answers_normally(self):
        """学习相关问题：照常进模型回答（带学习原则，不矛盾）。"""
        pid = self._bind_person('孩子-' + self._testMethodName)
        study.init_study_db()
        study.start_session(pid)
        fake = FakeSession([endpoint_event()])
        run_mock = AsyncMock(return_value={'reply': '三七二十一。', 'drafts': []})
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._study_patches(fake, run_mock, '相关', '三七等于多少'):
                p.start()
                self.addCleanup(p.stop)
            ws.receive_json()
            ws.send_bytes(b'\x00\x00' * 1600)
            ws.receive_json()
            ws.receive_json()
            reply = self._consume_reply(ws)
            self.assertEqual(reply['text'], '三七二十一。')
            self.assertEqual(run_mock.call_args.args[1], '三七等于多少')

    def test_study_mode_break_phase_allows_chat(self):
        """休息阶段：可以聊，不带学习指令、不触发判定。"""
        pid = self._bind_person('孩子-' + self._testMethodName)
        study.init_study_db()
        sess = study.start_session(pid)
        study.pause_session(sess['id'])
        fake = FakeSession([endpoint_event()])
        run_mock = AsyncMock(return_value={'reply': '好呀，聊点什么？', 'drafts': []})
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._study_patches(fake, run_mock, '不相关', '给我讲个故事'):
                p.start()
                self.addCleanup(p.stop)
            with patch.object(llm, 'stream_messages', side_effect=AssertionError('休息阶段不应触发学习判定')):
                ws.receive_json()
                ws.send_bytes(b'\x00\x00' * 1600)
                ws.receive_json()
                ws.receive_json()
                reply = self._consume_reply(ws)
                self.assertEqual(reply['text'], '好呀，聊点什么？')
            run_mock.assert_called_once()
            self.assertIsNone(run_mock.call_args.kwargs.get('extra_app_state'))

    def test_barge_in_during_processing_cancels_model(self):
        """思考期（模型还在跑）喊唤醒词：取消在途生成，不落任何 assistant 转录。"""
        fake = FakeSession([endpoint_event(), [{'type': 'barge_in'}]])
        cancelled = []
        started = threading.Event()

        async def slow_run(*args, **kwargs):
            started.set()
            try:
                await asyncio.sleep(5)
                return {'reply': '不该被听到。', 'drafts': []}
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._patches(fake, slow_run):
                p.start()
                self.addCleanup(p.stop)
            ws.receive_json()  # ready
            ws.send_bytes(b'\x00\x00' * 1600)
            self.assertEqual(ws.receive_json()['type'], 'state')  # thinking
            self.assertEqual(ws.receive_json()['type'], 'transcript')
            self.assertTrue(started.wait(5), '模型任务未开跑')
            ws.send_bytes(b'\x00\x00' * 1600)  # 思考期喊唤醒词
            self.assertEqual(ws.receive_json()['type'], 'barge_in')
            ws.send_json({'type': 'playback_done', 'played_chunks': 0, 'partial_seconds': 0})
            ws.send_json({'type': 'stop'})
            self.assertEqual(ws.receive_json()['type'], 'state')
            self.assertEqual(cancelled, [True])
            turns = list_turns(self.scope)
            self.assertEqual(turns[-1]['text'], '你好')
            self.assertFalse(any(t['role'] == 'assistant' for t in turns))
            self.assertNotIn(self.session, interrupted_notes)


class InterjectionJudgeTests(unittest.IsolatedAsyncioTestCase):
    """话题判定：'不相关'先于'相关'匹配；异常/超时/未配置一律保守接收（fail-open）。"""

    async def test_verdict_parsing(self):
        with patch('app.main.list_turns', return_value=[]), patch.object(llm, '_client', object()):
            with patch.object(llm, 'stream_messages', return_value=iter(['不相关'])):
                self.assertFalse(await interjection_relevant('s', '晚上吃什么'))
            with patch.object(llm, 'stream_messages', return_value=iter(['相关'])):
                self.assertTrue(await interjection_relevant('s', '作业写完了'))
            with patch.object(llm, 'stream_messages', return_value=iter(['嗯'])):
                self.assertTrue(await interjection_relevant('s', 'x'))

    async def test_fail_open_on_error_and_unconfigured(self):
        with patch('app.main.list_turns', return_value=[]), patch.object(llm, '_client', object()):
            with patch.object(llm, 'stream_messages', side_effect=RuntimeError('模型不可用')):
                self.assertTrue(await interjection_relevant('s', 'x'))
        with patch.object(llm, '_client', None):
            self.assertTrue(await interjection_relevant('s', 'x'))


class StudyGateUnitTests(unittest.IsolatedAsyncioTestCase):
    async def test_study_related_parsing_fail_open(self):
        with patch('app.main.list_turns', return_value=[]), patch.object(llm, '_client', object()):
            with patch.object(llm, 'stream_messages', return_value=iter(['不相关'])):
                self.assertFalse(await study_related('s', '给我讲个故事'))
            with patch.object(llm, 'stream_messages', return_value=iter(['相关'])):
                self.assertTrue(await study_related('s', '三七等于多少'))
            with patch.object(llm, 'stream_messages', side_effect=RuntimeError('模型不可用')):
                self.assertTrue(await study_related('s', 'x'))  # 误督促比多答一句更伤


if __name__ == '__main__':
    unittest.main()
