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
import unittest
import wave
from unittest.mock import AsyncMock, patch

import numpy as np

_test_data = tempfile.TemporaryDirectory(prefix='robot-ws-tests-')
os.environ.setdefault('ROBOT_DATA_DIR', _test_data.name)
os.environ.setdefault('ROBOT_LLM_API_KEY', '')
from fastapi.testclient import TestClient
from app.main import app, agent, voice, heard_text, interrupted_notes
from app import agent_store, bailian, identity, realtime, speaker
from app.db import init_db, list_turns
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
        init_db()
        agent_store.init_agent_db()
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

    def _natural_barge_patches(self, fake, run_mock, verify_result, enrolled=True):
        ps = self._patches(fake, run_mock)
        ps += [
            patch.object(speaker.voiceprint, 'available', return_value=True),
            patch.object(speaker.voiceprint, 'enrolled', return_value=enrolled),
            patch.object(speaker.voiceprint, 'verify',
                         **({'side_effect': verify_result} if callable(verify_result)
                            else {'return_value': verify_result})),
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

        def verify(scope, samples, threshold=0.55):
            # 轮级声纹过滤（整句 0.1s 测试音频）放行；打断闸门（1s 预缓冲）否决
            if len(samples) >= 16000:
                return {'enrolled': True, 'ok': False, 'score': 0.2}
            return {'enrolled': True, 'ok': True, 'score': 0.9}

        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._natural_barge_patches(fake, run_mock, verify):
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

    def test_natural_barge_accepted_by_voiceprint(self):
        """声纹放行：barge_in 停播，按实际进度截断转录。"""
        fake = FakeSession([endpoint_event(),
                            [{'type': 'duck'}, {'type': 'barge_in', 'natural': True,
                                                'pcm': np.zeros(16000, dtype=np.float32)}]])
        run_mock = AsyncMock(return_value={'reply': '这是第一句话。这是第二句话。', 'drafts': []})
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._natural_barge_patches(fake, run_mock, {'enrolled': True, 'ok': True, 'score': 0.9}):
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

    def test_natural_barge_without_voiceprint_enrolled(self):
        """未录入声纹：闸门跳过，自然打断直接生效（优雅降级）。"""
        fake = FakeSession([endpoint_event(),
                            [{'type': 'barge_in', 'natural': True,
                              'pcm': np.zeros(16000, dtype=np.float32)}]])
        run_mock = AsyncMock(return_value={'reply': '这是第一句话。这是第二句话。', 'drafts': []})
        with self.client.websocket_connect('/ws/voice?session_id=' + self.session) as ws:
            for p in self._natural_barge_patches(fake, run_mock, {'enrolled': False, 'ok': True}, enrolled=False):
                p.start()
                self.addCleanup(p.stop)
            self._run_natural_barge_turn(ws, fake)
            self.assertEqual(ws.receive_json()['type'], 'barge_in')
            ws.send_json({'type': 'playback_done', 'played_chunks': 0, 'partial_seconds': 0})
            ws.send_json({'type': 'stop'})
            self.assertEqual(ws.receive_json()['type'], 'state')
            self.assertEqual(interrupted_notes.get(self.session),
                             {'heard': '', 'not_heard': '这是第一句话。这是第二句话。'})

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


if __name__ == '__main__':
    unittest.main()
