"""纯语音对话引擎单测：用 sherpa-onnx 自带测试词+测试 wav 驱动状态机，不依赖真实麦克风。

模型/依赖缺失时整体跳过（与 vision 优雅降级一致）。
"""
import unittest
import wave
from datetime import timedelta
from pathlib import Path

import numpy as np

from app import realtime

MD = realtime.model_dir()
KWS = realtime.kws_dir()
HAVE = realtime.RealtimeVoiceService().available()


def _readwav(p):
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def _test_spotter():
    import sherpa_onnx
    return sherpa_onnx.KeywordSpotter(
        tokens=str(KWS / "tokens.txt"),
        encoder=str(KWS / "encoder-epoch-99-avg-1-chunk-16-left-64.onnx"),
        decoder=str(KWS / "decoder-epoch-99-avg-1-chunk-16-left-64.onnx"),
        joiner=str(KWS / "joiner-epoch-99-avg-1-chunk-16-left-64.onnx"),
        keywords_file=str(KWS / "test_wavs" / "test_keywords.txt"),
        keywords_threshold=0.25, keywords_score=1.0, num_threads=2)


def _test_vad():
    import sherpa_onnx
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(MD / "silero_vad.onnx")
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.5
    cfg.silero_vad.min_speech_duration = 0.25
    cfg.silero_vad.window_size = 512
    cfg.sample_rate = 16000
    cfg.num_threads = 1
    return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)


@unittest.skipUnless(HAVE, "需要 sherpa-onnx 与 KWS/VAD 模型")
class RealtimeEngineTests(unittest.TestCase):
    def _feed(self, sess, samples):
        events = []
        for i in range(0, len(samples), 1600):
            events.extend(sess.accept(samples[i:i + 1600]))
        return events

    def test_wake_then_endpoint(self):
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        s = _readwav(KWS / "test_wavs" / "3.wav")
        s = np.concatenate([s, np.zeros(int(1.5 * 16000), dtype=np.float32)])
        # 3.wav 中段有停顿：喂到首个 endpoint 即停（其后继续说话会合法触发自然打断）
        events = self._feed_until(sess, s, "endpoint")
        types = [e["type"] for e in events]
        self.assertIn("wake", types)
        self.assertIn("endpoint", types)
        ep = next(e for e in events if e["type"] == "endpoint")
        self.assertGreater(len(ep["pcm"]) / 16000, 0.6)
        self.assertEqual(sess.state, "processing")

    def test_processing_ignores_non_wake_audio(self):
        # 思考/合成期间非唤醒音频（噪声/静音）不产生事件，也不做 VAD 收录
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        sess.set_state("processing")
        self.assertEqual(sess.accept(np.zeros(1600, dtype=np.float32)), [])
        self.assertEqual(sess.state, "processing")

    def test_barge_in_during_processing(self):
        # 思考/合成期间（最长的等待段）喊唤醒词也能打断 → barge_in，转 capturing
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        sess.set_state("processing")
        s = _readwav(KWS / "test_wavs" / "3.wav")
        s = np.concatenate([s, np.zeros(int(1.5 * 16000), dtype=np.float32)])
        events = self._feed_until(sess, s, "endpoint")
        types = [e["type"] for e in events]
        self.assertIn("barge_in", types)
        self.assertNotIn("wake", types)
        # 打断后转 capturing 收录这句，静音到点又 endpoint → processing
        self.assertIn("endpoint", types)
        self.assertEqual(sess.state, "processing")

    def test_barge_in_during_speaking(self):
        # 全双工：说话期间喊唤醒词 → barge_in 打断，转 capturing
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        sess.set_state("speaking")
        s = _readwav(KWS / "test_wavs" / "3.wav")
        s = np.concatenate([s, np.zeros(int(1.5 * 16000), dtype=np.float32)])
        events = self._feed(sess, s)
        types = [e["type"] for e in events]
        self.assertIn("barge_in", types)
        self.assertNotIn("wake", types)
        self.assertIn("endpoint", types)

    def test_speaking_ignores_non_wake_audio(self):
        # 说话期间非唤醒音频（如回声/噪声）不打断
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        sess.set_state("speaking")
        events = self._feed(sess, np.zeros(int(1 * 16000), dtype=np.float32))
        self.assertEqual(events, [])
        self.assertEqual(sess.state, "speaking")

    def _feed_until(self, sess, samples, want):
        events = []
        for i in range(0, len(samples), 1600):
            events.extend(sess.accept(samples[i:i + 1600]))
            if any(e["type"] == want for e in events):
                return events
        return events

    def test_natural_barge_during_speaking(self):
        # 自然打断：不喊唤醒词，直接持续说话 → 先 duck（压低音量）再 barge_in(natural)
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        sess.set_state("speaking")
        s = _readwav(KWS / "test_wavs" / "0.wav")  # 纯语音，无唤醒词
        events = self._feed(sess, np.concatenate([s, np.zeros(int(1.5 * 16000), dtype=np.float32)]))
        types = [e["type"] for e in events]
        self.assertIn("duck", types)
        self.assertIn("barge_in", types)
        self.assertNotIn("wake", types)
        self.assertLess(types.index("duck"), types.index("barge_in"))
        barge = next(e for e in events if e["type"] == "barge_in")
        self.assertTrue(barge.get("natural"))
        self.assertGreater(len(barge["pcm"]), 0)

    def test_backchannel_does_not_barge(self):
        # 短附和（~0.5s 语音）：只 duck→unduck，不停播、不打断
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        sess.set_state("speaking")
        s = _readwav(KWS / "test_wavs" / "0.wav")
        onset = next((i for i in range(0, len(s) - 1600, 800)
                      if np.abs(s[i:i + 1600]).mean() > 0.02), 0)
        blip = s[onset:onset + int(0.5 * 16000)]
        events = self._feed(sess, np.concatenate([blip, np.zeros(int(1.5 * 16000), dtype=np.float32)]))
        types = [e["type"] for e in events]
        self.assertNotIn("barge_in", types)
        self.assertEqual(sess.state, "speaking")
        self.assertIn("duck", types)
        self.assertIn("unduck", types)
        self.assertLess(types.index("duck"), types.index("unduck"))

    def test_natural_barge_during_processing(self):
        # 思考/合成期直接持续说话也能打断（无播放，不产生 duck）
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        sess.set_state("processing")
        s = _readwav(KWS / "test_wavs" / "0.wav")
        events = self._feed(sess, np.concatenate([s, np.zeros(int(1.5 * 16000), dtype=np.float32)]))
        types = [e["type"] for e in events]
        self.assertIn("barge_in", types)
        self.assertNotIn("duck", types)
        self.assertTrue(next(e for e in events if e["type"] == "barge_in").get("natural"))

    def test_reject_barge_rolls_back_and_cooldown(self):
        # 声纹否决：回滚到 speaking；冷却期内再持续说话也不 duck/不打断（防回声振荡）
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        sess.set_state("speaking")
        s = _readwav(KWS / "test_wavs" / "0.wav")
        self._feed_until(sess, s, "barge_in")
        self.assertEqual(sess.state, "capturing")
        sess.reject_barge()
        self.assertEqual(sess.state, "speaking")
        events = self._feed(sess, np.concatenate([s, np.zeros(int(1.0 * 16000), dtype=np.float32)]))
        types = [e["type"] for e in events]
        self.assertNotIn("duck", types)
        self.assertNotIn("barge_in", types)
        self.assertEqual(sess.state, "speaking")

    def test_back_to_listening_resets(self):
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        sess.set_state("processing")
        sess.set_state("listening")  # 未参与 → idle
        self.assertEqual(sess.state, "idle")

    def test_silence_no_wake(self):
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        events = self._feed(sess, np.zeros(int(2 * 16000), dtype=np.float32))
        self.assertEqual(events, [])
        self.assertEqual(sess.state, "idle")

    def test_wake_establishes_engagement(self):
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        s = _readwav(KWS / "test_wavs" / "3.wav")
        self._feed(sess, np.concatenate([s, np.zeros(int(1.5 * 16000), dtype=np.float32)]))
        self.assertTrue(sess.engaged)

    def test_engaged_listening_no_wake_needed(self):
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        sess.engaged = True
        sess.set_state("engaged_listening")
        s = _readwav(KWS / "test_wavs" / "0.wav")  # 纯语音无唤醒词
        events = self._feed(sess, np.concatenate([s, np.zeros(int(1.5 * 16000), dtype=np.float32)]))
        types = [e["type"] for e in events]
        self.assertIn("endpoint", types)
        self.assertNotIn("wake", types)

    def test_engaged_return_after_turn(self):
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        sess.engaged = True
        sess.set_state("speaking")
        sess.set_state("listening")
        self.assertEqual(sess.state, "engaged_listening")

    def test_silence_timeout_disengages(self):
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        sess.engaged = True
        sess.set_state("engaged_listening")
        sess._last_activity = sess._last_activity - timedelta(seconds=realtime.ENGAGE_SILENCE_TIMEOUT + 5)
        events = sess.accept(np.zeros(1600, dtype=np.float32))
        self.assertIn("disengaged", [e["type"] for e in events])
        self.assertFalse(sess.engaged)
        self.assertEqual(sess.state, "idle")

    def test_explicit_disengage(self):
        sess = realtime.VoiceSession(_test_spotter(), _test_vad(), wake_label="文森特卡索")
        sess.engaged = True
        sess.set_state("engaged_listening")
        sess.disengage()
        self.assertFalse(sess.engaged)
        self.assertEqual(sess.state, "idle")


class RealtimeGracefulTests(unittest.TestCase):
    def test_wake_keyword_pinyin_config(self):
        # 唤醒词拼音可被模型 token 覆盖（ā/b/àn 均在 tokens.txt）
        tokens = (KWS / "tokens.txt").read_text(encoding="utf-8") if (KWS / "tokens.txt").is_file() else ""
        if tokens:
            for tok in realtime.WAKE_PINYIN.split():
                self.assertIn(tok + " ", tokens)


if __name__ == "__main__":
    unittest.main()
