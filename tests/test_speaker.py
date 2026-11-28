"""声纹识别单测：真实说话人模型 + 自带测试音频（不同说话人），不依赖麦克风。"""
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import speaker
from app import realtime

KWS = realtime.kws_dir()


def _rd(p):
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


@unittest.skipUnless(speaker.voiceprint.available(), "需要说话人模型")
class VoiceprintTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='robot-vp-')
        self.addCleanup(self.tmp.cleanup)
        db = patch('app.db.DB_PATH', Path(self.tmp.name) / 'robot.db')
        db.start(); self.addCleanup(db.stop)
        speaker.init_voiceprint_db()

    def test_enroll_and_verify_same_and_other(self):
        a = _rd(KWS / "test_wavs" / "0.wav")
        b = _rd(KWS / "test_wavs" / "3.wav")
        speaker.voiceprint.enroll("me", a)
        self.assertTrue(speaker.voiceprint.enrolled("me"))
        # 同一说话人 → 通过
        ok_same = speaker.voiceprint.verify("me", a)
        self.assertTrue(ok_same["ok"])
        self.assertGreater(ok_same["score"], 0.9)
        # 不同说话人 → 拒绝
        ok_other = speaker.voiceprint.verify("me", b)
        self.assertFalse(ok_other["ok"])
        self.assertLess(ok_other["score"], speaker.VERIFY_THRESHOLD)

    def test_unenrolled_passes(self):
        r = speaker.voiceprint.verify("nobody", _rd(KWS / "test_wavs" / "0.wav"))
        self.assertFalse(r["enrolled"])
        self.assertTrue(r["ok"])

    def test_too_short_rejected_on_enroll(self):
        with self.assertRaises(ValueError):
            speaker.voiceprint.enroll("me", np.zeros(1000, dtype=np.float32))

    def test_delete(self):
        speaker.voiceprint.enroll("me", _rd(KWS / "test_wavs" / "0.wav"))
        speaker.voiceprint.delete("me")
        self.assertFalse(speaker.voiceprint.enrolled("me"))


if __name__ == '__main__':
    unittest.main()
