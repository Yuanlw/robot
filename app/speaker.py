"""说话人声纹识别（声纹识别）：只回应已录入成员本人的声音，过滤他人/音乐。

原理：weSpeaker 中文模型把一段语音映射为 256 维说话人向量，同一人余弦相似度
高、不同人低（实测：同人 1.0 / 不同人 0.357，阈值 0.5 可干净区分）。

隐私：声纹向量只存本机 SQLite（数值特征，不含原始音频）；音频只在内存流过
模型，不落盘、不上传。sherpa-onnx 或模型缺失时 available()=False，功能整体降级
（不做过滤，按原逻辑响应）。
"""
import json
import threading
from pathlib import Path

import numpy as np

from .db import connection, now_iso
from .config import settings

SAMPLE_RATE = 16000
# 判定为"同一个说话人"的余弦相似度阈值；越高越严格（更少误认他人，但可能拒本人）
VERIFY_THRESHOLD = 0.55
MIN_ENROLL_SECONDS = 1.0   # 录入最少音频时长
ENROLL_SECONDS = 3.0       # 建议录入时长


def model_path() -> Path:
    import os
    return Path(os.environ.get(
        "ROBOT_SPEAKER_MODEL",
        "/Users/yuanlw/Documents/huggingface/models/sherpa-onnx-realtime/wespeaker_zh_cnceleb_resnet34.onnx"))


def init_voiceprint_db():
    with connection() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS voiceprints (
          scope_key TEXT PRIMARY KEY,
          embedding TEXT NOT NULL,
          samples INTEGER NOT NULL DEFAULT 0,
          updated_at TEXT NOT NULL)""")


class SpeakerService:
    def __init__(self):
        self._lock = threading.Lock()
        self._extractor = None
        self._err = None

    def available(self) -> bool:
        try:
            import sherpa_onnx  # noqa: F401
        except ImportError:
            return False
        return model_path().is_file()

    def _get(self):
        import sherpa_onnx
        with self._lock:
            if self._extractor is None:
                cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(model_path()), num_threads=2, provider="cpu")
                self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            return self._extractor

    def embed(self, samples) -> list[float]:
        """16k float32 单声道 → 说话人向量。太短返回 []。"""
        samples = np.asarray(samples, dtype=np.float32)
        if len(samples) < int(MIN_ENROLL_SECONDS * SAMPLE_RATE):
            return []
        ex = self._get()
        stream = ex.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        stream.input_finished()
        return np.asarray(ex.compute(stream), dtype=np.float32).tolist()

    @staticmethod
    def _cos(a, b) -> float:
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / denom) if denom else 0.0

    def enroll(self, scope_key: str, samples) -> dict:
        emb = self.embed(samples)
        if not emb:
            raise ValueError("录音太短或没听清，请靠近麦克风说满 2–3 秒")
        with connection() as c:
            c.execute(
                "INSERT INTO voiceprints(scope_key,embedding,samples,updated_at) VALUES(?,?,?,?) "
                "ON CONFLICT(scope_key) DO UPDATE SET embedding=excluded.embedding,samples=excluded.samples,updated_at=excluded.updated_at",
                (scope_key, json.dumps(emb), len(samples), now_iso()))
        return {"ok": True, "samples": len(samples)}

    def enrolled(self, scope_key: str) -> bool:
        with connection() as c:
            return c.execute("SELECT 1 FROM voiceprints WHERE scope_key=?", (scope_key,)).fetchone() is not None

    def delete(self, scope_key: str) -> None:
        with connection() as c:
            c.execute("DELETE FROM voiceprints WHERE scope_key=?", (scope_key,))

    def identify(self, samples, threshold: float = VERIFY_THRESHOLD) -> dict | None:
        """本地声纹辨认：说话的是哪位已录入家人（跟所有已录声纹比对取最高分）。

        用于"家人都可以插话"闸门：认出家人 → 接收并标注是谁；
        非家人/音频太短/无人录入 → None（调用方决定是否按旧逻辑过滤）。
        纯本机计算，音频不出本机。
        """
        emb = self.embed(samples)
        if not emb:
            return None
        with connection() as c:
            best = None
            for row in c.execute("SELECT scope_key, embedding FROM voiceprints").fetchall():
                if not row["scope_key"].startswith("person:"):
                    continue
                score = self._cos(emb, json.loads(row["embedding"]))
                if best is None or score > best[0]:
                    best = (score, row["scope_key"])
            if best is None or best[0] < threshold:
                return None
            person_id = int(best[1].split(":", 1)[1])
            person = c.execute("SELECT name FROM people WHERE id=?", (person_id,)).fetchone()
        return {"person_id": person_id, "name": person["name"] if person else None,
                "score": round(best[0], 3)}

    def verify(self, scope_key: str, samples, threshold: float = VERIFY_THRESHOLD) -> dict:
        """返回 {enrolled, ok, score}。未录入时 enrolled=False、ok=True（放行）。"""
        with connection() as c:
            row = c.execute("SELECT embedding FROM voiceprints WHERE scope_key=?", (scope_key,)).fetchone()
        if not row:
            return {"enrolled": False, "ok": True, "score": None}
        emb = self.embed(samples)
        if not emb:
            # 音频太短无法判定：保守放行，避免误拒
            return {"enrolled": True, "ok": True, "score": None, "short": True}
        score = self._cos(emb, json.loads(row["embedding"]))
        return {"enrolled": True, "ok": score >= threshold, "score": round(score, 3)}


voiceprint = SpeakerService()
