"""
Local vector recall on the CPU: multilingual-e5-small (118M params, ~470 MB on disk) through the
transformers already installed. Embeds facts, episodes and lessons so Sophia can answer
"do you remember…" across languages. No GPU, no network after the first download.

    r = Recall();  vec = r.embed("Taha loves Re:Zero")  # (384,) float32, unit length
"""
import threading
import time

import numpy as np

MODEL_NAME = "intfloat/multilingual-e5-small"
DIM = 384


class Recall:
    def __init__(self, lazy: bool = True):
        self._tok = self._model = None
        self._lock = threading.Lock()
        self.ok = False
        if not lazy:
            self._load()
        else:
            threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            import torch  # noqa: F401
            from transformers import AutoModel, AutoTokenizer
            t0 = time.time()
            tok = AutoTokenizer.from_pretrained(MODEL_NAME)
            model = AutoModel.from_pretrained(MODEL_NAME).eval()
            with self._lock:
                self._tok, self._model = tok, model
            self.ok = True
            print(f"[Recall] embedding model ready in {time.time() - t0:.1f}s (CPU)", flush=True)
        except Exception as e:
            print(f"[Recall] unavailable ({e}); keyword recall only", flush=True)

    def embed(self, texts, kind: str = "query") -> np.ndarray | None:
        """kind = 'query' for questions, 'passage' for stored memories (e5 convention)."""
        if not self.ok:
            return None
        import torch
        if isinstance(texts, str):
            texts = [texts]
        with self._lock:
            b = self._tok([f"{kind}: {t}" for t in texts], padding=True, truncation=True, max_length=128, return_tensors="pt")
            with torch.no_grad():
                out = self._model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            v = (out * m).sum(1) / m.sum(1)
            v = torch.nn.functional.normalize(v, dim=-1).numpy().astype(np.float32)
        return v

    @staticmethod
    def to_blob(vec: np.ndarray) -> bytes:
        return vec.astype(np.float16).tobytes()

    @staticmethod
    def from_blob(blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float16).astype(np.float32)
