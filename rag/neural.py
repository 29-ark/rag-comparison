"""all-MiniLM-L6-v2 sentence embeddings through ONNX Runtime. Same encode() interface as core.LSA."""
import json
import pathlib
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

DIR = pathlib.Path(__file__).resolve().parent.parent / "models/all-MiniLM-L6-v2"


class MiniLM:
    def __init__(self, max_len=256):                    # 256 word pieces is the model's own limit; longer text is cut
        cfg = json.loads((DIR / "tokenizer.json").read_text(encoding="utf8"))
        cfg["truncation"]["max_length"] = max_len       # the file ships with 128 and fixed padding
        cfg["padding"]["strategy"] = "BatchLongest"
        self.tok = Tokenizer.from_str(json.dumps(cfg)).compile()
        self.net = ort.InferenceSession(str(DIR / "model.onnx"), providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.net.get_inputs()}
        self.cache = {}

    def _run(self, texts):
        e = self.tok.encode_batch(texts)
        ids = np.array([x.ids for x in e], np.int64); mask = np.array([x.attention_mask for x in e], np.int64)
        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        h = self.net.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        z = (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
        return (z / np.linalg.norm(z, axis=1, keepdims=True)).astype(np.float32)

    def encode(self, texts):
        if len(texts) == 1:                             # questions are never cached, so timings stay honest
            return self._run(texts)
        todo = sorted({t for t in texts if t not in self.cache}, key=len)
        for i in range(0, len(todo), 32):
            b = todo[i:i + 32]
            self.cache.update(zip(b, self._run(b)))
        return np.stack([self.cache[t] for t in texts])
