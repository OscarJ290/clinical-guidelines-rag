"""The two local models, run with ONNX Runtime on the CPU. PyTorch is not needed.

The embedding model is the same one the index was built with: its ONNX version gives the
same vectors (measured difference on 64 stored passages: less than 0.00001).
"""

from __future__ import annotations

import os

import numpy as np

EMBEDDER = ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", 128)
RERANKER = ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", 384)


class _OnnxModel:
    def __init__(self, name: str, max_tokens: int) -> None:
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(hf_hub_download(name, "tokenizer.json"))
        self.tokenizer.enable_truncation(max_tokens, strategy="longest_first")
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = min(8, os.cpu_count() or 1)
        path = hf_hub_download(name, "onnx/model.onnx")
        self.session = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}

    def run(self, batch: list) -> tuple[np.ndarray, np.ndarray]:
        encoded = self.tokenizer.encode_batch(batch)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        feed = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        }
        return self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0], mask


class Embedder(_OnnxModel):
    """Turns text into a vector. It reads 128 tokens and ignores the rest."""

    def __init__(self) -> None:
        super().__init__(*EMBEDDER)

    def __call__(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            hidden, mask = self.run(texts[start : start + batch_size])
            weights = mask[..., None].astype(np.float32)
            vectors += ((hidden * weights).sum(axis=1) / weights.sum(axis=1)).tolist()
        return vectors


class Reranker(_OnnxModel):
    """Reads the question and a passage together and says how well the passage answers it."""

    def __init__(self) -> None:
        super().__init__(*RERANKER)

    def __call__(self, question: str, texts: list[str], batch_size: int = 16) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(texts), batch_size):
            logits, _ = self.run([(question, text) for text in texts[start : start + batch_size]])
            scores += logits.reshape(-1).tolist()
        return scores
