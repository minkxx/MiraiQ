"""Pinned CPU encoders. Only explicit index builds can fetch model files."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import httpx
import numpy as np

from miraiq.data.files import atomic_path


@dataclass(frozen=True)
class Encoder:
    repo: str
    revision: str
    filename: str
    model_hash: str
    tokenizer_hash: str
    pooling: str

    def asset(self, directory: Path, filename: str, expected: str) -> Path:
        path = directory / Path(filename).name
        if path.exists() and sha256(path.read_bytes()).hexdigest() == expected:
            return path
        url = f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{filename}"
        with atomic_path(path) as temp:
            digest = sha256()
            with httpx.stream("GET", url, follow_redirects=True, timeout=90) as response:
                response.raise_for_status()
                with temp.open("wb") as target:
                    for chunk in response.iter_bytes():
                        digest.update(chunk)
                        target.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {filename}. Retry the index build.")
        return path

    def encode(self, directory: Path, texts: list[str]) -> np.ndarray:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ValueError("Install miraiq[semantic] to build synopsis embeddings.") from exc

        ort.disable_telemetry_events()
        tokenizer = Tokenizer.from_file(
            str(self.asset(directory, "tokenizer.json", self.tokenizer_hash))
        )
        tokenizer.enable_truncation(max_length=256)
        tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        session = ort.InferenceSession(
            str(self.asset(directory, self.filename, self.model_hash)),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        output = np.empty((len(texts), 384), dtype=np.float32)
        # Batch similar lengths to avoid padding short descriptions to the token limit.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for offset in range(0, len(order), 16):
            indices = order[offset : offset + 16]
            batch = tokenizer.encode_batch([texts[i] for i in indices])
            inputs = {
                "input_ids": np.asarray([t.ids for t in batch], dtype=np.int64),
                "attention_mask": np.asarray([t.attention_mask for t in batch], dtype=np.int64),
                "token_type_ids": np.asarray([t.type_ids for t in batch], dtype=np.int64),
            }
            hidden = session.run(
                ["last_hidden_state"], {x.name: inputs[x.name] for x in session.get_inputs()}
            )[0]
            if not isinstance(hidden, np.ndarray) or hidden.shape != (
                *inputs["input_ids"].shape,
                384,
            ):
                raise ValueError("Expected a dense 384-dimensional vector per token.")
            if self.pooling == "cls":
                pooled = hidden[:, 0]
            else:
                mask = inputs["attention_mask"][:, :, None].astype(np.float32)
                pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
            output[indices] = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        return output


ENCODERS = {
    "minilm": Encoder(
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "onnx/model_quint8_avx2.onnx",
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
        "mean",
    ),
    "bge": Encoder(
        "Xenova/bge-small-en-v1.5",
        "ea104dacec62c0de699686887e3f920caeb4f3e3",
        "onnx/model_quantized.onnx",
        "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "cls",
    ),
}
