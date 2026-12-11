"""Pinned CPU inference for sentence-transformers/all-MiniLM-L6-v2."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
FILES = {
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def verify(folder: Path) -> None:
    for name, digest in FILES.items():
        path = folder / name
        with path.open("rb") as handle:
            sha = hashlib.file_digest(handle, "sha256")
        if sha.hexdigest() != digest:
            raise ValueError(f"Unexpected file digest for {path}. Download the pinned revision again.")


class MiniLMEncoder:
    def __init__(self, folder: Path):
        import onnxruntime as ort
        from tokenizers import BertWordPieceTokenizer

        verify(folder)
        self.tokenizer = BertWordPieceTokenizer(str(folder / "vocab.txt"), lowercase=True)
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(folder / "onnx" / "model.onnx"), settings,
                                            providers=["CPUExecutionProvider"])

    def encode(self, texts, **kwargs):
        vectors = []
        for start in range(0, len(texts), 8):
            tokens = self.tokenizer.encode_batch(texts[start:start + 8])
            inputs = {
                "input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
                "attention_mask": np.asarray([t.attention_mask for t in tokens], dtype=np.int64),
                "token_type_ids": np.asarray([t.type_ids for t in tokens], dtype=np.int64),
            }
            hidden = self.session.run(["last_hidden_state"], inputs)[0]
            mask = inputs["attention_mask"][:, :, None].astype(np.float32)
            means = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
            vectors.append(means / np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12))
        return np.concatenate(vectors, axis=0)


def main():
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description="Download the two verified MiniLM CPU model files")
    parser.add_argument("--out", type=Path, default=Path("models/minilm"))
    args = parser.parse_args()
    for name in FILES:
        hf_hub_download(repo_id=MODEL_ID, filename=name, revision=REVISION, local_dir=args.out)
    verify(args.out)
    print(f"Model ready in {args.out}")


if __name__ == "__main__":
    main()

