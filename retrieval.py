"""Поиск по локальному индексу FAISS."""

import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

import faiss
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
INDEX_PATH = ROOT / "index" / "store.zip"
MODEL_ID = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DIMENSION = 384


def model_file(name):
    if folder := os.environ.get("E5_MODEL_DIR"):
        return str(Path(folder) / name)
    return hf_hub_download(MODEL_ID, f"onnx/{name}", revision=REVISION)


class Encoder:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(model_file("tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            model_file("model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts):
        encoded = self.tokenizer.encode_batch(texts)
        ids = np.array([row.ids for row in encoded], dtype=np.int64)
        mask = np.array([row.attention_mask for row in encoded], dtype=np.int64)
        if ids.shape[1] > 512:
            raise ValueError("Текст превышает лимит энкодера (512 токенов)")
        inputs = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in {item.name for item in self.session.get_inputs()}:
            inputs["token_type_ids"] = np.zeros_like(ids)
        hidden = self.session.run(None, inputs)[0]
        weights = mask[..., None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        pooled = np.ascontiguousarray(pooled, dtype=np.float32)
        faiss.normalize_L2(pooled)
        return pooled


class Retriever:
    def __init__(self, path=INDEX_PATH):
        with ZipFile(path) as store:
            metadata = json.loads(store.read("chunks.json"))
            vector_bytes = np.frombuffer(store.read("faiss.index"), dtype=np.uint8)
        self.index = faiss.deserialize_index(vector_bytes)
        self.chunks = metadata["chunks"]
        if (
            metadata["model"] != MODEL_ID
            or metadata["revision"] != REVISION
            or self.index.d != DIMENSION
            or self.index.ntotal != len(self.chunks)
        ):
            raise ValueError("Индекс несовместим с энкодером или метаданными")
        self.encoder = Encoder()

    def search(self, query, k=5):
        if not query.strip() or k < 1:
            return []
        vectors = self.encoder.encode([f"query: {query.strip()}"])
        scores, rows = self.index.search(vectors, min(k, len(self.chunks)))
        return [
            {**self.chunks[row], "score": float(score)}
            for row, score in zip(rows[0], scores[0])
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    for hit in Retriever().search(args.question, args.k):
        print(f"{hit['score']:.4f}  {hit['chunk_id']}\n{hit['text']}\n")
