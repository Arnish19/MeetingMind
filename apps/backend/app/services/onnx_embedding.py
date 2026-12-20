"""nomic-embed-text v1.5 run in this process with ONNX Runtime, matching what Ollama computes for the same text."""

from __future__ import annotations

import asyncio
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

MODEL_FILE = "model.onnx"
TOKENIZER_FILE = "tokenizer.json"
# Ollama cuts this model's input at its context length; do the same so long texts embed alike.
MAX_TOKENS = 2048
_load_lock = threading.Lock()


def onnx_model_problem(model_dir: str) -> str | None:
    missing = [name for name in (MODEL_FILE, TOKENIZER_FILE) if not (Path(model_dir) / name).is_file()]
    return f"{', '.join(missing)} not found in {model_dir}" if missing else None


@lru_cache(maxsize=1)
def _load(model_dir: str) -> tuple[Any, Any]:
    import onnxruntime
    from tokenizers import Tokenizer

    options = onnxruntime.SessionOptions()
    # Without the arena, memory used for one long text is given back instead of kept for the life of the process.
    options.enable_cpu_mem_arena = False
    # By default it starts a thread for every core of the host, also when pinned to fewer of them.
    options.intra_op_num_threads = len(os.sched_getaffinity(0))
    # The image stores the weights beside the model, so ONNX Runtime maps the file instead of copying it.
    # Without this it makes a private rearranged copy in every process (about 500 MB each).
    options.add_session_config_entry("session.disable_prepacking", "1")
    session = onnxruntime.InferenceSession(str(Path(model_dir) / MODEL_FILE), options, providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(Path(model_dir) / TOKENIZER_FILE))
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    tokenizer.no_padding()
    return session, tokenizer


def _embed(model_dir: str, texts: list[str], dimensions: int) -> list[list[float]]:
    import numpy as np

    with _load_lock:
        session, tokenizer = _load(model_dir)
    wanted = {node.name for node in session.get_inputs()}
    vectors: list[list[float]] = []
    # One text at a time, as with Ollama: no padding, and peak memory does not grow with the meeting's length.
    for text in texts:
        ids = np.array([tokenizer.encode(text).ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
        hidden = session.run(None, {name: value for name, value in feed.items() if name in wanted})[0]
        pooled = hidden[0].mean(axis=0)
        pooled = pooled / np.linalg.norm(pooled)
        vectors.append(pooled[:dimensions].tolist())
    return vectors


class OnnxEmbeddingService:
    """No task prefixes are added, because the Ollama path sends the raw text (05-devops/IMPROVEMENTS.md)."""

    def __init__(self, model_dir: str, dimensions: int = 768):
        self.model_dir = model_dir
        self.dimensions = dimensions

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        # A thread, so that the API keeps answering while the model runs.
        return await asyncio.to_thread(_embed, self.model_dir, texts, self.dimensions)

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_texts([text]))[0]
