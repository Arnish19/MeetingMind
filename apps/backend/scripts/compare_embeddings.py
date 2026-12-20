"""Compare the in-process ONNX embeddings with Ollama's on the committed sample.

    python scripts/compare_embeddings.py                        # ONNX against the recorded Ollama vectors
    python scripts/compare_embeddings.py --record http://localhost:11434   # record them again

Fails if any cosine similarity is below 0.99, or any question's top-5 chunks differ. "Top 5" is what Ask AI
cites: the five chunks with the highest cosine similarity to the question.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from app.services.embedding import OllamaEmbeddingService
from app.services.onnx_embedding import OnnxEmbeddingService

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "embeddings"
REFERENCE = FIXTURES / "ollama_reference.npz"


def unit(vectors: Any) -> Any:
    array = np.asarray(vectors, dtype=np.float64)
    return array / np.linalg.norm(array, axis=1, keepdims=True)


def top5(questions: Any, chunks: Any) -> list[list[int]]:
    return [np.argsort(-row, kind="stable")[:5].tolist() for row in questions @ chunks.T]


async def run(record: str | None, model_dir: str) -> int:
    sample = json.loads((FIXTURES / "sample.json").read_text())
    texts = [chunk["text"] for chunk in sample["chunks"]]
    questions: list[str] = sample["questions"]

    if record:
        ollama = OllamaEmbeddingService(base_url=record)
        np.savez_compressed(
            REFERENCE,
            chunks=np.asarray(await ollama.embed_texts(texts), dtype=np.float32),
            questions=np.asarray(await ollama.embed_texts(questions), dtype=np.float32),
        )
        print(f"Recorded {len(texts)} chunks and {len(questions)} questions in {REFERENCE}")
        return 0

    reference = np.load(REFERENCE)
    old_chunks, old_questions = unit(reference["chunks"]), unit(reference["questions"])
    service = OnnxEmbeddingService(model_dir)
    new_chunks = unit(await service.embed_texts(texts))
    new_questions = unit(await service.embed_texts(questions))

    cosines = np.concatenate([(new_chunks * old_chunks).sum(1), (new_questions * old_questions).sum(1)])
    print(f"cosine to Ollama over {len(cosines)} texts: min {cosines.min():.5f}, mean {cosines.mean():.5f}")
    failed = bool(cosines.min() < 0.99)

    expected = top5(old_questions, old_chunks)
    cases = {
        "all re-embedded": top5(new_questions, new_chunks),
        "kept Ollama vectors, ONNX questions": top5(new_questions, old_chunks),
    }
    for name, found in cases.items():
        same_set = sum(set(a) == set(b) for a, b in zip(found, expected, strict=True))
        same_order = sum(a == b for a, b in zip(found, expected, strict=True))
        print(f"top 5, {name}: same chunks {same_set}/{len(questions)}, same order {same_order}/{len(questions)}")
        failed = failed or same_set != len(questions)
    return int(failed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", metavar="OLLAMA_URL")
    parser.add_argument("--model-dir", default="/opt/models/nomic-embed-text-v1.5")
    args = parser.parse_args()
    sys.exit(asyncio.run(run(args.record, args.model_dir)))


if __name__ == "__main__":
    main()
