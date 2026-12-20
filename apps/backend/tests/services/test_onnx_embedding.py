import uuid
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.services.embedding_deps import get_embedding_service
from app.services.onnx_embedding import OnnxEmbeddingService

SECRET = "test-secret-32-bytes-long!!!!!!!!"


def settings(model_dir: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {"jwt_secret": SECRET, "use_mock_ai": False, "stt_provider": "mock", "llm_provider": "mock"}
    return Settings(**values | {"embedding_provider": "onnx", "embedding_model_dir": str(model_dir)} | overrides)


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    for name in ("model.onnx", "tokenizer.json"):
        (tmp_path / name).touch()
    return tmp_path


def test_onnx_provider_is_selected(model_dir: Path) -> None:
    assert isinstance(get_embedding_service(settings(model_dir)), OnnxEmbeddingService)


def test_onnx_provider_without_model_files_is_refused_at_start_up(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="ONNX_EMBEDDINGS=true"):
        settings(tmp_path)


def test_onnx_provider_refuses_another_model(model_dir: Path) -> None:
    with pytest.raises(ValidationError, match="only runs nomic-embed-text"):
        settings(model_dir, embedding_model=f"other-{uuid.uuid4()}")
