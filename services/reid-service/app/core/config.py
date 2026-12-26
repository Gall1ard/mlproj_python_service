import os
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict



class InvalidConfigError(ValueError):
    """Поднимается, когда есть ошибка в конфигурации"""
    pass

class InvalidModelDirectoryError(InvalidConfigError):
    """Поднимается, когда есть ошибка в пути до модели"""
    pass

class InvalidServiceTokenError(InvalidConfigError):
    """Поднимается, когда есть ошибка в токене сервиса"""
    pass

class InvalidModelNameError(InvalidConfigError):
    """Поднимается, когда есть ошибка в наименовании модели"""
    pass

class InvalidEmbeddingDimensionError(InvalidConfigError):
    """Поднимается, когда задан неверный размер эмбеддинга"""
    pass

class InvalidTimeoutDurationError(InvalidConfigError):
    """Поднимается, когда задан неверная длительность таймаута"""
    pass

class InvalidConcurrentRequestsNumberError(InvalidConfigError):
    """Поднимается, когда задано неверное кол-во запросов"""
    pass


DIMENSION_RANGE = (1, 16384)
TIMEOUT_RANGE = (1, 300)
CONCURRENCY_RANGE = (1, 16)
MODEL_FILE_SUFFIX = ".pth"


@dataclass(frozen=True)
class Config:
    emb_service_token: str | None
    emb_model_name: str
    emb_dimension: int
    emb_model_path: Path
    emb_inference_to_sec: int
    emb_max_concur_reqs: int
    emb_body_to_sec: int = 30
    emb_enable_docs: bool = False

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, f"emb_{key}")
        
        except AttributeError:
            raise KeyError(key)


def _env_int(name: str, error_cls: type[InvalidConfigError], bounds: tuple[int, int]) -> int:
    raw = os.getenv(name)

    if raw is None or not raw.strip():
        raise error_cls(f"{name}: переменная не задана")
    
    
    try:
        value = int(raw)
    except ValueError as e:
        raise error_cls(f"{name}: ожидалось целое число, получено {raw!r}") from None

    low, high = bounds

    if not low <= value <= high:
        raise error_cls(f"{name}: недопустимое значение, ожидалось число в диапазоне [{low}, {high}]")

    return value


def _env_service_token():
    # TODO: no idea what to do for now
    return (os.getenv("EMBEDDINGS_SERVICE_TOKEN") or "").strip() or None

def _env_model_name() -> str:
    name = (os.getenv("EMBEDDINGS_MODEL_NAME") or "").strip()
    
    if not name:
        raise InvalidModelNameError("EMBEDDINGS_MODEL_NAME: переменная не задана")
    
    return name

def _env_model_path() -> Path:
    raw = (os.getenv("EMBEDDINGS_MODEL_PATH") or "").strip()
    
    if not raw:
        raise InvalidModelDirectoryError("EMBEDDINGS_MODEL_PATH: переменная не задана")

    path = Path(raw).expanduser()
    
    if path.suffix.lower() != MODEL_FILE_SUFFIX:
        raise InvalidModelDirectoryError(
            f"EMBEDDINGS_MODEL_PATH: ожидался файл {MODEL_FILE_SUFFIX}, получено {raw!r}"
        )
    
    return path


def _env_body_timeout() -> int:
    name = "EMBEDDINGS_BODY_TIMEOUT_SECONDS"
    if not (os.getenv(name) or "").strip():
        return 30
    return _env_int(name, InvalidTimeoutDurationError, TIMEOUT_RANGE)


def _env_enable_docs() -> bool:
    raw = (os.getenv("EMBEDDINGS_ENABLE_DOCS") or "").strip()
    if raw not in ("", "0", "1"):
        raise InvalidConfigError("EMBEDDINGS_ENABLE_DOCS: ожидалось 0 или 1")
    return raw == "1"


def load_config() -> Config:

    errors: list[InvalidConfigError] = []

    def collect(fn, *args):
        """Вызывает парсер; ошибку копит, чтобы показать все сразу."""
        try:
            return fn(*args)
        except InvalidConfigError as e:
            errors.append(e)

    token = collect(_env_service_token)
    model_name = collect(_env_model_name)
    dimension = collect(_env_int, "EMBEDDINGS_DIMENSION",
                        InvalidEmbeddingDimensionError, DIMENSION_RANGE)
    model_path = collect(_env_model_path)
    timeout = collect(_env_int, "EMBEDDINGS_INFERENCE_TIMEOUT_SECONDS",
                      InvalidTimeoutDurationError, TIMEOUT_RANGE)
    max_reqs = collect(_env_int, "EMBEDDINGS_MAX_CONCURRENT_REQUESTS",
                       InvalidConcurrentRequestsNumberError, CONCURRENCY_RANGE)
    body_timeout = collect(_env_body_timeout)
    enable_docs = collect(_env_enable_docs)

    if errors:
        raise ExceptionGroup("Ошибки валидации конфигурации", errors)

    return Config(
        emb_service_token=token,
        emb_model_name=model_name,
        emb_dimension=dimension,
        emb_model_path=model_path,
        emb_inference_to_sec=timeout,
        emb_max_concur_reqs=max_reqs,
        emb_body_to_sec=body_timeout,
        emb_enable_docs=enable_docs,
    )