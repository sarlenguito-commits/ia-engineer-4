import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr, ValidationError, model_validator

from schemas import explicar_errores

BASE_DIR = Path(__file__).parent


class ConfigError(Exception):
    pass


class Settings(BaseModel):
    data_dir: Path
    categorias_path: Path
    golden_path: Path
    preguntas_ajenas_path: Path = BASE_DIR / "preguntas_ajenas.json"
    embedding_cache_dir: Path
    embedding_model: str = Field(default="jinaai/jina-embeddings-v2-base-es", min_length=1)
    index_name: str = Field(default="ia-engineer-4", max_length=45, pattern=r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?$")
    namespace: str = Field(default="apuntes", min_length=1)
    cloud: str = Field(default="aws", min_length=1)
    region: str = Field(default="us-east-1", min_length=1)
    chunk_size: int = Field(default=500, ge=200, le=800)
    chunk_overlap: int = Field(default=50, ge=0)
    top_k: int = Field(default=5, ge=1, le=10)
    min_score: float = Field(default=0.25, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    batch_size: int = Field(default=100, ge=1, le=200)

    @model_validator(mode="after")
    def validar_solapamiento(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap tiene que ser menor que chunk_size; se recibió {self.chunk_overlap} con chunk_size {self.chunk_size}"
            )
        return self


def read_env(env: Mapping[str, str] | None) -> Mapping[str, str]:
    if env is None:
        load_dotenv(BASE_DIR / ".env")
        return os.environ
    return env


def resolve_path(valor: str | None, por_defecto: str) -> Path:
    ruta = Path(valor.strip() if valor and valor.strip() else por_defecto)
    return ruta if ruta.is_absolute() else BASE_DIR / ruta


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    env = read_env(env)
    opcionales = {
        "embedding_model": env.get("EMBEDDING_MODEL"),
        "index_name": env.get("INDEX_NAME"),
        "namespace": env.get("PINECONE_NAMESPACE"),
        "cloud": env.get("PINECONE_CLOUD"),
        "region": env.get("PINECONE_REGION"),
        "chunk_size": env.get("CHUNK_SIZE"),
        "chunk_overlap": env.get("CHUNK_OVERLAP"),
        "top_k": env.get("TOP_K"),
        "min_score": env.get("MIN_SCORE"),
        "bm25_weight": env.get("BM25_WEIGHT"),
        "batch_size": env.get("BATCH_SIZE"),
    }
    try:
        return Settings(
            data_dir=resolve_path(env.get("RAG_DATA_DIR"), "data"),
            categorias_path=resolve_path(env.get("CATEGORIAS_PATH"), "categorias.json"),
            golden_path=resolve_path(env.get("GOLDEN_PATH"), "golden_set.json"),
            preguntas_ajenas_path=resolve_path(env.get("PREGUNTAS_AJENAS_PATH"), "preguntas_ajenas.json"),
            embedding_cache_dir=resolve_path(env.get("EMBEDDING_CACHE_DIR"), ".cache/modelos"),
            **{k: v.strip() for k, v in opcionales.items() if v and v.strip()},
        )
    except ValidationError as error:
        raise ConfigError(f"Configuración inválida: {explicar_errores(error)}") from error


def load_api_key(env: Mapping[str, str] | None = None) -> SecretStr:
    env = read_env(env)
    api_key = env.get("PINECONE_API_KEY", "").strip()
    if not api_key:
        raise ConfigError("Falta PINECONE_API_KEY en el .env")
    return SecretStr(api_key)
