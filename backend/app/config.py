from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore",
                                      protected_namespaces=())

    database_url: str = "postgresql+psycopg://plant:plant@localhost:5432/plant"
    jwt_secret: str = Field(min_length=32)
    jwt_hours: int = 24

    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = ""
    minio_secret_key: str = ""
    minio_bucket: str = "leaf-photos"

    model_dir: Path = ROOT / "models"
    knowledge_dir: Path = ROOT / "knowledge-base"
    embedding_model: str = "intfloat/multilingual-e5-small"

    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout: float = 20

    cors_origins: str = "http://localhost:5173"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_base_url and self.llm_model)


@lru_cache
def get_settings() -> Settings:
    return Settings()
