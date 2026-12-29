from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Drive connector: "gdrive" (real Google Drive) or "local" (a folder on disk, for offline runs and tests)
    connector: str = "gdrive"
    gdrive_folder_id: str = ""  # root folder to sync; empty = look up gdrive_folder_name
    gdrive_folder_name: str = "Nimbus_RAG_Test"
    google_service_account_file: str = ""  # service-account JSON (share the folder with its email)
    google_oauth_client_file: str = "secrets/oauth_client.json"  # OAuth "Desktop app" client JSON
    google_token_file: str = "secrets/token.json"  # written by `python -m app.connectors.gdrive auth`
    local_drive_dir: str = "drive_upload"

    data_dir: Path = Path("data")

    # Processing
    chunk_words: int = 180
    chunk_overlap_words: int = 30
    ocr_enabled: bool = True

    # Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32
    query_instruction: str = "Represent this sentence for searching relevant passages: "
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # empty = no reranking
    rerank_candidates: int = 24

    # Search
    opensearch_url: str = "http://localhost:9200"
    index_name: str = "drive_chunks"
    top_k: int = 6
    # Folders whose files are indexed but never returned by /ask without the admin token
    restricted_folders: list[str] = ["Restricted"]
    # Folders holding superseded copies; excluded unless the request sets include_archived
    archive_folders: list[str] = ["Archive"]
    admin_token: str = ""

    # LLM: "anthropic" or "ollama"
    llm_provider: str = "anthropic"
    llm_model: str = "claude-opus-5-5"
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"

    answer_cache_ttl_s: int = 600


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    return s
