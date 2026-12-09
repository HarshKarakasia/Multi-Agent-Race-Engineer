from pydantic import ConfigDict
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """
    Central configuration for the Multi-Agent Race Engineer system.
    Reads from the .env file in the project root.
    """
    model_config = ConfigDict(env_file=".env", env_file_encoding="utf-8")

    openrouter_api_key: str = ""
    openrouter_model: str = "google/gemini-2.5-flash-lite"
    chroma_db_path: str = "data/vector_db"

# Global singleton config object imported across the system
settings = Settings()

# OpenRouter uses an OpenAI-compatible base URL
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
