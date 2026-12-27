import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    OPENROUTER_API_KEY: str = os.getenv("OPENROUTER_API_KEY", "")
    OPENROUTER_BASE_URL: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    OPENROUTER_MODEL: str = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    DB_PATH: str = os.getenv("DB_PATH", "eduagent_checkpoints.db")
    MIN_ATTENDANCE_THRESHOLD: float = 75.0  # Standard BTech university eligibility rule

settings = Settings()