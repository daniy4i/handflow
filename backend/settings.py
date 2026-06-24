import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str
    groq_api_key: str | None
    allowed_origins_raw: str

    @property
    def allowed_origins(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.allowed_origins_raw.split(",")
            if origin.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings(
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql+asyncpg://user:pass@localhost:5432/signify",
        ),
        groq_api_key=os.getenv("GROQ_API_KEY"),
        allowed_origins_raw=os.getenv("ALLOWED_ORIGINS", "http://localhost:3000"),
    )
