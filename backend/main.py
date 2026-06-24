from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routers import health, translate
from settings import get_settings

settings = get_settings()

app = FastAPI(title="SIGNIFY API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(translate.router)
