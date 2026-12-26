import json
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import errors
from .api import auth, diagnose, guide, health, history, recommend
from .config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)


def create_app(cors_origins: str = "") -> FastAPI:
    app = FastAPI(title="ÖSIM-AI API", version="0.4.0",
                  description="Plant disease diagnosis from a photo and advice with sources.")
    errors.install(app)
    app.add_middleware(CORSMiddleware, allow_methods=["*"], allow_headers=["*"],
                       allow_origins=[o.strip() for o in cors_origins.split(",") if o.strip()])
    for module in (health, auth, diagnose, recommend, history, guide):
        app.include_router(module.router, prefix="/api/v1")
    return app


def contract() -> str:
    return json.dumps(create_app().openapi(), ensure_ascii=False, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    sys.stdout.write(contract())
else:
    app = create_app(get_settings().cors_origins)
