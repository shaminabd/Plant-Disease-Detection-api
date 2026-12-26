import hashlib
import io
import os

import numpy as np
import pytest
from PIL import Image

os.environ.setdefault("JWT_SECRET", "test-secret-that-is-long-enough-1234567890")
TEST_DB = os.environ.get("TEST_DATABASE_URL", "")
if TEST_DB:
    assert TEST_DB.rsplit("/", 1)[-1].endswith("_test"), "refusing to empty a non-test database"
    os.environ["DATABASE_URL"] = TEST_DB
os.environ.update(LLM_BASE_URL="", LLM_MODEL="", LLM_API_KEY="")


def leaf_photo(size=(400, 300), fmt="JPEG", **save) -> bytes:
    rng = np.random.default_rng(0)
    pixels = rng.integers(60, 200, (size[1] // 4 + 1, size[0] // 4 + 1, 3), dtype=np.uint8)
    img = Image.fromarray(pixels).resize(size, Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, fmt, **save)
    return buf.getvalue()


def fake_embed(texts, kind, name=None):
    return [np.random.default_rng(int(hashlib.sha1(t.encode()).hexdigest()[:8], 16))
            .normal(size=8).tolist() for t in texts]


class MemoryStorage:
    def __init__(self):
        self.files = {}

    def put(self, key, data, content_type):
        self.files[key] = data

    def get(self, key):
        return self.files[key]

    def delete(self, *keys):
        for k in filter(None, keys):
            self.files.pop(k, None)


class StubClassifier:
    version = "stub"

    def __init__(self):
        from backend.app.catalog import CLASSES
        self.meta = {"classes": list(CLASSES), "threshold": 0.6}
        self.answer("Tomato___Late_blight", 0.9)

    def answer(self, disease_class, confidence):
        n = len(self.meta["classes"])
        self.probs = np.full(n + 1, (1 - confidence) / n)
        i = n if disease_class == "not_a_leaf" else self.meta["classes"].index(disease_class)
        self.probs[i] = confidence

    def probabilities(self, img):
        return self.probs


class StubExplainer:
    def heatmap_png(self, img, index):
        buf = io.BytesIO()
        Image.new("RGBA", img.size).save(buf, "PNG")
        return buf.getvalue()


@pytest.fixture(scope="session")
def database():
    if not TEST_DB:
        pytest.skip("TEST_DATABASE_URL is not set")
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import text

    from backend.app.config import ROOT, get_settings
    from backend.app.db import session_factory
    from backend.app.recommendation.indexer import index
    with session_factory()() as db:
        db.execute(text("DROP SCHEMA public CASCADE"))
        db.execute(text("CREATE SCHEMA public"))
        db.commit()
    command.upgrade(Config(str(ROOT / "backend" / "alembic.ini")), "head")
    with session_factory()() as db:
        assert index(db, get_settings().knowledge_dir, "fake", fake_embed) > 0
    return session_factory()


@pytest.fixture
def world(database, monkeypatch):
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from backend.app.config import get_settings
    from backend.app.diagnosis.service import DiagnosisService, get_diagnosis_service
    from backend.app.main import app
    from backend.app.recommendation import retriever
    from backend.app.storage import get_storage
    monkeypatch.setattr(retriever, "embed", fake_embed)
    storage, classifier = MemoryStorage(), StubClassifier()
    settings = get_settings().model_copy()
    service = DiagnosisService(classifier, StubExplainer())
    app.dependency_overrides = {get_storage: lambda: storage, get_settings: lambda: settings,
                                get_diagnosis_service: lambda: service}
    with TestClient(app, raise_server_exceptions=False) as client:
        yield SimpleNamespace(client=client, storage=storage, classifier=classifier,
                              settings=settings, sessions=database)
    app.dependency_overrides = {}


@pytest.fixture
def login(world):
    import uuid

    def make(language="en", consent=True):
        who = {"email": f"{uuid.uuid4().hex}@example.com", "password": "a-long-password"}
        r = world.client.post("/api/v1/auth/register",
                              json={**who, "language": language, "consent": consent})
        assert r.status_code == 201, r.text
        token = world.client.post("/api/v1/auth/login", json=who).json()["access_token"]
        return {"Authorization": f"Bearer {token}"}
    return make


@pytest.fixture
def scan(world):
    def send(headers, data=None, crop=None):
        return world.client.post("/api/v1/diagnose", headers=headers, data={"crop": crop} if crop else None,
                                 files={"photo": ("leaf.jpg", data or leaf_photo(), "image/jpeg")})
    return send
