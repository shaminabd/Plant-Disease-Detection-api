import io
import re
import uuid
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from conftest import leaf_photo
from PIL import Image

from backend.app.config import ROOT
from backend.app.recommendation import service

V1 = "/api/v1"


def test_contract_file_is_up_to_date():
    from backend.app.main import contract
    assert (ROOT / "backend" / "openapi.json").read_text(encoding="utf-8") == contract(), \
        "run: python -m backend.app.main > backend/openapi.json"


def test_migrations_match_the_models(database):
    from alembic import command
    from alembic.config import Config
    command.check(Config(str(ROOT / "backend" / "alembic.ini")))


def test_health(world):
    r = world.client.get(f"{V1}/health")
    assert r.status_code == 200 and r.json()["database"] is True


def test_register_and_login(world):
    who = {"email": f"{uuid.uuid4().hex}@Example.com", "password": "a-long-password"}
    assert world.client.post(f"{V1}/auth/register", json=who).status_code == 201
    again = {**who, "email": who["email"].lower()}
    r = world.client.post(f"{V1}/auth/register", json=again)
    assert (r.status_code, r.json()["code"]) == (409, "email_taken")
    assert world.client.post(f"{V1}/auth/login", json=again).status_code == 200
    r = world.client.post(f"{V1}/auth/login", json={**who, "password": "wrong"})
    assert (r.status_code, r.json()["code"]) == (401, "wrong_credentials")
    from sqlalchemy import text
    with world.sessions() as db:
        stored = db.scalar(text("SELECT password_hash FROM users WHERE email = :e"),
                           {"e": again["email"]})
    assert stored.startswith("$argon2id$")


@pytest.mark.parametrize("change,code", [({"email": "x"}, "invalid_email"),
                                         ({"password": "short"}, "invalid_password")])
def test_register_rejects_bad_input(world, change, code):
    r = world.client.post(f"{V1}/auth/register",
                          json={"email": "a@example.com", "password": "a-long-password", **change})
    assert (r.status_code, r.json()["code"]) == (422, code)


def test_everything_except_login_needs_a_token(world):
    from backend.app.main import app
    open_paths = {f"{V1}/health", f"{V1}/auth/register", f"{V1}/auth/login"}
    checked = 0
    for path, methods in app.openapi()["paths"].items():
        for method in methods:
            if path not in open_paths:
                url = re.sub(r"\{.*?\}", str(uuid.uuid4()), path)
                assert world.client.request(method, url).status_code == 401, (method, path)
                checked += 1
    assert checked >= 9


def test_expired_or_forged_token(world, login):
    headers = login()
    user = world.client.get(f"{V1}/auth/me", headers=headers).json()["id"]
    now = datetime.now(timezone.utc)
    for exp, secret in ((now - timedelta(seconds=5), world.settings.jwt_secret),
                        (now + timedelta(hours=1), "another-secret-another-secret-123")):
        token = jwt.encode({"sub": user, "exp": exp}, secret, algorithm="HS256")
        r = world.client.get(f"{V1}/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert r.status_code == 401


def test_language_is_saved(world, login):
    headers = login("kk")
    world.client.patch(f"{V1}/auth/me", headers=headers, json={"language": "ru"})
    assert world.client.get(f"{V1}/auth/me", headers=headers).json()["language"] == "ru"


def test_diagnosis_is_saved_with_photo_and_heatmap(world, login, scan):
    headers = login()
    first, second = scan(headers).json(), scan(headers).json()
    assert first["status"] == "ok" and first["ai_generated"] is True
    assert first["predictions"][0]["disease_class"] == "Tomato___Late_blight"
    assert len(first["predictions"]) == 3
    history = world.client.get(f"{V1}/history", headers=headers).json()
    assert [h["id"] for h in history] == [second["id"], first["id"]]
    sizes = [Image.open(io.BytesIO(world.client.get(first[k], headers=headers).content)).size
             for k in ("photo_url", "heatmap_url")]
    assert sizes == [(400, 300), (400, 300)]


def test_gps_is_not_stored(world, login, scan):
    exif = Image.Exif()
    exif.get_ifd(0x8825)[2] = (43.0, 14.0, 0.0)
    exif[0x010F] = "PhoneMaker"
    data = leaf_photo(exif=exif)
    assert b"PhoneMaker" in data
    scan(login(), data)
    assert all(b"PhoneMaker" not in f for f in world.storage.files.values())


@pytest.mark.parametrize("cls,confidence,reason,candidates", [
    ("Tomato___Late_blight", 0.5, "low_confidence", 3), ("not_a_leaf", 0.9, "not_a_leaf", 0)])
def test_retake(world, login, scan, cls, confidence, reason, candidates):
    headers = login()
    world.classifier.answer(cls, confidence)
    r = scan(headers).json()
    assert (r["status"], r["retake_reason"], len(r["predictions"])) == ("retake", reason, candidates)
    assert r["photo_url"] is None and not world.storage.files
    assert world.client.get(f"{V1}/history", headers=headers).json() == []
    r = world.client.post(f"{V1}/recommend", headers=headers, json={"diagnosis_id": r["id"]})
    assert r.status_code == 409


@pytest.mark.parametrize("data", [b"text", leaf_photo(size=(50, 50)), b"0" * 10_500_000],
                         ids=["text", "small", "huge"])
def test_bad_files_give_422(login, scan, data):
    r = scan(login(), data)
    assert r.status_code == 422 and r.json()["code"]


def test_no_scan_without_consent(world, login, scan):
    headers = login(consent=False)
    r = scan(headers)
    assert (r.status_code, r.json()["code"]) == (403, "consent_required")
    world.client.patch(f"{V1}/auth/me", headers=headers, json={"consent": True})
    assert scan(headers).status_code == 200


def test_users_cannot_reach_each_others_entries(world, login, scan):
    owner, other = login(), login()
    d = scan(owner).json()
    url = f"{V1}/history/{d['id']}"
    for method, path in (("GET", url), ("DELETE", url), ("GET", d["photo_url"]),
                         ("GET", d["heatmap_url"])):
        assert world.client.request(method, path, headers=other).status_code == 404
    r = world.client.post(f"{V1}/recommend", headers=other, json={"diagnosis_id": d["id"]})
    assert r.status_code == 404
    assert world.client.get(f"{V1}/history", headers=other).json() == []
    assert world.client.get(url, headers=owner).status_code == 200


def test_delete_entry_and_account(world, login, scan):
    headers = login()
    first, _ = scan(headers).json(), scan(headers).json()
    world.client.post(f"{V1}/recommend", headers=headers, json={"diagnosis_id": first["id"]})
    assert len(world.storage.files) == 4
    assert world.client.delete(f"{V1}/history/{first['id']}", headers=headers).status_code == 204
    assert len(world.storage.files) == 2
    assert world.client.delete(f"{V1}/auth/me", headers=headers).status_code == 204
    assert not world.storage.files
    assert world.client.get(f"{V1}/history", headers=headers).status_code == 401


def advise(world, headers, diagnosis, **extra):
    r = world.client.post(f"{V1}/recommend", headers=headers,
                          json={"diagnosis_id": diagnosis["id"], **extra})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize("language", ["kk", "ru", "en"])
def test_baseline_advice(world, login, scan, language):
    headers = login(language)
    a = advise(world, headers, scan(headers).json())
    assert (a["status"], a["mode"], a["language"]) == ("ok", "baseline", language)
    assert a["disclaimer"] and a["chemical_warning"] and a["ai_generated"] is False
    assert {i["part"] for i in a["items"]} == {"treatment", "prevention"}
    numbers = {s["number"] for s in a["sources"]}
    assert all(set(i["references"]) <= numbers for i in a["items"])
    assert all(s["url"].startswith("https://") for s in a["sources"])
    treatment = [i["type"] for i in a["items"] if i["part"] == "treatment"]
    assert treatment[-1] == "chemical" and treatment.count("chemical") == 1


def test_disease_without_a_source(world, login, scan):
    from sqlalchemy import update

    from backend.app.models import Passage

    def switch(active):
        with world.sessions() as db:
            db.execute(update(Passage).where(Passage.disease_class == "Grape___Black_rot")
                       .values(active=active))
            db.commit()

    world.classifier.answer("Grape___Black_rot", 0.9)
    headers = login()
    d = scan(headers).json()
    switch(False)
    try:
        a = advise(world, headers, d)
        assert (a["status"], a["mode"], a["items"]) == ("no_verified_advice", "none", [])
    finally:
        switch(True)
    assert advise(world, headers, d)["status"] == "ok"


def test_healthy_plant_is_not_told_to_spray(world, login, scan):
    world.classifier.answer("Peach___healthy", 0.9)
    headers = login()
    a = advise(world, headers, scan(headers).json())
    assert a["items"] and all(i["type"] != "chemical" for i in a["items"])


def test_healthy_leaf_gets_prevention_only(world, login, scan):
    world.classifier.answer("Tomato___healthy", 0.9)
    headers = login()
    d = scan(headers).json()
    assert d["predictions"][0]["healthy"] is True
    a = advise(world, headers, d)
    assert {i["part"] for i in a["items"]} == {"prevention"} and len(a["items"]) == 5


def test_llm_advice_is_used_saved_and_shown_in_history(world, login, scan, monkeypatch):
    calls = []

    def writer(cls, language, passages, settings):
        calls.append([p.disease_class for p in passages])
        return [{"part": "treatment", "type": "chemical", "text": "Spray.", "passages": [passages[0].id]},
                {"part": "treatment", "type": "cultural", "text": "Pull out.", "passages": [passages[1].id]},
                {"part": "prevention", "type": "cultural", "text": "Rotate.", "passages": [passages[0].id]}]
    monkeypatch.setattr(service, "generate", writer)
    world.settings.llm_base_url, world.settings.llm_model = "http://llm", "test-model"
    headers = login()
    d = scan(headers).json()
    a = advise(world, headers, d)
    assert a["mode"] == "rag" and a["ai_generated"] is True
    assert [i["text"] for i in a["items"]] == ["Pull out.", "Spray.", "Rotate."]
    assert advise(world, headers, d) == a and len(calls) == 1
    assert set(calls[0]) == {"Tomato___Late_blight"}
    entry = world.client.get(f"{V1}/history/{d['id']}", headers=headers).json()
    assert entry["advice"] == a


def test_llm_failure_falls_back_and_recovers(world, login, scan, monkeypatch):
    from backend.app.recommendation.generator import LlmError

    def broken(*_):
        raise LlmError("down")
    monkeypatch.setattr(service, "generate", broken)
    world.settings.llm_base_url, world.settings.llm_model = "http://llm", "test-model"
    headers = login()
    d = scan(headers).json()
    assert advise(world, headers, d)["mode"] == "baseline"
    monkeypatch.setattr(service, "generate", lambda c, l, p, s: [
        {"part": "prevention", "type": "cultural", "text": "Rotate.", "passages": [p[0].id]}])
    assert advise(world, headers, d)["mode"] == "rag"


def test_advice_without_embedding_model(world, login, scan, monkeypatch):
    from backend.app.recommendation import retriever

    def broken(*_):
        raise OSError("no model")
    monkeypatch.setattr(retriever, "embed", broken)
    headers = login()
    assert advise(world, headers, scan(headers).json())["status"] == "ok"


def test_indexing_twice_changes_nothing(world):
    from conftest import fake_embed

    from backend.app.recommendation.indexer import index
    with world.sessions() as db:
        assert index(db, ROOT / "knowledge-base", "fake", fake_embed) == 0


def test_named_crop_changes_the_diagnosis(world, login, scan):
    headers = login()
    world.classifier.answer("Tomato___Late_blight", 0.5)
    assert scan(headers).json()["retake_reason"] == "low_confidence"
    r = scan(headers, crop="Tomato").json()
    assert r["status"] == "ok" and r["named_crop"]["en"] == "Tomato"
    assert all(p["crop"]["en"] == "Tomato" for p in r["predictions"])
    r = scan(headers, crop="Banana")
    assert (r.status_code, r.json()["code"]) == (422, "invalid_crop")


def test_crop_that_is_not_on_the_photo(world, login, scan):
    world.classifier.answer("Tomato___Late_blight", 0.999)
    r = scan(login(), crop="Potato").json()
    assert (r["status"], r["retake_reason"], r["predictions"]) == ("retake", "other_crop", [])


def test_feedback_is_saved_and_can_be_removed(world, login, scan):
    headers = login()
    url = f"{V1}/history/{scan(headers).json()['id']}"
    assert world.client.get(url, headers=headers).json()["helpful"] is None
    for mark in (True, False, None):
        assert world.client.patch(url, headers=headers, json={"helpful": mark}).status_code == 200
        assert world.client.get(url, headers=headers).json()["helpful"] is mark
    assert world.client.patch(url, headers=login(), json={"helpful": True}).status_code == 404
    assert world.client.patch(url, headers=headers, json={}).status_code == 422


def test_guide_lists_diseases_with_a_source(world, login):
    g = world.client.get(f"{V1}/guide", headers=login()).json()
    assert len(g["diseases"]) == 63
    crops = {c["id"] for c in g["crops"]}
    assert len(crops) == 22 and "Raspberry" not in crops


@pytest.mark.parametrize("language", ["kk", "ru", "en"])
def test_every_guide_page_opens_and_has_sources(world, login, language):
    headers = login(language)
    for d in world.client.get(f"{V1}/guide", headers=headers).json()["diseases"]:
        e = world.client.get(f"{V1}/guide/{d['disease_class']}", headers=headers).json()
        assert e["items"] and e["disclaimer"] and e["language"] == language, d
        numbers = {s["number"] for s in e["sources"]}
        assert all(set(i["references"]) <= numbers and i["references"] for i in e["items"])
        assert bool(e["chemical_warning"]) == any(i["type"] == "chemical" for i in e["items"])


@pytest.mark.parametrize("name", ["Tomato___healthy", "Banana___Rust"])
def test_guide_has_no_page_for_it(world, login, name):
    assert world.client.get(f"{V1}/guide/{name}", headers=login()).status_code == 404
