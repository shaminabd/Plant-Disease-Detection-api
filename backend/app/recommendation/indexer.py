import argparse
from pathlib import Path

import yaml
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from ..catalog import CLASSES, crop_of
from ..config import get_settings
from ..db import session_factory
from ..models import BaselineAdvice, Passage, Source
from .embeddings import embed

LANGUAGES = ("kk", "ru", "en")


def read_knowledge(folder: Path) -> tuple[list[dict], dict]:
    sources = yaml.safe_load((folder / "sources.yaml").read_text(encoding="utf-8"))
    baseline = yaml.safe_load((folder / "baseline.yaml").read_text(encoding="utf-8"))
    passages: dict[str, tuple[str, str]] = {}
    for s in sources:
        for key in ("id", "title", "publisher", "url", "type", "language", "licence_note"):
            if not s.get(key):
                raise ValueError(f"source {s.get('id')}: {key} is empty")
        if s["disease_class"] not in CLASSES:
            raise ValueError(f"source {s['id']}: unknown class {s['disease_class']}")
        for p in s["passages"]:
            if p["id"] in passages:
                raise ValueError(f"passage {p['id']} is repeated")
            if p["part"] not in ("symptoms", "treatment", "prevention"):
                raise ValueError(f"passage {p['id']}: unknown part {p['part']}")
            passages[p["id"]] = (s["disease_class"], p["part"])
    for name, action in baseline["actions"].items():
        if action["type"] not in ("cultural", "biological", "chemical"):
            raise ValueError(f"action {name}: unknown type")
        if any(not action.get(lang) for lang in LANGUAGES):
            raise ValueError(f"action {name}: a language is missing")
    for cls, parts in baseline["advice"].items():
        for part, items in parts.items():
            for action, passage in items.items():
                if action not in baseline["actions"] or passages.get(passage) != (cls, part):
                    raise ValueError(f"{cls}/{part}: {action} -> {passage} does not match")
    return sources, baseline


def index(db: Session, folder: Path, model: str, embed_fn=embed) -> int:
    sources, baseline = read_knowledge(folder)
    old = {p.id: p for p in db.scalars(select(Passage))}
    new, ids = [], []
    for s in sources:
        db.merge(Source(**{k: s[k] for k in ("id", "title", "publisher", "url", "type",
                                             "language", "licence_note")}))
        for p in s["passages"]:
            ids.append(p["id"])
            row = dict(id=p["id"], source_id=s["id"], disease_class=s["disease_class"],
                       crop=crop_of(s["disease_class"]), part=p["part"], text=p["text"],
                       active=True, embedding_model=model)
            before = old.get(p["id"])
            if before and (before.text, before.embedding_model) == (p["text"], model):
                for key, value in row.items():
                    setattr(before, key, value)
            else:
                new.append(row)
    db.flush()
    if new:
        for row, vector in zip(new, embed_fn([r["text"] for r in new], "passage", model)):
            db.merge(Passage(**row, embedding=vector))
        db.flush()
    db.execute(update(Passage).where(Passage.id.not_in(ids)).values(active=False))
    db.execute(delete(BaselineAdvice))
    for cls, parts in baseline["advice"].items():
        for part, items in parts.items():
            for n, (name, passage) in enumerate(items.items()):
                action = baseline["actions"][name]
                db.add_all(BaselineAdvice(disease_class=cls, language=lang, part=part,
                                          type=action["type"], item_no=n, text=action[lang],
                                          passage_id=passage) for lang in LANGUAGES)
    db.commit()
    return len(new)


def coverage(folder: Path) -> str:
    sources, baseline = read_knowledge(folder)
    diseases = [c for c, info in CLASSES.items() if not info["healthy"]]
    lines, covered = [], 0
    for c in diseases:
        own = [s for s in sources if s["disease_class"] == c]
        n = {part: sum(p["part"] == part for s in own for p in s["passages"])
             for part in ("symptoms", "treatment", "prevention")}
        covered += bool(own)
        lines.append(f"| {CLASSES[c]['crop']['en']}: {CLASSES[c]['disease']['en']} | {len(own)} | "
                     f"{n['symptoms']} | {n['treatment']} | {n['prevention']} | "
                     f"{'yes' if c in baseline['advice'] else 'no'} |")
    unreviewed = sum(not s.get("reviewed_by") for s in sources)
    return "\n".join([
        "# Knowledge base coverage (FR-36)", "",
        "Written by `python -m backend.app.recommendation.indexer --coverage`. Do not edit.", "",
        f"**{covered} of {len(diseases)} disease classes** have a source. For the others the "
        'system answers "no verified advice" (FR-16).', "",
        f"Sources not yet checked by a second team member: {unreviewed} of {len(sources)}.", "",
        "| Disease class | Sources | Symptoms | Treatment | Prevention | Lookup table |",
        "|---|---|---|---|---|---|", *lines, ""])


def main():
    ap = argparse.ArgumentParser(description="Fills the knowledge base from knowledge-base/*.yaml (FR-34 to FR-36).")
    ap.add_argument("--coverage", type=Path)
    a = ap.parse_args()
    s = get_settings()
    if a.coverage:
        a.coverage.write_text(coverage(s.knowledge_dir), encoding="utf-8", newline="\n")
    with session_factory()() as db:
        print("new embeddings:", index(db, s.knowledge_dir, s.embedding_model))


if __name__ == "__main__":
    main()
