import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from ..config import get_settings
from .embeddings import embed
from .indexer import read_knowledge


def main():
    ap = argparse.ArgumentParser(description="Retrieval hit rate per language, WITHOUT the class filter (first part of M9 and M10).")
    ap.add_argument("--model", default=get_settings().embedding_model)
    ap.add_argument("--out", type=Path, help="JSON file; results of other models in it are kept")
    a = ap.parse_args()
    folder = get_settings().knowledge_dir
    sources, _ = read_knowledge(folder)
    passages = [(s["disease_class"], p["text"]) for s in sources for p in s["passages"]]
    questions = yaml.safe_load((folder / "questions.yaml").read_text(encoding="utf-8"))["questions"]
    known = np.array(embed([t for _, t in passages], "passage", a.model))
    result = {"passages": len(passages), "questions": len(questions)}
    for lang in ("en", "ru", "kk"):
        start = time.perf_counter()
        asked = np.array(embed([q[lang] for q in questions], "query", a.model))
        ms = (time.perf_counter() - start) * 1000 / len(questions)
        order = np.argsort(-asked @ known.T, axis=1)
        ranks = [next(n for n, i in enumerate(row, 1) if passages[i][0] == q["expect"])
                 for q, row in zip(questions, order)]
        result[lang] = {f"hit@{k}": round(float(np.mean([r <= k for r in ranks])), 3) for k in (1, 3, 5)}
        result[lang] |= {"ms_per_question": round(ms, 1), "ranks": ranks}
    print(a.model, json.dumps(result))
    if a.out:
        saved = json.loads(a.out.read_text()) if a.out.exists() else {}
        a.out.write_text(json.dumps(saved | {a.model: result}, indent=1), newline="\n")


if __name__ == "__main__":
    main()
