import json
from types import SimpleNamespace

import httpx
import pytest

from backend.app.config import ROOT, Settings
from backend.app.recommendation import generator as g
from backend.app.recommendation.indexer import read_knowledge

PASSAGES = [SimpleNamespace(id="p1", text="Copper is repeated every 10 to 14 days."),
            SimpleNamespace(id="p2", text="Rotate crops and remove residue.")]
LATE = "Tomato___Late_blight"


def item(text, refs, type="cultural"):
    return {"text": text, "refs": refs, "type": type}


def ask(answer, language="en", status=200, seen=None):
    def server(request):
        if seen is not None:
            seen.append(request)
        content = answer if isinstance(answer, str) else json.dumps(answer)
        return httpx.Response(status, json={"choices": [{"message": {"content": content}}]})
    settings = Settings(llm_base_url="http://llm/v1", llm_model="m", llm_api_key="k",
                        jwt_secret="x" * 32)
    return g.generate(LATE, language, PASSAGES, settings,
                      httpx.Client(transport=httpx.MockTransport(server)))


GOOD = {"treatment": [item("Apply copper every 10 to 14 days.", [1])],
        "prevention": [item("Rotate crops.", [2])]}


def test_files_are_consistent():
    sources, baseline = read_knowledge(ROOT / "knowledge-base")
    assert all(s["url"].startswith("https://") for s in sources)
    assert set(baseline["advice"]) == {s["disease_class"] for s in sources}


def test_every_baseline_class_has_treatment_and_prevention():
    _, baseline = read_knowledge(ROOT / "knowledge-base")
    assert all(a["treatment"] and a["prevention"] for a in baseline["advice"].values())


def test_good_answer_is_accepted_and_copper_is_marked_chemical():
    items = ask(GOOD)
    assert [(i["part"], i["type"], i["passages"]) for i in items] == [
        ("treatment", "chemical", ["p1"]), ("prevention", "cultural", ["p2"])]


@pytest.mark.parametrize("bad", [
    item("Remove sick leaves.", []), item("Remove sick leaves.", [9]),
    item("Apply copper every 5 days.", [1]), item("Apply copper now.", [2]),
    item("Use mancozeb on the plants.", [1]), item("Удалите больные листья.", [2]),
], ids=["no reference", "unknown reference", "invented number", "ingredient of another passage",
        "invented ingredient", "wrong language"])
def test_unsupported_items_are_dropped(bad):
    items = ask({**GOOD, "treatment": GOOD["treatment"] + [bad]})
    assert len(items) == 2 and bad["text"] not in [i["text"] for i in items]


@pytest.mark.parametrize("word,language,found", [
    ("Мыс препаратын қолданыңыз", "kk", True), ("Мысалы, суарыңыз", "kk", False),
    ("Обработайте серой", "ru", True), ("Признаки серой пятнистости", "ru", False)])
def test_ingredient_words(word, language, found):
    problem = g.problem_with(g._Item(text=word, type="cultural", refs=[2]), PASSAGES, language)
    assert bool(problem) == found


@pytest.mark.parametrize("answer,status", [("not json", 200), ("{}", 200), (GOOD, 500), (GOOD, 429)])
def test_bad_answers_raise_llm_error(answer, status):
    with pytest.raises(g.LlmError):
        ask(answer, status=status)


def test_only_text_is_sent():
    seen = []
    ask(GOOD, seen=seen)
    body = json.loads(seen[0].content)
    assert set(body) == {"model", "temperature", "response_format", "messages"}
    data = json.loads(body["messages"][1]["content"])
    assert set(data) == {"crop", "disease", "name_in_answer", "parts", "passages"}
