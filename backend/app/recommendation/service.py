import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..catalog import CLASSES, crop_of
from ..config import Settings
from ..models import Advice, AdviceReference, BaselineAdvice, Diagnosis, Passage
from ..schemas import AdviceItem, AdviceOut, GuideEntry, SourceOut
from .generator import LlmError, generate
from .retriever import find_passages

log = logging.getLogger("plant")

DISCLAIMER = {
    "en": "This information is based on the cited sources and can be wrong. "
          "It does not replace an agronomist.",
    "ru": "Информация основана на указанных источниках и может содержать ошибки. "
          "Она не заменяет консультацию агронома.",
    "kk": "Ақпарат көрсетілген дереккөздерге негізделген және қате болуы мүмкін. "
          "Ол агроном кеңесінің орнын баспайды.",
}
CHEMICAL_WARNING = {
    "en": "Try the non-chemical steps first. Use only products registered in your country, wear "
          "protective equipment, and follow the label for the dose and the waiting period.",
    "ru": "Сначала используйте нехимические меры. Применяйте только препараты, зарегистрированные "
          "в вашей стране, со средствами защиты; дозу и срок ожидания соблюдайте по этикетке.",
    "kk": "Алдымен химиялық емес шараларды қолданыңыз. Еліңізде тіркелген препараттарды ғана "
          "қорғаныс құралдарымен пайдаланып, мөлшері мен күту мерзімін затбелгі бойынша сақтаңыз.",
}
ORDER = {"biological": 0, "cultural": 1, "chemical": 2}
HEALTHY_LIMIT = 5


def in_order(item: dict) -> tuple:
    return item["part"] == "prevention", ORDER[item["type"]]


def baseline_items(db: Session, disease_class: str, language: str) -> list[dict]:
    query = select(BaselineAdvice).where(BaselineAdvice.language == language)
    healthy = CLASSES[disease_class]["healthy"]
    if healthy:
        query = query.join(Passage, Passage.id == BaselineAdvice.passage_id).where(
            Passage.crop == crop_of(disease_class), BaselineAdvice.part == "prevention",
            BaselineAdvice.type != "chemical")
    else:
        query = query.where(BaselineAdvice.disease_class == disease_class)
    items: dict[tuple, dict] = {}
    for row in db.scalars(query.order_by(BaselineAdvice.id)):
        item = items.setdefault((row.part, row.text), {
            "part": row.part, "type": row.type, "text": row.text, "passages": []})
        item["passages"].append(row.passage_id)
    found = list(items.values())
    if healthy:
        found = sorted(found, key=lambda i: -len(i["passages"]))[:HEALTHY_LIMIT]
    return found


def recommend(db: Session, diagnosis: Diagnosis, language: str, settings: Settings) -> Advice:
    saved = db.scalar(select(Advice).where(Advice.diagnosis_id == diagnosis.id,
                                           Advice.language == language)
                      .order_by(Advice.created_at.desc()).limit(1))
    if saved and (saved.mode == "rag" or (saved.mode == "baseline" and not settings.llm_enabled)):
        return saved

    disease_class = diagnosis.top3[0]["class"]
    passages = find_passages(db, disease_class)
    db.rollback()
    mode, items = "none", []
    if passages and settings.llm_enabled:
        try:
            mode, items = "rag", generate(disease_class, language, passages, settings)
        except LlmError as e:
            log.warning("language model failed (%s), using the lookup table", e)
            mode = "none"
    if passages and mode == "none":
        items = baseline_items(db, disease_class, language)
        mode = "baseline" if items else "none"
    if saved and saved.mode == mode:
        return saved

    items.sort(key=in_order)
    advice = Advice(diagnosis_id=diagnosis.id, language=language, mode=mode,
                    llm_model=settings.llm_model if mode == "rag" else None,
                    items=[{k: i[k] for k in ("part", "type", "text")} for i in items],
                    references=[AdviceReference(item_no=n, passage_id=p)
                                for n, i in enumerate(items) for p in i["passages"]])
    db.add(advice)
    db.commit()
    return advice


def shown(items: list[dict], passages: dict[str, Passage], language: str) -> dict:
    order = {p: n for n, p in enumerate(dict.fromkeys(p for i in items for p in i["passages"]), 1)}
    return dict(
        language=language,
        items=[AdviceItem(part=i["part"], type=i["type"], text=i["text"],
                          references=[order[p] for p in i["passages"]]) for i in items],
        sources=[SourceOut(number=n, passage_id=p, title=passages[p].source.title,
                           publisher=passages[p].source.publisher, url=passages[p].source.url,
                           passage=passages[p].text) for p, n in order.items()],
        disclaimer=DISCLAIMER[language],
        chemical_warning=CHEMICAL_WARNING[language]
        if any(i["type"] == "chemical" for i in items) else None)


def advice_out(advice: Advice) -> AdviceOut:
    refs = sorted(advice.references, key=lambda r: (r.item_no, r.passage_id))
    items = [{**item, "passages": [r.passage_id for r in refs if r.item_no == n]}
             for n, item in enumerate(advice.items)]
    return AdviceOut(status="ok" if items else "no_verified_advice", mode=advice.mode,
                     diagnosis_id=advice.diagnosis_id, ai_generated=advice.mode == "rag",
                     **shown(items, {r.passage_id: r.passage for r in refs}, advice.language))


def guide_entry(db: Session, disease_class: str, language: str) -> GuideEntry:
    info = CLASSES[disease_class]
    passages = {p.id: p for p in db.scalars(
        select(Passage).where(Passage.disease_class == disease_class, Passage.active)
        .order_by(Passage.id))}
    items = [i for i in baseline_items(db, disease_class, language)
             if all(p in passages for p in i["passages"])]
    return GuideEntry(disease_class=disease_class, crop_id=crop_of(disease_class),
                      crop=info["crop"], disease=info["disease"],
                      signs=[p.text for p in passages.values() if p.part == "symptoms"],
                      **shown(sorted(items, key=in_order), passages, language))
