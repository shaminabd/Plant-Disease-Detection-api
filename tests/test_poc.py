"""Tests of the proof of concept. The last two need the exported model (see ml/poc/README.md)."""
import io
import json
import os
from pathlib import Path

import pytest
from PIL import Image

from ml.poc.core import (PLANTDOC_MAP, InvalidImage, decide, leaf_group, load_image,
                         split_groups)

CLASSES = ["a", "b", "c", "d"]
RESULTS = Path(__file__).resolve().parents[1] / "ml" / "poc" / "results"
MODEL = Path(os.environ.get("POC_MODEL", "data/mobilenetv3_large.onnx"))


def encoded(size=(300, 300), fmt="JPEG"):
    buf = io.BytesIO()
    Image.new("RGB", size, (40, 120, 40)).save(buf, fmt)
    return buf.getvalue()


# AT-FR05: format, size and resolution are checked before the model
@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_accepts_jpeg_and_png(fmt):
    assert load_image(encoded(fmt=fmt)).size == (300, 300)


@pytest.mark.parametrize("data", [b"", b"not an image", encoded()[:100], encoded(fmt="GIF"),
                                  encoded(size=(100, 100)), b"0" * (10 * 1024 * 1024 + 1)],
                         ids=["empty", "text", "truncated", "gif", "small", "huge"])
def test_rejects_bad_files(data):  # AT-NFR05
    with pytest.raises(InvalidImage):
        load_image(data)


# AT-FR07: three classes in descending order
def test_top3_is_sorted():
    out = decide([0.05, 0.7, 0.05, 0.2], CLASSES, threshold=0.6)
    assert out["status"] == "ok"
    assert [r["class"] for r in out["top3"]][:2] == ["b", "d"]
    assert len({r["class"] for r in out["top3"]}) == 3


# AT-FR08: below T no single diagnosis is given
def test_threshold_boundary():
    assert decide([0.6, 0.4, 0, 0], CLASSES, threshold=0.6)["status"] == "ok"
    low = decide([0.59, 0.41, 0, 0], CLASSES, threshold=0.6)
    assert low["status"] == "retake" and len(low["candidates"]) == 3


# AT-DR03: photos of one leaf never cross parts
def test_split_keeps_leaf_groups_together():
    rows = [(f"{c}{i}", c, f"{c}-leaf{i // 3}") for c in CLASSES for i in range(60)]
    parts = split_groups(rows)
    groups = [{r[2] for r in parts[k]} for k in ("train", "val", "test")]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert sum(len(v) for v in parts.values()) == len(rows)
    assert split_groups(rows) == parts  # fixed seed, reproducible


def test_leaf_group_uses_leaf_map():
    leaf_map = {"scab 1": ["Apple___Apple_scab:::7.0"]}
    assert leaf_group("x-y___SCAB 1.JPG", leaf_map, "Apple___Apple_scab").endswith(":::7.0")
    assert ":::file:" in leaf_group("x___other.JPG", leaf_map, "Apple___Apple_scab")


def test_field_classes_exist_in_lab_classes():
    info = json.loads((RESULTS / "data.json").read_text())
    assert info["classes"] == 38 and info["leaf_groups_shared_between_parts"] == 0
    assert len(set(PLANTDOC_MAP.values())) == len(PLANTDOC_MAP) <= info["classes"]


needs_model = pytest.mark.skipif(not MODEL.exists(), reason="exported ONNX model not present")


@needs_model
def test_end_to_end_returns_contract():  # AT-FR06
    from ml.poc.predict import Diagnoser
    diagnoser = Diagnoser(MODEL)
    assert len(diagnoser.classes) == 38
    out = diagnoser(encoded())
    assert out["status"] in ("ok", "retake")


@needs_model
def test_onnx_parity_recorded():  # AT-M6
    r = json.loads((RESULTS / "onnx.json").read_text())
    assert r["same_top1"] == r["images"]
