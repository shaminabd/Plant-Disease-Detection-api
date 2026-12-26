import io

import numpy as np
import pytest
from conftest import leaf_photo
from PIL import Image, ImageFilter

from backend.app.catalog import CLASSES
from backend.app.diagnosis.checks import InvalidImage, load_image, quality_problem
from backend.app.diagnosis.classifier import decide, preprocess

NAMES = ["a", "b", "c", "d"]


@pytest.mark.parametrize("data,code", [
    (b"", "empty_file"), (b"not an image", "broken_file"), (leaf_photo()[:900], "broken_file"),
    (leaf_photo(fmt="GIF"), "wrong_format"), (leaf_photo(size=(100, 400)), "too_small"),
    (b"0" * (10 * 1024 * 1024 + 1), "too_large"),
], ids=["empty", "text", "truncated", "gif", "small", "huge"])
def test_bad_files_are_rejected_with_a_reason(data, code):
    with pytest.raises(InvalidImage) as e:
        load_image(data)
    assert e.value.code == code


def test_image_with_too_many_pixels_is_rejected_before_decoding():
    buf = io.BytesIO()
    Image.new("1", (9000, 9000)).save(buf, "PNG")
    with pytest.raises(InvalidImage) as e:
        load_image(buf.getvalue())
    assert e.value.code == "too_large"


@pytest.mark.parametrize("fmt", ["JPEG", "PNG"])
def test_jpeg_and_png_are_accepted(fmt):
    assert load_image(leaf_photo(fmt=fmt)).mode == "RGB"


def test_dark_and_blurred_photos():
    good = load_image(leaf_photo())
    assert quality_problem(good) is None
    assert quality_problem(good.point(lambda v: v // 10)) == "dark"
    assert quality_problem(good.filter(ImageFilter.GaussianBlur(12))) == "blurry"


def test_top3_is_sorted_and_different():
    out = decide(np.array([.05, .7, .02, .2, .03]), NAMES, 0.6)
    assert out["status"] == "ok" and [p["class"] for p in out["top3"]] == ["b", "d", "a"]


def test_threshold_boundary():
    assert decide(np.array([.6, .4, 0, 0, 0]), NAMES, 0.6)["status"] == "ok"
    low = decide(np.array([.59, .41, 0, 0, 0]), NAMES, 0.6)
    assert (low["status"], low["reason"], len(low["top3"])) == ("retake", "low_confidence", 3)


def test_not_a_leaf_gives_no_candidates():
    out = decide(np.array([.3, .1, 0, 0, .6]), NAMES, 0.2)
    assert out == {"status": "retake", "reason": "not_a_leaf", "top3": []}


CROPS = ["Tomato___a", "Tomato___b", "Potato___a", "Potato___b"]


def test_named_crop_limits_the_answer():
    p = np.array([.1, .3, .5, .05, .05])
    out = decide(p, CROPS, 0.6, "Tomato")
    assert [(t["class"], t["confidence"]) for t in out["top3"]] == [("Tomato___b", .75), ("Tomato___a", .25)]
    assert out["status"] == "ok" and decide(p, CROPS, 0.6)["reason"] == "low_confidence"


def test_wrong_crop_or_no_plant_gives_no_diagnosis():
    other = decide(np.array([.001, .001, .9, .09, .008]), CROPS, 0.6, "Tomato", 0.01)
    assert other == {"status": "retake", "reason": "other_crop", "top3": []}
    assert decide(np.array([.3, .1, 0, 0, .6]), CROPS, 0.2, "Tomato")["reason"] == "not_a_leaf"


def test_class_catalogue():
    assert len(CLASSES) == 84 and sum(c["healthy"] for c in CLASSES.values()) == 21
    assert all(set(c[k]) == {"kk", "ru", "en"} and all(c[k].values())
               for c in CLASSES.values() for k in ("crop", "disease"))


def test_model_sees_the_whole_photo():
    img = Image.new("RGB", (640, 480), (255, 0, 0))
    img.paste((0, 0, 255), (0, 0, 40, 480))
    x = preprocess(img, {"size": 288, "mean": [0, 0, 0], "std": [1, 1, 1]})
    assert x.shape == (1, 3, 288, 288)
    assert x[0, 2, 144, 2] == 1 and x[0, 0, 144, 200] == 1
