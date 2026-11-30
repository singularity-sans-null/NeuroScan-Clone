import numpy as np
import pytest

import core
from conftest import make_phantom

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


# FILENAMES

@pytest.mark.parametrize("name, expected", [
    ("NS001_24_Male.png", ("NS001", 24, "Male")),
    ("NS002_45_Female.jpg", ("NS002", 45, "Female")),
    ("NS003_31_M.png", ("NS003", 31, "Male")),
    ("NS004_60_f.dcm", ("NS004", 60, "Female")),
    ("NS005_0_FEMALE.png", ("NS005", 0, "Female")),
])
def test_parse_patient_filename(name, expected):
    assert core.parse_patient_filename(name) == expected


@pytest.mark.parametrize("name, message", [
    ("scan.png", "PATIENTID_AGE_SEX"),
    ("NS001_24.png", "PATIENTID_AGE_SEX"),
    ("NS001_old_Male.png", "number"),
    ("NS001_130_Male.png", "between 0 and 120"),
    ("NS001_24_X.png", "Male, Female"),
    ("NS001_24_Mx.png", "Male, Female"),
    ("_24_Male.png", "empty"),
])
def test_parse_patient_filename_errors(name, message):
    with pytest.raises(ValueError, match=message):
        core.parse_patient_filename(name)


def test_natural_sort():
    names = ["slice_10.png", "slice_2.png", "Slice_1.png"]
    assert sorted(names, key=core.natural_sort_key) == ["Slice_1.png", "slice_2.png", "slice_10.png"]


def test_duplicates_and_unique_names():
    assert core.find_duplicates(["a", "b", "a", "c", "b", "a"]) == ["a", "b"]
    used = set()
    assert [core.unique_name("r", used) for _ in range(3)] == ["r", "r_2", "r_3"]


def test_safe_filename():
    assert core.safe_filename("NS 001/../x") == "NS-001-..-x"
    assert core.safe_filename("///") == "patient"


def test_class_names():
    assert not core.is_tumor_class("notumor")
    assert not core.is_tumor_class("No Tumor")
    assert core.is_tumor_class("glioma")
    assert core.display_class("notumor") == "No Tumor"
    assert core.display_class("pituitary") == "Pituitary"


# CONFIDENCE

def test_high_confidence():
    a = core.assess_confidence([0.95, 0.03, 0.01, 0.01], CLASSES)
    assert a["level"] == "high" and not a["needs_review"]
    assert a["top_name"] == "glioma" and a["second_name"] == "meningioma"


def test_low_confidence_from_probability():
    a = core.assess_confidence([0.20, 0.10, 0.15, 0.55], CLASSES)
    assert a["level"] == "low" and a["needs_review"]


def test_low_confidence_from_margin():
    a = core.assess_confidence([0.52, 0.01, 0.01, 0.46], CLASSES)
    assert a["level"] == "low"


def test_known_confusion_mentioned_unless_high():
    moderate = core.assess_confidence([0.70, 0.28, 0.01, 0.01], CLASSES)
    assert moderate["level"] == "moderate"
    assert "Glioma and meningioma" in moderate["message"]
    high = core.assess_confidence([0.90, 0.08, 0.01, 0.01], CLASSES)
    assert "Glioma and meningioma" not in high["message"]


def test_moderate_confidence():
    a = core.assess_confidence([0.05, 0.03, 0.75, 0.17], CLASSES)
    assert a["level"] == "moderate"
    assert "Glioma and meningioma" not in a["message"]


# AGREEMENT

def test_agreement():
    assert core.check_agreement("notumor", 0, 0.0) is None
    assert core.check_agreement("glioma", 500, 1.0) is None
    assert "no tumor" in core.check_agreement("notumor", 2000, 4.0)
    assert core.check_agreement("notumor", 10, 0.02) is None  # specks are tolerated
    assert "no tumor region" in core.check_agreement("glioma", 0, 0.0)


# MRI CHECK

def test_mri_phantom_passes():
    assert core.check_mri_like(make_phantom()) == []


def test_colour_photo_flagged():
    rng = np.random.default_rng(1)
    photo = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    reasons = core.check_mri_like(photo)
    assert any("colour" in r for r in reasons)


def test_bright_document_flagged():
    page = np.full((400, 300, 3), 245, np.uint8)
    page[100:110, 50:250] = 20   # a line of "text"
    reasons = core.check_mri_like(page)
    assert any("dark background" in r for r in reasons)


def test_blank_and_tiny_flagged():
    assert any("blank" in r for r in core.check_mri_like(np.zeros((128, 128, 3), np.uint8)))
    assert any("small" in r for r in core.check_mri_like(make_phantom(size=32)))
    wide = np.zeros((100, 400, 3), np.uint8)
    wide[30:70, 100:300] = 120
    assert any("shape" in r for r in core.check_mri_like(wide))


def test_grayscale_2d_input_supported():
    assert core.check_mri_like(make_phantom()[..., 0]) == []


# AGGREGATION & COMPARISON

def _slice(name, probs, tumor_px):
    return {"prediction_name": name, "probabilities": np.array(probs),
            "confidence": max(probs), "tumor_pixels": tumor_px, "total_pixels": 100}


def test_aggregate_slices():
    results = [
        _slice("glioma", [0.8, 0.1, 0.05, 0.05], 10),
        _slice("meningioma", [0.3, 0.6, 0.05, 0.05], 20),
        _slice("notumor", [0.0, 0.0, 1.0, 0.0], 0),
    ]
    agg = core.aggregate_slices(results, CLASSES)
    assert agg["pertinent_count"] == 2
    assert agg["best_class"] == "glioma"          # avg 0.55 vs 0.35
    assert agg["avg_confidence"] == pytest.approx(0.7)
    assert agg["tumor_pixels"] == 30 and agg["tumor_pct"] == pytest.approx(10.0)


def test_aggregate_no_tumor():
    agg = core.aggregate_slices([_slice("notumor", [0, 0, 1, 0], 0)], CLASSES)
    assert agg["best_class"] is None and agg["avg_confidence"] is None


@pytest.mark.parametrize("base, follow, trend", [
    (0, 0, "absent"),
    (0, 5, "new"),
    (5, 0, "resolved"),
    (100, 105, "stable"),
    (100, 150, "grew"),
    (100, 50, "shrank"),
])
def test_compare_measurements(base, follow, trend):
    assert core.compare_measurements(base, follow)["trend"] == trend


def test_compare_percent():
    assert core.compare_measurements(80, 100)["change_pct"] == pytest.approx(25.0)


def test_metrics_consistent():
    m = core.MODEL_METRICS
    confusion = np.asarray(m["confusion"])
    assert confusion.sum() == m["test_images"]
    assert np.trace(confusion) / confusion.sum() == pytest.approx(m["accuracy"], abs=1e-4)
    for i, name in enumerate(m["classes"]):
        assert confusion[i].sum() == m["per_class"][name]["support"]
