"""
core.py
-------
Framework-free NeuroScan logic: filename parsing, confidence assessment,
model/segmentation agreement, MRI plausibility checks, slice aggregation
and longitudinal comparison.

Nothing here imports Streamlit or PyTorch, so it is fast to unit test.
"""

from pathlib import Path
import re

import numpy as np


APP_VERSION = "1.1.0"

SEXES = ("Male", "Female")


# MODEL EVALUATION (held-out test set, see model_assessment.txt)

MODEL_METRICS = {
    "test_images": 1311,
    "accuracy": 0.9245,
    "precision": 0.9252,
    "recall": 0.9245,
    "f1": 0.9238,
    # Order matches the confusion matrix rows/columns.
    "classes": ["glioma", "meningioma", "notumor", "pituitary"],
    "per_class": {
        "glioma": {"precision": 0.95, "recall": 0.84, "f1": 0.89, "support": 300},
        "meningioma": {"precision": 0.84, "recall": 0.86, "f1": 0.85, "support": 306},
        "notumor": {"precision": 0.96, "recall": 0.99, "f1": 0.98, "support": 405},
        "pituitary": {"precision": 0.93, "recall": 0.98, "f1": 0.96, "support": 300},
    },
    # Rows: true class, columns: predicted class.
    "confusion": [
        [252, 43, 0, 5],
        [11, 263, 16, 16],
        [1, 2, 402, 0],
        [0, 4, 1, 295],
    ],
}


# CLASS NAMES

def is_tumor_class(name):
    """True for any tumor class. Handles 'no tumor', 'notumor', 'no_tumor'."""
    normalized = str(name).lower().replace(" ", "").replace("_", "")
    return normalized != "notumor"


def display_class(name):
    return str(name).title() if is_tumor_class(name) else "No Tumor"


def class_note(name):
    notes = {
        "glioma": "Glial-cell tumor pattern identified by the classifier.",
        "meningioma": "Meningeal tumor pattern identified by the classifier.",
        "pituitary": "Pituitary-region tumor pattern identified by the classifier.",
    }
    return notes.get(str(name).lower(), "Tumor pattern identified by the classifier.")


# PATIENT DETAILS

def normalize_sex(value):
    """Map M / F / Male / Female (any case) to 'Male' or 'Female', else None."""
    text = str(value or "").strip().lower()
    if text in ("m", "male"):
        return "Male"
    if text in ("f", "female"):
        return "Female"
    return None


def parse_patient_filename(filename):
    """
    Read patient details from a filename shaped PATIENTID_AGE_SEX.

        NS001_24_Male.png  ->  ("NS001", 24, "Male")
        NS003_31_f.jpg     ->  ("NS003", 31, "Female")

    Raises ValueError with a user-facing message when the name doesn't fit.
    """
    parts = Path(filename).stem.split("_")

    if len(parts) != 3:
        raise ValueError("Invalid filename format. Use: PATIENTID_AGE_SEX")

    patient_id, age_text, sex_text = (part.strip() for part in parts)

    if not patient_id:
        raise ValueError("Patient ID in filename is empty.")

    try:
        patient_age = int(age_text)
    except ValueError:
        raise ValueError("Age in filename must be a number.") from None

    if not 0 <= patient_age <= 120:
        raise ValueError("Age must be between 0 and 120.")

    patient_sex = normalize_sex(sex_text)
    if patient_sex is None:
        raise ValueError("Sex must be Male, Female, M or F.")

    return patient_id, patient_age, patient_sex


def natural_sort_key(filename):
    """Sort key that puts slice_2 before slice_10."""
    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", str(filename))
    ]


def find_duplicates(values):
    """Values that occur more than once, preserving first-seen order."""
    seen, dupes = set(), []
    for value in values:
        if value in seen and value not in dupes:
            dupes.append(value)
        seen.add(value)
    return dupes


def unique_name(base, used):
    """
    Return `base`, or `base_2`, `base_3`, ... if already in `used`.
    The returned name is added to `used`.
    """
    candidate, n = base, 1
    while candidate in used:
        n += 1
        candidate = f"{base}_{n}"
    used.add(candidate)
    return candidate


def safe_filename(text, fallback="patient"):
    """Strip characters that are unsafe in file names."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(text)).strip("-.")
    return cleaned or fallback


# CONFIDENCE ASSESSMENT

HIGH_CONFIDENCE = 0.85
LOW_CONFIDENCE = 0.60
MIN_MARGIN = 0.15

# Class pairs the classifier is known to confuse on the test set.
KNOWN_CONFUSIONS = {frozenset({"glioma", "meningioma"})}


def assess_confidence(probabilities, class_names):
    """
    Grade a prediction as high / moderate / low confidence.

    Low when the top probability is under LOW_CONFIDENCE or the runner-up
    is within MIN_MARGIN. Returns a dict with level, top/second class and
    probability, margin, needs_review, and a plain-language message.
    """
    probs = np.asarray(probabilities, dtype=np.float64).ravel()
    order = np.argsort(probs)[::-1]
    top, second = int(order[0]), int(order[1]) if len(order) > 1 else int(order[0])
    top_p, second_p = float(probs[top]), float(probs[second])
    margin = top_p - second_p

    if top_p < LOW_CONFIDENCE or margin < MIN_MARGIN:
        level = "low"
    elif top_p >= HIGH_CONFIDENCE:
        level = "high"
    else:
        level = "moderate"

    top_name, second_name = class_names[top], class_names[second]
    top_label, second_label = display_class(top_name), display_class(second_name)

    if level == "low":
        message = (
            f"The model is uncertain: {top_label} ({top_p:.0%}) vs "
            f"{second_label} ({second_p:.0%}). Treat this result as unconfirmed "
            "and have it reviewed by a radiologist."
        )
    elif level == "moderate":
        message = (
            f"Moderate confidence. {second_label} is the next most likely "
            f"class at {second_p:.0%}."
        )
    else:
        message = f"High confidence. Next most likely: {second_label} ({second_p:.0%})."

    pair = frozenset({str(top_name).lower(), str(second_name).lower()})
    if level != "high" and pair in KNOWN_CONFUSIONS:
        message += (
            " Glioma and meningioma are the pair this model confuses most "
            "often (43 of 300 test gliomas were labelled meningioma)."
        )

    return {
        "level": level,
        "needs_review": level == "low",
        "top_index": top,
        "top_name": top_name,
        "top_prob": top_p,
        "second_index": second,
        "second_name": second_name,
        "second_prob": second_p,
        "margin": margin,
        "message": message,
    }


CONFIDENCE_LABELS = {
    "high": "High confidence",
    "moderate": "Moderate confidence",
    "low": "Low confidence · review recommended",
}


# CLASSIFIER / SEGMENTATION AGREEMENT

# Segmented area (percent of slice) above which a "no tumor" result is flagged.
SEG_DISAGREE_PERCENT = 0.5


def check_agreement(prediction_name, tumor_pixels, tumor_percentage):
    """
    Return a warning string when the classifier and segmentation model
    disagree about whether a tumor is present, else None.
    """
    if not is_tumor_class(prediction_name) and tumor_percentage >= SEG_DISAGREE_PERCENT:
        return (
            "The classifier found no tumor, but the segmentation model marked "
            f"{tumor_percentage:.2f}% of the slice as tumor. Review the mask "
            "before drawing conclusions."
        )
    if is_tumor_class(prediction_name) and tumor_pixels == 0:
        return (
            f"The classifier predicts {display_class(prediction_name)}, but the "
            "segmentation model found no tumor region, so tumor size can't be "
            "measured on this slice."
        )
    return None


# MRI PLAUSIBILITY CHECK

def check_mri_like(image_rgb):
    """
    Cheap heuristics that catch obviously wrong uploads (photos, screenshots,
    documents) before they get a tumor diagnosis.

    Returns a list of human-readable reasons; empty means it looks like an
    axial brain MRI slice. It is a screen, not a classifier: brain MRIs are
    grayscale with a dark background around the head.
    """
    array = np.asarray(image_rgb)
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    array = array[..., :3].astype(np.float32)

    h, w = array.shape[:2]
    reasons = []

    if min(h, w) < 64:
        reasons.append(f"it is very small ({w}×{h} px)")

    aspect = w / max(h, 1)
    if not 0.5 <= aspect <= 2.0:
        reasons.append("its shape is unusually wide or tall for an MRI slice")

    chroma = float((array.max(axis=-1) - array.min(axis=-1)).mean())
    if chroma > 18:
        reasons.append("it contains strong colour, while MRI slices are grayscale")

    gray = array.mean(axis=-1)
    if float(gray.std()) < 8:
        reasons.append("it is almost blank")
    else:
        bh, bw = max(1, int(h * 0.06)), max(1, int(w * 0.06))
        border = np.concatenate([
            gray[:bh].ravel(), gray[-bh:].ravel(),
            gray[:, :bw].ravel(), gray[:, -bw:].ravel(),
        ])
        center = gray[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        if float(np.median(border)) > 60 and float(np.median(border)) >= 0.8 * float(center.mean()):
            reasons.append("there is no dark background around the head")

    return reasons


# SLICE AGGREGATION (3D and comparison modes)

def aggregate_slices(slice_results, class_names):
    """
    Combine per-slice predictions into one volume-level result.

    Probabilities and confidence are averaged over slices predicted as a
    tumor class. Returns best_class (None if no tumor slice), avg_confidence,
    avg_probabilities, pertinent_count, tumor_pixels, total_pixels, tumor_pct.
    """
    n_classes = len(class_names)
    sum_probs = np.zeros(n_classes)
    sum_conf = 0.0
    pertinent = 0
    tumor_px = 0
    total_px = 0

    for res in slice_results:
        if is_tumor_class(res["prediction_name"]):
            pertinent += 1
            sum_probs += np.asarray(res["probabilities"], dtype=np.float64)
            sum_conf += float(res["confidence"])
        tumor_px += int(res["tumor_pixels"])
        total_px += int(res["total_pixels"])

    if pertinent:
        avg_probs = sum_probs / pertinent
        best_class = class_names[int(np.argmax(avg_probs))]
        avg_conf = sum_conf / pertinent
    else:
        avg_probs, best_class, avg_conf = np.zeros(n_classes), None, None

    return {
        "best_class": best_class,
        "avg_confidence": avg_conf,
        "avg_probabilities": avg_probs,
        "pertinent_count": pertinent,
        "slice_count": len(slice_results),
        "tumor_pixels": tumor_px,
        "total_pixels": total_px,
        "tumor_pct": (tumor_px / total_px * 100) if total_px else 0.0,
    }


# LONGITUDINAL COMPARISON

STABLE_CHANGE_PCT = 10.0


def compare_measurements(baseline, followup, stable_pct=STABLE_CHANGE_PCT):
    """
    Compare two tumor burden measurements (area or volume, same units).

    Returns change (absolute), change_pct (None if baseline is 0) and a
    trend: 'new', 'resolved', 'absent', 'stable', 'grew' or 'shrank'.
    """
    baseline, followup = float(baseline), float(followup)
    change = followup - baseline

    if baseline <= 0 and followup <= 0:
        return {"change": 0.0, "change_pct": None, "trend": "absent"}
    if baseline <= 0:
        return {"change": change, "change_pct": None, "trend": "new"}
    if followup <= 0:
        return {"change": change, "change_pct": -100.0, "trend": "resolved"}

    pct = change / baseline * 100
    if abs(pct) < stable_pct:
        trend = "stable"
    else:
        trend = "grew" if pct > 0 else "shrank"
    return {"change": change, "change_pct": pct, "trend": trend}


TREND_LABELS = {
    "absent": "No tumor in either scan",
    "new": "New tumor region at follow-up",
    "resolved": "No tumor region at follow-up",
    "stable": "Stable",
    "grew": "Increased",
    "shrank": "Decreased",
}
