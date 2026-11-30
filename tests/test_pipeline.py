"""
End-to-end checks with the real models.

Skipped unless the weights are in saved_models/ or NEUROSCAN_MODEL_TESTS=1
is set (which allows downloading them from the Hugging Face Hub).
"""

import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
HAVE_WEIGHTS = all(
    (ROOT / "saved_models" / name).is_file()
    for name in ("efficientnet_brain_tumor_best.pth", "best_unet.pth")
)

pytestmark = pytest.mark.skipif(
    not (HAVE_WEIGHTS or os.environ.get("NEUROSCAN_MODEL_TESTS") == "1"),
    reason="model weights not available",
)


@pytest.fixture(scope="module")
def pipeline():
    pytest.importorskip("torch")
    import pipeline as module
    module.load_models()
    return module


def test_analyze(pipeline, phantom):
    result = pipeline.analyze(phantom, 0.5, "gradcam")
    probs = result["probabilities"]
    assert probs.shape == (4,) and probs.sum() == pytest.approx(1.0, abs=1e-4)
    assert result["prediction_name"] in pipeline.CLASS_NAMES
    assert result["predicted_mask"].shape == (224, 224)
    assert result["heatmap"].shape == (224, 224, 3)
    assert result["overlay"].shape == (224, 224, 3)
    assert 0 <= result["tumor_percentage"] <= 100


def test_gradcam_plus_plus_and_runner_up(pipeline, phantom):
    base = pipeline.analyze(phantom, 0.5, "gradcam++")
    other = (base["prediction_index"] + 1) % 4
    cam = pipeline.explain(phantom, other, 0.5, "gradcam++")
    assert cam.shape == (224, 224, 3)


def test_batch_matches_single(pipeline, phantom):
    from PIL import Image
    image = Image.fromarray(phantom)
    [batched] = pipeline.predict_slices_batch([image])
    single = pipeline.analyze(phantom, 0.5, "gradcam")
    assert batched["prediction_name"] == single["prediction_name"]
    assert np.allclose(batched["probabilities"], single["probabilities"], atol=1e-4)
    assert batched["tumor_pixels"] == single["tumor_pixels"]


def test_adjust_mask(pipeline):
    prob = np.zeros((224, 224), np.float32)
    prob[100:120, 100:120] = 0.7
    assert pipeline.mask_stats(pipeline.adjust_mask(prob, 0.5))[0] == 400
    assert pipeline.mask_stats(pipeline.adjust_mask(prob, 0.8))[0] == 0
    assert pipeline.mask_stats(pipeline.adjust_mask(prob, 0.5, grow=2))[0] > 400
    assert pipeline.mask_stats(pipeline.adjust_mask(prob, 0.5, grow=-2))[0] < 400
