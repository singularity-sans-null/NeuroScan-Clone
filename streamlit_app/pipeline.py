"""
pipeline.py
-----------
Model loading and inference for NeuroScan.

Everything stays in memory: no images are written to disk, so concurrent
users of a hosted app can never see each other's scans.

Results are cached by image content, so re-running the same scan (or
reopening it from history) skips the models.
"""

from pathlib import Path
import hashlib
import sys

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

import albumentations as A
from albumentations.pytorch import ToTensorV2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import classifier.config as cls_config
from classifier.dataset import get_transforms
from classifier.gradcam import GradCAMGenerator
from classifier.model import create_model
from classifier.utils import load_checkpoint

import segmentation.config as seg_config
from segmentation.model import create_model as create_unet
from segmentation.train import load_model as load_unet_model

from model_store import resolve_model_path


CLASS_NAMES = cls_config.CLASS_NAMES
SEG_THRESHOLD = 0.5

CAM_METHODS = {
    "Grad-CAM": "gradcam",
    "Grad-CAM++": "gradcam++",
}

DEVICE_LABEL = "GPU" if cls_config.DEVICE.type == "cuda" else "CPU"


def _short_hash(path, length=10):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:length]


@st.cache_resource(show_spinner=False)
def load_models():
    """
    Load both models once per process. Returns a dict with the classifier,
    the U-Net, the Grad-CAM generator, transforms and weight fingerprints.
    """
    cls_path = resolve_model_path(cls_config.MODEL_SAVE_DIR, cls_config.BEST_MODEL_NAME)
    seg_path = resolve_model_path(seg_config.MODEL_SAVE_DIR, seg_config.BEST_MODEL_NAME)

    classifier = load_checkpoint(create_model(), cls_path)
    classifier.eval()

    unet = load_unet_model(create_unet(), seg_path)
    unet.eval()

    # Grad-CAM needs gradients at the target layer.
    for parameter in classifier.features[-1].parameters():
        parameter.requires_grad = True

    return {
        "classifier": classifier,
        "unet": unet,
        "gradcam": GradCAMGenerator(classifier),
        "cls_transform": get_transforms(),
        "seg_transform": A.Compose([
            A.Resize(seg_config.IMAGE_SIZE, seg_config.IMAGE_SIZE),
            A.Normalize(mean=seg_config.MEAN, std=seg_config.STD),
            ToTensorV2(),
        ]),
        "info": {
            "classifier_weights": f"{Path(cls_path).name} · {_short_hash(cls_path)}",
            "segmentation_weights": f"{Path(seg_path).name} · {_short_hash(seg_path)}",
            "device": DEVICE_LABEL,
        },
    }


# IMAGE HELPERS

def to_rgb_image(image_array):
    return Image.fromarray(np.asarray(image_array, dtype=np.uint8)).convert("RGB")


def resized_float(image, size):
    """RGB float image in 0-1 at size x size."""
    return np.asarray(image.resize((size, size)), dtype=np.float32) / 255.0


def make_overlay(image, mask, alpha=0.5):
    """Blend a binary mask in red over the image (resized to the mask)."""
    mask = np.asarray(mask) > 0
    base = resized_float(image, mask.shape[0])
    overlay = base.copy()
    red = np.zeros_like(base)
    red[..., 0] = 1.0
    overlay[mask] = (1 - alpha) * base[mask] + alpha * red[mask]
    return np.clip(overlay, 0, 1)


def adjust_mask(tumor_prob, threshold=SEG_THRESHOLD, grow=0):
    """
    Re-threshold the U-Net probability map and optionally grow (+) or
    shrink (-) the mask by `grow` pixels. Returns uint8 0/255.
    """
    mask = (np.asarray(tumor_prob) > float(threshold)).astype(np.uint8)
    if grow:
        size = 2 * abs(int(grow)) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.dilate(mask, kernel) if grow > 0 else cv2.erode(mask, kernel)
    return mask * 255


def mask_stats(mask):
    mask = np.asarray(mask)
    pixels = int(np.count_nonzero(mask))
    total = int(mask.size)
    return pixels, total, (pixels / total * 100) if total else 0.0


# SINGLE-IMAGE ANALYSIS

def _classify(models, image):
    tensor = models["cls_transform"](image).unsqueeze(0).to(cls_config.DEVICE)
    with torch.no_grad():
        probabilities = torch.softmax(models["classifier"](tensor), dim=1)
    return tensor, probabilities.squeeze(0).cpu().numpy()


def _segment(models, image):
    tensor = (
        models["seg_transform"](image=np.array(image))["image"]
        .unsqueeze(0).to(seg_config.DEVICE)
    )
    with torch.no_grad():
        prob = torch.sigmoid(models["unet"](tensor))
    return prob.squeeze().float().cpu().numpy()


def _cam(models, image, tensor, target_class, method, alpha):
    return models["gradcam"].generate(
        input_tensor=tensor,
        original_image=resized_float(image, cls_config.IMAGE_SIZE),
        target_class=target_class,
        alpha=alpha,
        method=method,
    )


@st.cache_data(show_spinner=False, max_entries=48)
def analyze(image_array, alpha=0.5, cam_method="gradcam"):
    """
    Full single-slice analysis: classification, segmentation, Grad-CAM and
    overlay. `image_array` is an RGB uint8 array; results are cached on it.
    """
    models = load_models()
    image = to_rgb_image(image_array)

    tensor, probabilities = _classify(models, image)
    index = int(np.argmax(probabilities))

    tumor_prob = _segment(models, image)
    mask = adjust_mask(tumor_prob)
    tumor_pixels, total_pixels, tumor_pct = mask_stats(mask)

    return {
        "prediction_name": CLASS_NAMES[index],
        "prediction_index": index,
        "confidence": float(probabilities[index]),
        "probabilities": probabilities,
        "tumor_prob": tumor_prob,
        "predicted_mask": mask,
        "tumor_pixels": tumor_pixels,
        "total_pixels": total_pixels,
        "tumor_percentage": tumor_pct,
        "heatmap": _cam(models, image, tensor, index, cam_method, alpha),
        "overlay": make_overlay(image, mask, alpha),
        "cam_method": cam_method,
    }


@st.cache_data(show_spinner=False, max_entries=48)
def explain(image_array, target_class, alpha=0.5, cam_method="gradcam"):
    """Class-activation map for any class, e.g. the runner-up prediction."""
    models = load_models()
    image = to_rgb_image(image_array)
    tensor = models["cls_transform"](image).unsqueeze(0).to(cls_config.DEVICE)
    return _cam(models, image, tensor, int(target_class), cam_method, alpha)


# BATCHED INFERENCE (3D and comparison modes)

@torch.inference_mode()
def predict_slices_batch(images, batch_size=8):
    """
    Classification and segmentation for many slices at once. Skips
    Grad-CAM (which needs a backward pass), so it's much faster.

    Returns a list of dicts with prediction_name, prediction_index,
    confidence, probabilities, tumor_prob, tumor_pixels, total_pixels.
    """
    models = load_models()
    results = []

    for start in range(0, len(images), batch_size):
        chunk = images[start:start + batch_size]

        cls_batch = torch.stack(
            [models["cls_transform"](img) for img in chunk]
        ).to(cls_config.DEVICE)
        seg_batch = torch.stack(
            [models["seg_transform"](image=np.array(img))["image"] for img in chunk]
        ).to(seg_config.DEVICE)

        probabilities = torch.softmax(models["classifier"](cls_batch), dim=1).cpu().numpy()
        seg_probs = torch.sigmoid(models["unet"](seg_batch))[:, 0].float().cpu().numpy()

        for probs, tumor_prob in zip(probabilities, seg_probs):
            index = int(np.argmax(probs))
            results.append({
                "prediction_name": CLASS_NAMES[index],
                "prediction_index": index,
                "confidence": float(probs[index]),
                "probabilities": probs,
                "tumor_prob": tumor_prob,
                "tumor_pixels": int(np.count_nonzero(tumor_prob > SEG_THRESHOLD)),
                "total_pixels": int(tumor_prob.size),
            })

    return results


def default_batch_size():
    return 16 if seg_config.DEVICE.type == "cuda" else 8
