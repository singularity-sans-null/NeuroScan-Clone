"""
dicom_io.py
-----------
Read DICOM MRI files into display-ready images plus the metadata NeuroScan
uses: patient details, slice order and physical spacing.

Pixel data is rescaled (RescaleSlope/Intercept), windowed (the file's
WindowCenter/Width when present, else robust percentiles), and converted
to 8-bit RGB so it goes through the same pipeline as PNG/JPG uploads.
"""

from dataclasses import dataclass, field
from datetime import date, datetime
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


DICOM_SUFFIXES = (".dcm", ".dicom")


@dataclass
class DicomSlice:
    image: Image.Image
    patient_id: str = None
    patient_age: int = None
    patient_sex: str = None
    study_date: date = None
    instance: int = None
    position: tuple = None           # ImagePositionPatient (x, y, z) in mm
    orientation: tuple = None        # ImageOrientationPatient (6 floats)
    pixel_spacing: tuple = None      # (row mm, column mm)
    slice_thickness: float = None
    spacing_between: float = None
    frame: int = 0
    extra: dict = field(default_factory=dict)


def is_dicom_name(name):
    return Path(str(name)).suffix.lower() in DICOM_SUFFIXES


def looks_like_dicom(data):
    """DICOM Part 10 files carry 'DICM' after a 128-byte preamble."""
    return len(data) > 132 and data[128:132] == b"DICM"


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first(value):
    """WindowCenter/Width may be multi-valued."""
    if value is None:
        return None
    try:
        return _float(value[0])
    except (TypeError, IndexError, KeyError):
        return _float(value)


def parse_age(value):
    """DICOM age strings look like '045Y', '006M', '012W', '003D'."""
    text = str(value or "").strip().upper()
    if not text:
        return None
    unit = text[-1] if text[-1] in "YMWD" else "Y"
    digits = text[:-1] if text[-1] in "YMWD" else text
    try:
        number = int(digits)
    except ValueError:
        return None
    years = {"Y": number, "M": number // 12, "W": number // 52, "D": number // 365}[unit]
    return years if 0 <= years <= 120 else None


def parse_sex(value):
    return {"M": "Male", "F": "Female"}.get(str(value or "").strip().upper()[:1])


def parse_date(value):
    try:
        return datetime.strptime(str(value).strip()[:8], "%Y%m%d").date()
    except (TypeError, ValueError):
        return None


def to_uint8(pixels, center=None, width=None, invert=False):
    """Window a 2D array to 0-255."""
    pixels = pixels.astype(np.float32)
    if center is not None and width is not None and width > 1:
        low, high = center - width / 2.0, center + width / 2.0
    else:
        low, high = np.percentile(pixels, [0.5, 99.5])
    if high <= low:
        high = low + 1.0
    scaled = np.clip((pixels - low) / (high - low), 0.0, 1.0) * 255.0
    if invert:
        scaled = 255.0 - scaled
    return scaled.astype(np.uint8)


def read_dicom(data):
    """
    Parse DICOM bytes. Returns a list of DicomSlice, one per frame
    (single-frame files give a one-item list).

    Raises ValueError with a user-facing message on unreadable files.
    """
    import pydicom

    try:
        ds = pydicom.dcmread(BytesIO(data), force=True)
        pixels = ds.pixel_array
    except Exception as error:
        message = str(error)
        if "handler" in message.lower() or "decompress" in message.lower():
            raise ValueError(
                "This DICOM uses a compressed format NeuroScan can't decode. "
                "Export it uncompressed (Explicit VR Little Endian) and retry."
            ) from None
        raise ValueError(f"Could not read DICOM file: {message}") from None

    slope = _float(getattr(ds, "RescaleSlope", None)) or 1.0
    intercept = _float(getattr(ds, "RescaleIntercept", None)) or 0.0
    center = _first(getattr(ds, "WindowCenter", None))
    width = _first(getattr(ds, "WindowWidth", None))
    invert = str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1"

    if pixels.ndim == 2:
        frames = [pixels]
    elif pixels.ndim == 3 and pixels.shape[-1] in (3, 4) and getattr(ds, "SamplesPerPixel", 1) > 1:
        frames = [pixels[..., :3].mean(axis=-1)]
    else:
        frames = list(pixels)

    spacing = getattr(ds, "PixelSpacing", None)
    position = getattr(ds, "ImagePositionPatient", None)
    orientation = getattr(ds, "ImageOrientationPatient", None)

    common = dict(
        patient_id=str(getattr(ds, "PatientID", "") or "").strip() or None,
        patient_age=parse_age(getattr(ds, "PatientAge", None)),
        patient_sex=parse_sex(getattr(ds, "PatientSex", None)),
        study_date=parse_date(getattr(ds, "StudyDate", None) or getattr(ds, "SeriesDate", None)),
        orientation=tuple(float(v) for v in orientation) if orientation is not None else None,
        pixel_spacing=tuple(float(v) for v in spacing) if spacing is not None else None,
        slice_thickness=_float(getattr(ds, "SliceThickness", None)),
        spacing_between=_float(getattr(ds, "SpacingBetweenSlices", None)),
        extra={
            "modality": str(getattr(ds, "Modality", "") or ""),
            "series": str(getattr(ds, "SeriesDescription", "") or ""),
        },
    )
    instance = getattr(ds, "InstanceNumber", None)
    base_position = tuple(float(v) for v in position) if position is not None else None

    slices = []
    for index, frame in enumerate(frames):
        gray = to_uint8(frame * slope + intercept, center, width, invert)
        pos = base_position
        if pos is not None and len(frames) > 1:
            # Multi-frame without per-frame positions: step along the normal.
            step = common["spacing_between"] or common["slice_thickness"] or 1.0
            normal = _normal(common["orientation"])
            pos = tuple(np.asarray(base_position) + normal * step * index)
        slices.append(DicomSlice(
            image=Image.fromarray(gray).convert("RGB"),
            instance=(int(instance) if instance is not None else 0) + index,
            position=pos,
            frame=index,
            **common,
        ))
    return slices


def middle_frame(slices):
    """The representative frame of a (possibly multi-frame) file."""
    return slices[len(slices) // 2]


def _normal(orientation):
    if orientation and len(orientation) == 6:
        row, col = np.asarray(orientation[:3]), np.asarray(orientation[3:])
        normal = np.cross(row, col)
        norm = np.linalg.norm(normal)
        if norm > 0:
            return normal / norm
    return np.array([0.0, 0.0, 1.0])


def slice_location(item):
    """Position of a slice along the stack normal, or None."""
    if item.position is None:
        return None
    return float(np.dot(np.asarray(item.position), _normal(item.orientation)))


def sort_slices(slices):
    """Order slices by position along the normal, else by instance number."""
    if slices and all(slice_location(s) is not None for s in slices):
        return sorted(slices, key=slice_location)
    return sorted(slices, key=lambda s: (s.instance is None, s.instance or 0))


def series_spacing_mm(slices):
    """
    Distance between consecutive slices in mm: the median gap between
    positions, else SpacingBetweenSlices, else SliceThickness. None if unknown.
    """
    locations = [slice_location(s) for s in slices]
    if len(slices) > 1 and all(loc is not None for loc in locations):
        gaps = np.abs(np.diff(sorted(locations)))
        gaps = gaps[gaps > 1e-3]
        if len(gaps):
            return float(np.median(gaps))
    first = slices[0] if slices else None
    if first is not None:
        return first.spacing_between or first.slice_thickness
    return None


def grid_pixel_mm(item, grid=224):
    """
    Physical size (row mm, column mm) of one pixel after resizing the slice
    to grid x grid, or None when PixelSpacing is missing.
    """
    if not item.pixel_spacing:
        return None
    width, height = item.image.size
    row_mm, col_mm = item.pixel_spacing
    return row_mm * height / grid, col_mm * width / grid
