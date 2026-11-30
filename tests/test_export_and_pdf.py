import gzip
import struct
from datetime import date

import numpy as np
import pytest

import core
import export3d
import volume3d
from pdf_report import create_pdf_report, new_report_ref


def sphere_stacks(n=12, radius=4):
    zz, yy, xx = np.mgrid[:n, :224, :224]
    brain = ((xx - 112) / 90) ** 2 + ((yy - 112) / 100) ** 2 + ((zz - n / 2) / (n / 2)) ** 2 <= 1
    tumor = (xx - 130) ** 2 + (yy - 100) ** 2 + ((zz - n / 2) * 6) ** 2 <= (radius * 6) ** 2
    return brain, tumor & brain


@pytest.fixture(scope="module")
def recon():
    brain, tumor = sphere_stacks()
    return volume3d.reconstruct(brain, tumor, slice_spacing=3.0, quality="Fast", smoothness=4)


def test_stl(recon):
    mesh = recon["tumor"]
    data = export3d.mesh_to_stl(mesh, (2.0, 2.0, 2.0), "Tumor")
    count = struct.unpack("<I", data[80:84])[0]
    assert count == mesh.n_faces
    assert len(data) == 84 + 50 * count
    first_vertex = np.frombuffer(data[96:108], "<f4")
    assert np.allclose(first_vertex, mesh.verts[mesh.faces[0, 0]] * 2.0, atol=1e-3)


def test_obj(recon):
    text = export3d.mesh_to_obj(recon["brain"]).decode()
    assert text.count("\nv ") == len(recon["brain"].verts)
    assert text.count("\nf ") == recon["brain"].n_faces


def test_nifti_roundtrip():
    nib = pytest.importorskip("nibabel")
    _, tumor = sphere_stacks()
    raw = gzip.decompress(export3d.stack_to_nifti(tumor, (3.0, 0.5, 0.6)))
    image = nib.Nifti1Image.from_bytes(raw)
    assert image.shape == (224, 224, tumor.shape[0])
    assert np.allclose(image.header.get_zooms(), (0.6, 0.5, 3.0))
    assert image.get_fdata().sum() == tumor.sum()


def _pdf_args(**overrides):
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
    args = dict(
        patient_id="NS<001>", patient_age=40, patient_sex="Female",
        report_date=date(2026, 11, 27), prediction_name="glioma",
        confidence=0.58, tumor_percentage=2.5, tumor_pixels=1254, total_pixels=50176,
        original_image=image, gradcam_image=image,
        mask_image=(image[..., 0] > 128), overlay_image=image.astype(np.float32) / 255,
        logo_path="missing-logo.png",
    )
    args.update(overrides)
    return args


def test_pdf_basic():
    pdf = create_pdf_report(**_pdf_args()).getvalue()
    assert pdf.startswith(b"%PDF") and len(pdf) > 10_000


def test_pdf_full(tmp_path):
    assessment = core.assess_confidence([0.58, 0.40, 0.01, 0.01],
                                        ["glioma", "meningioma", "notumor", "pituitary"])
    review = {
        "final_finding": "Meningioma", "agrees": False, "reviewer": "Dr. Test",
        "reviewed_at": "27 Nov 2026, 10:00", "mask_adjusted": True,
        "tumor_percentage": 3.1, "notes": "Dural tail visible.\nRecommend contrast MRI.",
    }
    pdf = create_pdf_report(**_pdf_args(
        probabilities=[("Glioma", 0.58), ("Meningioma", 0.40), ("No Tumor", 0.01), ("Pituitary", 0.01)],
        assessment=assessment,
        agreement_note="Models disagree <b>here</b>",
        model_info={"Classifier": "EfficientNet-B0 (abc123)"},
        review=review,
        app_version=core.APP_VERSION,
        report_ref="NS-TEST-0001",
    )).getvalue()
    assert pdf.startswith(b"%PDF")

    pypdf = pytest.importorskip("pypdf")
    from io import BytesIO
    reader = pypdf.PdfReader(BytesIO(pdf))
    text = "\n".join(page.extract_text() for page in reader.pages)
    total = len(reader.pages)
    assert f"Page {total} of {total}" in text
    assert "NS-TEST-0001" in text
    assert "Overrides AI result" in text
    assert "Dr. Test" in text


def test_report_refs_unique():
    assert len({new_report_ref() for _ in range(50)}) == 50
