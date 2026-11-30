"""
NeuroScan
AI-powered brain tumor classification, segmentation and explainability.

Modes
- Single patient: classification, segmentation, Grad-CAM / Grad-CAM++,
  confidence assessment, clinician review and a PDF report.
- Batch: many patients at once, one PDF each, bundled into a ZIP.
- 3D volumetric: reconstructs the tumor inside the brain from a slice
  series (images or DICOM), with STL/OBJ/NIfTI export.
- Compare scans: baseline vs follow-up tumor burden.

This file holds the workflow and layout. The logic lives in:
core.py (pure logic), pipeline.py (models and inference), dicom_io.py,
export3d.py, volume3d.py, pdf_report.py and ui.py (design system).
"""

from pathlib import Path
import base64
import csv
import html
import io
import json
import sys
import uuid
import zipfile

from datetime import date, datetime

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for path in (str(APP_DIR), str(PROJECT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

import core
import dicom_io
import export3d
import pipeline
import ui
import volume3d
from core import class_note, display_class, is_tumor_class
from pdf_report import create_pdf_report, new_report_ref


LOGO_PATH = str(PROJECT_ROOT / "assets" / "logo.png")

st.set_page_config(
    page_title="NeuroScan",
    page_icon=LOGO_PATH,
    layout="wide",
    initial_sidebar_state="expanded",
)

ui.inject_css()


# MODELS

if not st.session_state.get("models_ready"):
    with st.spinner(
        "Loading the AI models. The first start downloads about 390 MB of "
        "weights, so it can take a minute..."
    ):
        MODELS = pipeline.load_models()
    st.session_state["models_ready"] = True
else:
    MODELS = pipeline.load_models()

CLASS_NAMES = pipeline.CLASS_NAMES
CLASS_LABELS = [display_class(name) for name in CLASS_NAMES]
UPLOAD_TYPES = ["jpg", "jpeg", "png", "dcm", "dicom"]


def get_base64(image_path):
    with open(image_path, "rb") as file:
        return base64.b64encode(file.read()).decode()


logo = get_base64(LOGO_PATH)


# UPLOAD HELPERS

@st.cache_data(show_spinner=False, max_entries=512)
def decode_upload(name, data):
    """
    Decode an uploaded file. Returns (frames, dicom_slices) where frames is
    a list of RGB PIL images and dicom_slices is None for PNG/JPG.
    Raises ValueError with a user-facing message.
    """
    if dicom_io.is_dicom_name(name) or dicom_io.looks_like_dicom(data):
        slices = dicom_io.read_dicom(data)
        return [s.image for s in slices], slices
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception:
        raise ValueError("This file could not be opened as an image.") from None
    return [image.convert("RGB")], None


def representative(frames, dicom_slices):
    """The frame used for single-slice analysis (middle frame if multi-frame)."""
    index = len(frames) // 2
    return frames[index], (dicom_slices[index] if dicom_slices else None)


def details_from_file(name, dicom_slice=None):
    """
    Patient details from the DICOM header, falling back to the
    PATIENTID_AGE_SEX filename. Returns (id, age, sex, scan_date, source).
    """
    if dicom_slice is not None:
        d = dicom_slice
        if d.patient_id and d.patient_age is not None and d.patient_sex:
            return d.patient_id, d.patient_age, d.patient_sex, d.study_date, "DICOM header"
        try:
            pid, age, sex = core.parse_patient_filename(name)
        except ValueError:
            missing = [
                label for label, value in (
                    ("Patient ID", d.patient_id),
                    ("Age", d.patient_age),
                    ("Sex", d.patient_sex),
                ) if value in (None, "")
            ]
            raise ValueError(
                f"The DICOM header has no {', '.join(missing)}, and the filename "
                "isn't in PATIENTID_AGE_SEX format."
            ) from None
        return (
            d.patient_id or pid,
            d.patient_age if d.patient_age is not None else age,
            d.patient_sex or sex,
            d.study_date,
            "DICOM header + filename",
        )
    pid, age, sex = core.parse_patient_filename(name)
    return pid, age, sex, None, "filename"


def mri_reasons_text(reasons):
    return "; ".join(reasons) + "."


# REPORTS

def model_info(cam_method):
    info = MODELS["info"]
    cam_label = next(k for k, v in pipeline.CAM_METHODS.items() if v == cam_method)
    return {
        "Classifier": f"EfficientNet-B0 ({info['classifier_weights']})",
        "Segmentation": f"U-Net ({info['segmentation_weights']})",
        "Explainability": cam_label,
        "Inference device": info["device"],
    }


def cam_label(cam_method):
    return next(k for k, v in pipeline.CAM_METHODS.items() if v == cam_method)


def build_pdf(data):
    """Render (or re-render) the PDF for a single-patient report dict."""
    results = data["results"]
    patient = data["patient"]
    review = data.get("review")

    mask = data.get("review_mask") if review else None
    overlay = data.get("review_overlay") if review else None

    return create_pdf_report(
        patient_id=patient["id"],
        patient_age=patient["age"],
        patient_sex=patient["sex"],
        report_date=patient["date"],
        prediction_name=results["prediction_name"],
        confidence=results["confidence"],
        tumor_percentage=results["tumor_percentage"],
        tumor_pixels=results["tumor_pixels"],
        total_pixels=results["total_pixels"],
        original_image=data["image"],
        gradcam_image=results["heatmap"],
        mask_image=mask if mask is not None else results["predicted_mask"],
        overlay_image=overlay if overlay is not None else results["overlay"],
        logo_path=LOGO_PATH,
        probabilities=list(zip(CLASS_LABELS, results["probabilities"])),
        assessment=data["assessment"],
        agreement_note=data["agreement"],
        model_info=model_info(data["cam_method"]),
        review=review,
        app_version=core.APP_VERSION,
        cam_label=cam_label(data["cam_method"]),
        report_ref=data["report_id"],
    ).getvalue()


def run_single(image, patient, alpha, cam_method):
    """Analyze one image and return a report dict (without the PDF)."""
    results = pipeline.analyze(np.asarray(image), alpha, cam_method)
    return {
        "report_id": new_report_ref(),
        "results": results,
        "assessment": core.assess_confidence(results["probabilities"], CLASS_NAMES),
        "agreement": core.check_agreement(
            results["prediction_name"],
            results["tumor_pixels"],
            results["tumor_percentage"],
        ),
        "image": image,
        "patient": patient,
        "alpha": alpha,
        "cam_method": cam_method,
        "review": None,
    }


def review_flags(data):
    flags = []
    if data["assessment"]["needs_review"]:
        flags.append("Low confidence")
    if data["agreement"]:
        flags.append("Models disagree")
    return ", ".join(flags)


# SESSION STATE: RESET & HISTORY

MODE_SINGLE = "Single Patient"
MODE_BATCH = "Batch Processing"
MODE_VOLUME = "3D Volumetric"
MODE_COMPARE = "Compare Scans"

MODE_ICONS = {
    MODE_SINGLE: ":material/person:",
    MODE_BATCH: ":material/stacks:",
    MODE_VOLUME: ":material/view_in_ar:",
    MODE_COMPARE: ":material/compare:",
}

# kind -> (mode, session-state key holding the result)
HISTORY_KINDS = {
    "single": (MODE_SINGLE, "single_report"),
    "batch": (MODE_BATCH, "batch_report"),
    "volume": (MODE_VOLUME, "volume_report"),
    "compare": (MODE_COMPARE, "compare_report"),
}
HISTORY_LIMIT = 12
HEAVY_HISTORY_LIMIT = 3     # volumes / comparisons hold whole slice stacks


def reset_scan_state(result_keys, version_key):
    """
    Drop stored results and bump the form version. Widgets keyed with the
    version (uploaders, patient fields) remount empty on the next run,
    since Streamlit can't clear a file_uploader directly.
    """
    for key in result_keys:
        st.session_state.pop(key, None)
    st.session_state[version_key] = st.session_state.get(version_key, 0) + 1


def new_scan_button(label, result_keys, version_key, key):
    st.write("")
    st.button(
        label,
        icon=":material/restart_alt:",
        on_click=reset_scan_state,
        args=(result_keys, version_key),
        key=key,
        width="stretch",
    )


def add_history(kind, title, subtitle, payload):
    history = st.session_state.setdefault("history", [])
    history.insert(0, {
        "id": uuid.uuid4().hex[:8],
        "kind": kind,
        "title": title,
        "subtitle": subtitle,
        "time": datetime.now().strftime("%H:%M"),
        "payload": payload,
    })
    heavy = 0
    kept = []
    for entry in history:
        if entry["kind"] in ("volume", "compare"):
            heavy += 1
            if heavy > HEAVY_HISTORY_LIMIT:
                continue
        kept.append(entry)
    st.session_state["history"] = kept[:HISTORY_LIMIT]


def open_history(entry_id):
    for entry in st.session_state.get("history", []):
        if entry["id"] == entry_id:
            mode, key = HISTORY_KINDS[entry["kind"]]
            st.session_state[key] = entry["payload"]
            st.session_state["processing_mode"] = mode
            return


def clear_history():
    st.session_state["history"] = []


# SIDEBAR

with st.sidebar:

    ui.sidebar_brand(logo)

    ui.sidebar_label("Analysis settings")

    alpha = st.slider(
        "Heatmap intensity",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help="Opacity of the attention heatmap and tumor overlay blended over the MRI.",
    )

    cam_choice = st.selectbox(
        "Explanation method",
        options=list(pipeline.CAM_METHODS),
        help="Grad-CAM++ weights pixel gradients more finely and often gives "
             "tighter maps when a tumor is small or there are several regions.",
    )
    cam_method = pipeline.CAM_METHODS[cam_choice]

    ui.sidebar_label("Session history")

    # Filled at the end of the run, so analyses from this run appear at once.
    history_slot = st.container()

    ui.sidebar_label("Model stack")

    ui.badges([
        ("EfficientNet-B0", "classifier"),
        ("U-Net", "segmentation"),
        (cam_choice, "explainability"),
        ("PyTorch", ""),
    ])

    ui.sidebar_label("Detectable classes")

    ui.badges([(label, "") for label in CLASS_LABELS])

    ui.sidebar_label("Team")

    ui.sidebar_team(
        ["Adetunji Victor", "Ayoola Marvelous"],
        "NACOS UI/DATICAN Competition 2026",
    )

    ui.sidebar_label("Appearance")

    ui.sidebar_theme_hint()

    ui.sidebar_disclaimer()


# PAGE HEADER

ui.top_bar(logo, pipeline.DEVICE_LABEL, core.APP_VERSION)

ui.hero(
    "",
    "Brain MRI Analysis",
    "Tumor classification, segmentation and explainability for single scans, "
    "batches, 3D volumes and follow-up comparisons. Accepts PNG, JPG and DICOM.",
)

st.session_state.setdefault("processing_mode", MODE_SINGLE)

processing_mode = st.segmented_control(
    "Processing mode",
    options=[MODE_SINGLE, MODE_BATCH, MODE_VOLUME, MODE_COMPARE],
    required=True,
    format_func=lambda mode: f"{MODE_ICONS[mode]} {mode}",
    label_visibility="collapsed",
    key="processing_mode",
    width="stretch",
)


# SHARED RESULT WIDGETS

def result_banner(title, kicker, note, confidence, tumor, assessment=None):
    kind = "danger" if tumor else "success"
    if assessment is not None:
        kicker = f"{kicker} · {core.CONFIDENCE_LABELS[assessment['level']]}"
        if assessment["level"] == "low":
            kind = "warning"
            note = assessment["message"]
    ui.diagnosis_banner(title=title, kicker=kicker, note=note,
                        confidence=confidence, kind=kind)


def mri_warning(reasons, override_key):
    """Warn about a non-MRI-looking image. Returns True if analysis may run."""
    ui.callout(
        "This doesn't look like a brain MRI slice",
        "NeuroScan flagged it because " + html.escape(mri_reasons_text(reasons))
        + " The models were trained only on axial brain MRI, so results on "
        "other images are meaningless.",
        kind="warning",
        icon="!",
    )
    return st.checkbox("It is a brain MRI slice. Analyze anyway.", key=override_key)


# SINGLE PATIENT MODE

def render_single_report(data):
    results = data["results"]
    patient = data["patient"]
    assessment = data["assessment"]
    prediction = results["prediction_name"]
    tumor = is_tumor_class(prediction)
    rid = data["report_id"]
    review = data.get("review")

    ui.section_header(
        "02",
        "Analysis report",
        f"Patient {patient['id']} · {patient['age']} y · {patient['sex']} · "
        f"Scan date {patient['date']:%d %b %Y} · Report {rid}",
    )

    result_banner(
        title=display_class(prediction) if tumor else "No tumor detected",
        kicker="Classification result",
        note=class_note(prediction) if tumor
        else "The classifier found no tumor pattern in this MRI slice.",
        confidence=results["confidence"],
        tumor=tumor,
        assessment=assessment,
    )

    if assessment["level"] == "moderate":
        ui.callout("Moderate confidence", html.escape(assessment["message"]), kind="info")

    if data["agreement"]:
        ui.callout(
            "Classifier and segmentation disagree",
            html.escape(data["agreement"]),
            kind="warning",
            icon="!",
        )

    if review:
        ui.callout(
            "Clinician reviewed",
            f"Final finding <b>{html.escape(review['final_finding'])}</b> "
            f"({'agrees with' if review['agrees'] else 'overrides'} the AI result), "
            f"signed off by {html.escape(review['reviewer'])} at "
            f"{html.escape(review['reviewed_at'])}.",
            kind="success",
        )

    mask_shape = results["predicted_mask"].shape

    ui.stat_cards([
        {
            "label": "Confidence",
            "value": f"{results['confidence'] * 100:.2f}%",
            "sub": core.CONFIDENCE_LABELS[assessment["level"]].split(" · ")[0],
        },
        {
            "label": "Runner-up",
            "value": display_class(assessment["second_name"]),
            "sub": f"{assessment['second_prob'] * 100:.1f}% probability",
        },
        {
            "label": "Tumor area",
            "value": f"{results['tumor_percentage']:.2f}%",
            "sub": f"{results['tumor_pixels']:,} of {results['total_pixels']:,} px",
        },
        {
            "label": "Mask resolution",
            "value": f"{mask_shape[0]}×{mask_shape[1]}",
            "sub": "U-Net output",
        },
    ])

    method = cam_label(data["cam_method"])

    ui.section_header(
        "03",
        "Imaging",
        "Source scan, model attention, predicted tumor region and overlay.",
    )

    ui.image_grid([
        (data["image"], "Input", "Original MRI", "Uploaded scan"),
        (results["heatmap"], method, "Model attention", f"{method} for {display_class(prediction)}"),
        (results["predicted_mask"], "U-Net", "Segmentation mask", "Predicted tumor region"),
        (results["overlay"], "Overlay", "Tumor overlay", "Predicted region over the MRI"),
    ])

    second = assessment["second_name"]
    if st.toggle(
        f"Compare with the explanation for {display_class(second)}, the runner-up class",
        key=f"runner_up_{rid}",
        help="Shows where the model would look if it were deciding for the "
             "second most likely class. Very similar maps mean the evidence "
             "doesn't separate the two classes well.",
    ):
        with st.spinner("Computing explanation..."):
            runner_cam = pipeline.explain(
                np.asarray(data["image"]), assessment["second_index"],
                data["alpha"], data["cam_method"],
            )
        ui.image_grid([
            (results["heatmap"], method, f"Evidence for {display_class(prediction)}",
             f"{assessment['top_prob'] * 100:.1f}% probability"),
            (runner_cam, method, f"Evidence for {display_class(second)}",
             f"{assessment['second_prob'] * 100:.1f}% probability"),
        ], columns=2)

    ui.section_header("04", "Classification detail & report")

    prob_col, report_col = st.columns([1.5, 1], gap="large")

    with prob_col:
        with st.container(border=True):
            ui.card_title("Class probability distribution", "Softmax")
            ui.probability_bars(CLASS_LABELS, results["probabilities"])

    with report_col:
        with st.container(border=True):
            ui.card_title("Clinical report", "PDF")
            st.markdown(
                "Patient details, AI findings with a confidence assessment, all "
                "four images and a clinician sign-off block."
                if not review else
                "Includes the clinician's sign-off and any mask corrections."
            )
            st.download_button(
                label="Download reviewed report" if review else "Download NeuroScan report",
                icon=":material/download:",
                data=data["pdf"],
                file_name=f"NeuroScan_Report_{core.safe_filename(patient['id'])}.pdf",
                mime="application/pdf",
                type="primary",
                on_click="ignore",
                width="stretch",
                key=f"pdf_{rid}",
            )

    render_review(data)


def load_mask_upload(uploaded, size):
    mask = Image.open(io.BytesIO(uploaded.getvalue())).convert("L")
    mask = mask.resize((size, size), Image.NEAREST)
    return (np.asarray(mask) > 127).astype(np.uint8) * 255


def feedback_package(data):
    """ZIP with the scan, AI mask, corrected mask and review metadata."""
    results = data["results"]
    review = data["review"]
    buffer = io.BytesIO()

    def png(array):
        out = io.BytesIO()
        Image.fromarray(np.asarray(array, dtype=np.uint8)).save(out, format="PNG")
        return out.getvalue()

    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        image_png = io.BytesIO()
        data["image"].save(image_png, format="PNG")
        archive.writestr("image.png", image_png.getvalue())
        archive.writestr("mask_ai.png", png(results["predicted_mask"]))
        archive.writestr("mask_reviewed.png", png(data["review_mask"]))
        archive.writestr("review.json", json.dumps({
            "report_id": data["report_id"],
            "patient_id": data["patient"]["id"],
            "scan_date": data["patient"]["date"].isoformat(),
            "ai_prediction": results["prediction_name"],
            "ai_confidence": round(float(results["confidence"]), 6),
            "ai_probabilities": {
                name: round(float(p), 6) for name, p in zip(CLASS_NAMES, results["probabilities"])
            },
            "final_finding": review["final_finding"],
            "final_class": review["final_class"],
            "agrees_with_ai": review["agrees"],
            "mask_adjusted": review["mask_adjusted"],
            "mask_adjustment": review["mask_adjustment"],
            "ai_tumor_percentage": round(float(results["tumor_percentage"]), 4),
            "reviewed_tumor_percentage": round(float(review["tumor_percentage"]), 4),
            "reviewer": review["reviewer"],
            "notes": review["notes"],
            "reviewed_at": review["reviewed_at"],
            "neuroscan_version": core.APP_VERSION,
            "models": model_info(data["cam_method"]),
        }, indent=2))
    return buffer.getvalue()


def render_review(data):
    results = data["results"]
    rid = data["report_id"]
    review = data.get("review")
    size = results["predicted_mask"].shape[0]

    ui.section_header(
        "05",
        "Clinician review",
        "Confirm or correct the AI result. Signing off regenerates the PDF with "
        "your finding, and the corrections can be exported for retraining.",
    )

    with st.container(border=True):
        form_col, preview_col = st.columns([1, 1.1], gap="large")

        with form_col:
            ai_label = display_class(results["prediction_name"])
            final = st.selectbox(
                "Final finding",
                CLASS_LABELS,
                index=CLASS_LABELS.index(ai_label),
                key=f"rv_final_{rid}",
            )
            reviewer = st.text_input(
                "Reviewer", key=f"rv_name_{rid}", placeholder="e.g. Dr. A. Bello",
            )
            notes = st.text_area("Notes", key=f"rv_notes_{rid}", height=100)

            ui.card_title("Tumor mask", "Adjust")
            threshold = st.slider(
                "Mask threshold", 0.05, 0.95, pipeline.SEG_THRESHOLD, 0.05,
                key=f"rv_thr_{rid}",
                help="Lower includes more uncertain pixels, higher keeps only "
                     "the most confident tumor region.",
            )
            grow = st.slider(
                "Grow or shrink (px)", -6, 6, 0, key=f"rv_grow_{rid}",
            )
            clear_mask = st.checkbox("No tumor region (clear the mask)", key=f"rv_clear_{rid}")
            mask_file = st.file_uploader(
                "Or upload a corrected mask (PNG, white = tumor)",
                type=["png"], key=f"rv_mask_{rid}",
            )

        mask_error = None
        if clear_mask:
            mask, adjustment = np.zeros((size, size), np.uint8), {"type": "cleared"}
        elif mask_file is not None:
            try:
                mask = load_mask_upload(mask_file, size)
                adjustment = {"type": "uploaded", "file": mask_file.name}
            except Exception:
                mask_error = "The uploaded mask couldn't be read as a PNG image."
                mask = results["predicted_mask"]
                adjustment = {"type": "none"}
        else:
            mask = pipeline.adjust_mask(results["tumor_prob"], threshold, grow)
            adjustment = {"type": "threshold", "threshold": threshold, "grow_px": grow}

        adjusted = adjustment["type"] in ("cleared", "uploaded") or (
            adjustment["type"] == "threshold"
            and (abs(threshold - pipeline.SEG_THRESHOLD) > 1e-9 or grow != 0)
        )
        pixels, total, pct = pipeline.mask_stats(mask)
        overlay = pipeline.make_overlay(data["image"], mask, data["alpha"])

        with preview_col:
            if mask_error:
                ui.callout("Mask not used", mask_error, kind="danger")
            ui.image_grid([
                (mask, "Mask", "Reviewed mask",
                 f"{pct:.2f}% of slice" + (" · adjusted" if adjusted else " · as predicted")),
                (overlay, "Overlay", "Reviewed overlay", f"{pixels:,} tumor px"),
            ], columns=2)

            if st.button(
                "Sign off review",
                icon=":material/verified:",
                type="primary",
                width="stretch",
                disabled=not reviewer.strip(),
                help=None if reviewer.strip() else "Enter the reviewer's name first.",
                key=f"rv_sign_{rid}",
            ):
                final_class = CLASS_NAMES[CLASS_LABELS.index(final)]
                data["review"] = {
                    "final_finding": final,
                    "final_class": final_class,
                    "agrees": final_class == results["prediction_name"],
                    "reviewer": reviewer.strip(),
                    "notes": notes.strip(),
                    "reviewed_at": datetime.now().strftime("%d %b %Y, %H:%M"),
                    "mask_adjusted": adjusted,
                    "mask_adjustment": adjustment,
                    "tumor_percentage": pct,
                }
                data["review_mask"] = mask
                data["review_overlay"] = overlay
                with st.spinner("Regenerating the report..."):
                    data["pdf"] = build_pdf(data)
                st.rerun()

            if review:
                st.download_button(
                    "Download feedback package (ZIP)",
                    icon=":material/model_training:",
                    data=feedback_package(data),
                    file_name=f"NeuroScan_Feedback_{core.safe_filename(data['patient']['id'])}.zip",
                    mime="application/zip",
                    on_click="ignore",
                    width="stretch",
                    key=f"rv_pkg_{rid}",
                    help="Scan, AI mask, corrected mask and review.json, ready "
                         "to add to a retraining dataset.",
                )
                st.caption(
                    "Signed off. Change anything above and sign off again to "
                    "update the report."
                )


if processing_mode == MODE_SINGLE:

    st.session_state.setdefault("single_form_version", 0)
    v = st.session_state["single_form_version"]

    ui.section_header(
        "01",
        "Patient intake",
        "Enter the patient's details and upload a single axial brain MRI slice "
        "(PNG, JPG or DICOM).",
    )

    intake_left, intake_right = st.columns([1.15, 1], gap="large")

    # The uploader is rendered in the right column, but its value is already
    # in session state via its key, so the details form can use it.
    pending = st.session_state.get(f"single_upload_{v}")
    decoded, decode_error = None, None
    if pending is not None:
        try:
            decoded = decode_upload(pending.name, pending.getvalue())
        except ValueError as error:
            decode_error = str(error)

    with intake_left:
        with st.container(border=True):

            ui.card_title("Patient details", "Required")

            extract = st.toggle(
                "Fill details from the file",
                key="single_extract_from_filename",
                help="Reads Patient ID, Age, Sex and scan date from a DICOM "
                     "header, or from a filename shaped PATIENTID_AGE_SEX "
                     "(e.g. NS001_24_Male.png).",
            )

            parsed = (None, None, None, None, None)
            details_error = None
            if extract and decoded is not None:
                _, dicom_slice = representative(*decoded)
                try:
                    parsed = details_from_file(pending.name, dicom_slice)
                except ValueError as error:
                    details_error = str(error)
            parsed_id, parsed_age, parsed_sex, parsed_date, parsed_source = parsed

            col1, col2 = st.columns(2)
            with col1:
                if extract:
                    patient_id = st.text_input(
                        "Patient ID", value=parsed_id or "",
                        placeholder="From file", disabled=True,
                    )
                    patient_age = st.number_input(
                        "Age", min_value=0, max_value=120, value=parsed_age,
                        placeholder="From file", disabled=True,
                    )
                else:
                    patient_id = st.text_input(
                        "Patient ID", placeholder="e.g. NS-00142",
                        key=f"single_patient_id_{v}",
                    )
                    patient_age = st.number_input(
                        "Age", min_value=0, max_value=120, value=None,
                        placeholder="Years", key=f"single_patient_age_{v}",
                    )

            with col2:
                if extract:
                    patient_sex = st.selectbox(
                        "Sex", options=list(core.SEXES),
                        index=core.SEXES.index(parsed_sex) if parsed_sex in core.SEXES else None,
                        placeholder="From file", disabled=True,
                    )
                else:
                    patient_sex = st.selectbox(
                        "Sex", options=list(core.SEXES), index=None,
                        placeholder="Select", key=f"single_patient_sex_{v}",
                    )

                if extract and parsed_date is not None:
                    report_date = st.date_input("Scan date", value=parsed_date, disabled=True)
                else:
                    report_date = st.date_input("Scan date", key=f"single_scan_date_{v}")

            if extract:
                if details_error:
                    ui.callout(
                        "Couldn't read patient details from the file",
                        f"{html.escape(details_error)} Rename the file to "
                        "<b>PATIENTID_AGE_SEX</b> (e.g. NS001_24_Male.png) or "
                        "turn this off to enter details manually.",
                        kind="danger",
                        icon="!",
                    )
                elif parsed_source:
                    st.caption(f"Details read from the {parsed_source}.")
                elif pending is None:
                    st.caption(
                        "Upload a DICOM file, or an image named PATIENTID_AGE_SEX "
                        "(e.g. NS001_24_Male.png), to fill these fields."
                    )

    with intake_right:
        with st.container(border=True):

            ui.card_title("MRI scan", "PNG, JPG or DICOM")

            uploaded_file = st.file_uploader(
                "Brain MRI image",
                type=UPLOAD_TYPES,
                label_visibility="collapsed",
                key=f"single_upload_{v}",
            )

            preview_image = None
            mri_ok = True

            if uploaded_file is not None:
                if decode_error:
                    ui.callout("Unreadable file", html.escape(decode_error), kind="danger", icon="!")
                elif decoded is not None:
                    frames, slices = decoded
                    preview_image, _ = representative(frames, slices)
                    meta = f"{preview_image.width}×{preview_image.height} px"
                    if slices:
                        meta += " · DICOM"
                        if len(frames) > 1:
                            meta += f" · frame {len(frames) // 2 + 1} of {len(frames)}"
                    ui.image_preview(preview_image, uploaded_file.name, meta)

                    reasons = core.check_mri_like(np.asarray(preview_image))
                    if reasons:
                        mri_ok = mri_warning(reasons, f"single_override_{v}")

    analyze_button = st.button(
        "Run NeuroScan analysis",
        icon=":material/neurology:",
        type="primary",
        width="stretch",
    )

    if analyze_button:

        missing = [
            label for label, ok in (
                ("Patient ID", bool(patient_id)),
                ("Age", patient_age is not None),
                ("Sex", patient_sex is not None),
                ("MRI image", uploaded_file is not None),
            ) if not ok
        ]

        if missing:
            ui.callout(
                "Some details are missing",
                "Please provide: <b>" + ", ".join(missing) + "</b>.",
                kind="warning",
                icon="!",
            )
        elif preview_image is None:
            ui.callout("Unreadable image", "The uploaded file could not be opened.",
                       kind="danger", icon="!")
        elif not mri_ok:
            ui.callout(
                "Analysis not started",
                "Confirm that the image is a brain MRI slice, or upload a different file.",
                kind="warning",
                icon="!",
            )
        else:
            with st.spinner("Running analysis..."):
                data = run_single(
                    preview_image,
                    {"id": patient_id, "age": patient_age, "sex": patient_sex,
                     "date": report_date},
                    alpha,
                    cam_method,
                )
                data["pdf"] = build_pdf(data)

            st.session_state["single_report"] = data
            add_history(
                "single",
                f"{patient_id} · {display_class(data['results']['prediction_name'])}",
                f"Single scan, {data['results']['confidence']:.0%} confidence",
                data,
            )

    if "single_report" in st.session_state:

        render_single_report(st.session_state["single_report"])

        new_scan_button(
            "Clear results & start a new scan",
            ["single_report"],
            "single_form_version",
            key="single_new_scan",
        )

    else:

        st.write("")
        ui.empty_state(
            "No analysis yet",
            "Complete the intake form and run the analysis to see the report here.",
        )


# BATCH PROCESSING MODE

elif processing_mode == MODE_BATCH:

    st.session_state.setdefault("batch_upload_version", 0)

    ui.section_header(
        "01",
        "Batch intake",
        "Process multiple patients. Each scan produces its own PDF report, "
        "and all reports are bundled into one ZIP file with a CSV summary.",
    )

    guide_col, upload_col = st.columns([1, 1.3], gap="large")

    with guide_col:

        ui.callout(
            "Patient details",
            "DICOM files use the details in their header. Images are read from "
            "the filename, using <code>PATIENTID_AGE_SEX</code>.<br><br>"
            "<code>NS001_24_Male.png</code><br>"
            "<code>NS002_45_Female.jpg</code><br>"
            "<code>NS003_31_M.png</code>",
            kind="info",
            icon="i",
        )

        report_date = st.date_input(
            "Report / scan date",
            value=date.today(),
            key="batch_date",
            help="Used when a file has no study date of its own.",
        )

        include_flagged = st.toggle(
            "Include images flagged as non-MRI",
            key="batch_include_flagged",
            help="By default, files that don't look like brain MRI slices are skipped.",
        )

    with upload_col:
        with st.container(border=True):

            ui.card_title("MRI scans", "Multiple files")

            uploaded_files = st.file_uploader(
                "MRI images",
                type=UPLOAD_TYPES,
                accept_multiple_files=True,
                key=f"batch_upload_{st.session_state['batch_upload_version']}",
                label_visibility="collapsed",
            )

    if uploaded_files:

        rows, queue = [], []

        for uploaded in uploaded_files:
            row = {"Status": "Ready", "Filename": uploaded.name, "Patient ID": "",
                   "Age": "", "Sex": "", "Note": ""}
            try:
                frames, slices = decode_upload(uploaded.name, uploaded.getvalue())
                image, dicom_slice = representative(frames, slices)
                pid, age, sex, scan_date, _ = details_from_file(uploaded.name, dicom_slice)
                row.update({"Patient ID": pid, "Age": str(age), "Sex": sex})

                reasons = core.check_mri_like(np.asarray(image))
                if reasons:
                    row["Status"] = "Flagged"
                    row["Note"] = "Doesn't look like an MRI: " + mri_reasons_text(reasons)
                if not reasons or include_flagged:
                    queue.append({
                        "file": uploaded, "image": image, "row": row,
                        "patient": {"id": pid, "age": age, "sex": sex,
                                    "date": scan_date or report_date},
                    })
            except ValueError as error:
                row.update({"Status": "Invalid", "Note": str(error)})
            rows.append(row)

        for dup in core.find_duplicates([item["patient"]["id"] for item in queue]):
            for row in rows:
                if row["Patient ID"] == dup and row["Status"] != "Invalid":
                    extra = "Duplicate Patient ID: reports get a _2, _3 suffix."
                    row["Note"] = f"{row['Note']} {extra}".strip()

        invalid = sum(r["Status"] == "Invalid" for r in rows)
        flagged = sum(r["Status"] == "Flagged" for r in rows)

        ui.section_header(
            "02",
            "Review queue",
            "Check that patient details were read correctly before processing.",
        )

        ui.stat_cards([
            {"label": "Files selected", "value": f"{len(uploaded_files)}"},
            {"label": "Queued", "value": f"{len(queue)}"},
            {"label": "Flagged as non-MRI", "value": f"{flagged}",
             "sub": "Included" if include_flagged and flagged else ("Skipped" if flagged else "")},
            {"label": "Invalid", "value": f"{invalid}"},
        ])

        st.dataframe(rows, width="stretch", hide_index=True)

        if st.button(
            f"Process {len(queue)} MRI scan(s)",
            icon=":material/neurology:",
            type="primary",
            width="stretch",
            disabled=not queue,
        ):
            zip_buffer = io.BytesIO()
            successful, failed, summary = [], [], []
            used_names = set()

            with st.status(f"Processing {len(queue)} scan(s)...", expanded=True) as status:
                progress = st.progress(0.0)
                status_text = st.empty()

                with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                    for index, item in enumerate(queue):
                        patient = item["patient"]
                        status_text.caption(f"Scan {index + 1} of {len(queue)} · {patient['id']}")
                        try:
                            data = run_single(item["image"], patient, alpha, cam_method)
                            pdf = build_pdf(data)
                            name = core.unique_name(
                                f"NeuroScan_Report_{core.safe_filename(patient['id'])}", used_names,
                            ) + ".pdf"
                            archive.writestr(name, pdf)

                            res = data["results"]
                            assessment = data["assessment"]
                            successful.append({
                                "Patient ID": patient["id"],
                                "Age": str(patient["age"]),
                                "Sex": patient["sex"],
                                "Finding": display_class(res["prediction_name"]),
                                "Confidence": float(res["confidence"]),
                                "Tumor area %": round(float(res["tumor_percentage"]), 2),
                                "Review": review_flags(data),
                                "Report": name,
                            })
                            summary.append({
                                "report_id": data["report_id"],
                                "filename": item["file"].name,
                                "patient_id": patient["id"],
                                "age": patient["age"],
                                "sex": patient["sex"],
                                "scan_date": patient["date"].isoformat(),
                                "finding": display_class(res["prediction_name"]),
                                "confidence": round(float(res["confidence"]), 4),
                                "confidence_level": assessment["level"],
                                "runner_up": display_class(assessment["second_name"]),
                                "runner_up_probability": round(assessment["second_prob"], 4),
                                "tumor_area_pct": round(float(res["tumor_percentage"]), 4),
                                "needs_review": review_flags(data),
                                "report_file": name,
                            })
                        except Exception as error:
                            failed.append({"Filename": item["file"].name, "Error": str(error)})
                        progress.progress((index + 1) / len(queue))

                    if summary:
                        csv_buffer = io.StringIO()
                        writer = csv.DictWriter(csv_buffer, fieldnames=list(summary[0]))
                        writer.writeheader()
                        writer.writerows(summary)
                        archive.writestr("batch_summary.csv", csv_buffer.getvalue())

                status_text.empty()
                status.update(
                    label=f"Batch complete · {len(successful)} report(s) generated"
                    + (f", {len(failed)} failed" if failed else ""),
                    state="error" if failed and not successful else "complete",
                    expanded=False,
                )

            report = {"zip": zip_buffer.getvalue(), "successful": successful, "failed": failed}
            st.session_state["batch_report"] = report
            tumors = sum(r["Finding"] != "No Tumor" for r in successful)
            add_history(
                "batch",
                f"Batch of {len(successful)} scans",
                f"{tumors} with a tumor finding",
                report,
            )

    elif "batch_report" not in st.session_state:

        st.write("")
        ui.empty_state(
            "No scans queued",
            "Upload DICOM files, or MRI images named PATIENTID_AGE_SEX, to begin.",
        )

    if "batch_report" in st.session_state:

        report = st.session_state["batch_report"]
        successful, failed = report["successful"], report["failed"]
        tumor_count = sum(r["Finding"] != "No Tumor" for r in successful)
        review_count = sum(bool(r["Review"]) for r in successful)

        ui.section_header(
            "03",
            "Batch results",
            "Summary of every processed scan. Reports and a CSV summary are in the ZIP below.",
        )

        ui.stat_cards([
            {"label": "Reports generated", "value": f"{len(successful)}"},
            {"label": "Tumor detected", "value": f"{tumor_count}"},
            {"label": "No tumor", "value": f"{len(successful) - tumor_count}"},
            {"label": "Need review", "value": f"{review_count}",
             "sub": "Low confidence or models disagree"},
            {"label": "Failed", "value": f"{len(failed)}"},
        ])

        if successful:
            st.dataframe(
                successful,
                width="stretch",
                hide_index=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0.0, max_value=1.0, format="percent",
                    ),
                    "Tumor area %": st.column_config.NumberColumn("Tumor area", format="%.2f%%"),
                    "Review": st.column_config.TextColumn("Needs review"),
                },
            )

        if failed:
            with st.expander(f"View {len(failed)} failed file(s)"):
                st.dataframe(failed, width="stretch", hide_index=True)

        if successful:
            st.download_button(
                label=f"Download all {len(successful)} reports (ZIP)",
                icon=":material/folder_zip:",
                data=report["zip"],
                file_name="NeuroScan_Batch_Reports.zip",
                mime="application/zip",
                type="primary",
                on_click="ignore",
                width="stretch",
            )

        new_scan_button(
            "Clear results & start a new batch",
            ["batch_report"],
            "batch_upload_version",
            key="batch_new_scan",
        )


# 3D VOLUMETRIC PROCESSING MODE

def load_series(uploaded_files):
    """
    Decode and order a slice series. Returns a dict with images, names,
    spacing_mm (or None), pixel_mm (row, col) on the 224 grid (or None),
    is_dicom, and error (str or None).
    """
    decoded = []
    for uploaded in uploaded_files:
        try:
            frames, slices = decode_upload(uploaded.name, uploaded.getvalue())
        except ValueError as error:
            return {"error": f"{uploaded.name}: {error}"}
        decoded.append((uploaded.name, frames, slices))

    kinds = {slices is not None for _, _, slices in decoded}
    if len(kinds) > 1:
        return {"error": "The series mixes DICOM files and images. Upload one kind only."}

    if kinds == {True}:
        items = []
        for name, frames, slices in decoded:
            for s in slices:
                label = name if len(slices) == 1 else f"{name} [frame {s.frame + 1}]"
                items.append((label, s))
        ordered = dicom_io.sort_slices([s for _, s in items])
        label_of = {id(s): label for label, s in items}
        return {
            "error": None,
            "is_dicom": True,
            "images": [s.image for s in ordered],
            "names": [label_of[id(s)] for s in ordered],
            "spacing_mm": dicom_io.series_spacing_mm(ordered),
            "pixel_mm": dicom_io.grid_pixel_mm(ordered[0]),
            "patient_id": ordered[0].patient_id,
            "study_date": ordered[0].study_date,
        }

    decoded.sort(key=lambda item: core.natural_sort_key(item[0]))
    return {
        "error": None,
        "is_dicom": False,
        "images": [frames[0] for _, frames, _ in decoded],
        "names": [name for name, _, _ in decoded],
        "spacing_mm": None,
        "pixel_mm": None,
        "patient_id": None,
        "study_date": None,
    }


def analyze_series(series, label):
    """Run both models over a series with progress. Returns slice results or None."""
    images = series["images"]
    batch_size = pipeline.default_batch_size()
    results = []

    with st.status(f"Analyzing {len(images)} {label} slices...", expanded=True) as status:
        progress = st.progress(0.0)
        text = st.empty()
        try:
            for start in range(0, len(images), batch_size):
                end = min(start + batch_size, len(images))
                text.caption(f"Slices {start + 1}–{end} of {len(images)}")
                results.extend(pipeline.predict_slices_batch(images[start:end], batch_size))
                progress.progress(end / len(images))
        except Exception as error:
            status.update(label="Model inference failed", state="error", expanded=True)
            st.error(f"Error during analysis: {error}")
            return None
        text.empty()
        status.update(label=f"Analyzed {len(images)} {label} slices",
                      state="complete", expanded=False)
    return results


def physical_spacing(series):
    """(slice mm, (row mm, col mm)) if both known, else None."""
    if series.get("spacing_mm") and series.get("pixel_mm"):
        return series["spacing_mm"], series["pixel_mm"]
    return None


if processing_mode == MODE_VOLUME:

    st.session_state.setdefault("3d_upload_version", 0)

    ui.section_header(
        "01",
        "Volume intake",
        "Upload an ordered sequence of MRI slices from one patient, as images or a "
        "DICOM series, to reconstruct the tumor in 3D inside a translucent brain envelope.",
    )

    upload_col, settings_col = st.columns([1.3, 1], gap="large")

    with upload_col:
        with st.container(border=True):

            ui.card_title("MRI slice sequence", "Images or DICOM series")

            def clear_3d_uploads():
                st.session_state["3d_upload_version"] += 1

            uploaded_slices = st.file_uploader(
                "MRI sequence",
                type=UPLOAD_TYPES,
                accept_multiple_files=True,
                key=f"3d_upload_{st.session_state['3d_upload_version']}",
                label_visibility="collapsed",
            )

            if uploaded_slices:
                st.button(
                    f"Remove all {len(uploaded_slices)} files",
                    icon=":material/delete_sweep:",
                    on_click=clear_3d_uploads,
                    width="stretch",
                )

    with settings_col:
        with st.container(border=True):

            ui.card_title("How reconstruction works")

            st.caption(
                "Images are ordered naturally by filename (slice_2 before slice_10); "
                "DICOM slices are ordered by their position in the scanner, and their "
                "real spacing gives volumes in millilitres. Slices are classified and "
                "segmented in batches, and masks are interpolated between slices so "
                "the 3D surface stays smooth. Viewer settings can be changed after "
                "analysis without re-running the models."
            )

    if uploaded_slices:

        series = load_series(uploaded_slices)

        if series["error"]:
            ui.callout("Can't use this series", html.escape(series["error"]),
                       kind="danger", icon="!")
        else:
            names = series["names"]
            body = (
                f"Ordered from <code>{html.escape(names[0])}</code> "
                f"to <code>{html.escape(names[-1])}</code>."
            )
            phys = physical_spacing(series)
            if phys:
                body += (
                    f" DICOM spacing: slices {phys[0]:.2f} mm apart, "
                    f"pixels {phys[1][1]:.2f} mm on the analysis grid."
                )
            ui.callout(f"{len(names)} slices ready", body, kind="success", icon="✓")

            flagged = [n for n, img in zip(names, series["images"])
                       if core.check_mri_like(np.asarray(img))]
            proceed = True
            if flagged:
                proceed = mri_warning(
                    [f"{len(flagged)} of {len(names)} slices don't look like brain MRI "
                     f"(first: {flagged[0]})"],
                    f"3d_override_{st.session_state['3d_upload_version']}",
                )

            if st.button(
                "Generate volumetric analysis",
                icon=":material/view_in_ar:",
                type="primary",
                width="stretch",
                disabled=not proceed,
            ):
                slice_results = analyze_series(series, "volume")
                if slice_results is None:
                    st.stop()

                with st.spinner("Preparing volume..."):
                    prepared = [
                        volume3d.prepare_slice(np.array(img), res["tumor_prob"])
                        for img, res in zip(series["images"], slice_results)
                    ]

                agg = core.aggregate_slices(slice_results, CLASS_NAMES)

                records = [
                    {
                        "Filename": name,
                        "Prediction": display_class(res["prediction_name"]),
                        "Confidence": res["confidence"],
                        "Tumor Pixels": res["tumor_pixels"],
                        "Probabilities": res["probabilities"],
                    }
                    for name, res in zip(names, slice_results)
                ]
                if agg["best_class"] is not None:
                    best_idx = CLASS_NAMES.index(agg["best_class"])
                    ranked = sorted(
                        records,
                        key=lambda r: (r["Probabilities"][best_idx], r["Tumor Pixels"]),
                        reverse=True,
                    )
                else:
                    ranked = sorted(records, key=lambda r: r["Confidence"], reverse=True)

                report = {
                    "id": uuid.uuid4().hex[:8],
                    **agg,
                    "assessment": (
                        core.assess_confidence(agg["avg_probabilities"], CLASS_NAMES)
                        if agg["best_class"] is not None else None
                    ),
                    "ranking": [
                        {
                            "Rank": i + 1,
                            "Slice": r["Filename"],
                            "Prediction": r["Prediction"],
                            "Confidence": float(r["Confidence"]),
                            "Tumor pixels": int(r["Tumor Pixels"]),
                        }
                        for i, r in enumerate(ranked)
                    ],
                    "spacing_mm": series["spacing_mm"],
                    "pixel_mm": series["pixel_mm"],
                    # Only compact uint8/bool stacks are kept. Meshes are built
                    # (and cached) at render time, so viewer settings apply instantly.
                    "gray_stack": np.stack([p[0] for p in prepared]),
                    "brain_stack": np.stack([p[1] for p in prepared]),
                    "tumor_stack": np.stack([p[2] for p in prepared]),
                }
                st.session_state["volume_report"] = report
                add_history(
                    "volume",
                    f"3D volume · {display_class(agg['best_class']) if agg['best_class'] else 'No tumor'}",
                    f"{agg['slice_count']} slices",
                    report,
                )

    elif "volume_report" not in st.session_state:

        st.write("")
        ui.empty_state(
            "No volume loaded",
            "Upload a sequence of MRI slices or a DICOM series from a single patient to begin.",
        )


@st.cache_data(show_spinner=False, max_entries=8)
def build_3d_meshes(brain_stack, tumor_stack, slice_spacing, quality, smoothness):
    """Cached mesh reconstruction so viewer tweaks don't recompute meshes."""
    return volume3d.reconstruct(
        brain_stack, tumor_stack,
        slice_spacing=slice_spacing, quality=quality, smoothness=smoothness,
    )


def render_volume_report(report):
    rid = report["id"]

    ui.section_header(
        "02",
        "Volumetric report",
        f"{report['slice_count']} slices analyzed · "
        f"{report['pertinent_count']} showed a tumor pattern.",
    )

    if report["best_class"] is not None:
        result_banner(
            title=display_class(report["best_class"]),
            kicker="Volume result",
            note="Averaged across slices where a tumor pattern was found.",
            confidence=report["avg_confidence"],
            tumor=True,
            assessment=report.get("assessment"),
        )
    else:
        result_banner(
            title="No tumor detected",
            kicker="Volume result",
            note="No slice in this sequence showed a tumor pattern.",
            confidence=None,
            tumor=False,
        )

    ui.section_header(
        "03",
        "3D reconstruction",
        "Drag to rotate, scroll to zoom, click legend items to toggle layers.",
    )

    viewer_col, controls_col = st.columns([3, 1], gap="large")

    dicom_spacing = None
    if report.get("spacing_mm") and report.get("pixel_mm"):
        dicom_spacing = report["spacing_mm"] / report["pixel_mm"][1]

    with controls_col:
        with st.container(border=True):

            ui.card_title("Viewer")

            if dicom_spacing is not None:
                use_dicom = st.toggle(
                    "Use DICOM spacing", value=True, key=f"vol_dicom_{rid}",
                    help="Uses the real slice and pixel spacing from the DICOM "
                         "headers, so proportions and volumes are physical.",
                )
            else:
                use_dicom = False

            if use_dicom:
                slice_spacing = float(np.clip(dicom_spacing, 0.25, 40.0))
                st.caption(
                    f"Slice spacing {report['spacing_mm']:.2f} mm "
                    f"({slice_spacing:.2f} grid px)"
                )
            else:
                estimated = volume3d.estimate_slice_spacing(report["brain_stack"])
                auto_depth = st.toggle(
                    "Auto depth",
                    value=estimated is not None,
                    disabled=estimated is None,
                    key=f"vol_auto_{rid}",
                    help="Estimates slice spacing from how the head's cross-section "
                         "narrows through the sequence. Unavailable when the "
                         "sequence is too short.",
                )
                if auto_depth and estimated is not None:
                    slice_spacing = round(estimated * 2) / 2
                    st.caption(f"Estimated slice spacing: {slice_spacing:.1f}")
                else:
                    slice_spacing = st.slider(
                        "Slice depth spacing",
                        min_value=1.0, max_value=12.0,
                        value=volume3d.DEFAULT_SLICE_SPACING, step=0.5,
                        key=f"vol_spacing_{rid}",
                        help="Distance between slices relative to in-plane pixels. "
                             "Raise it if the volume looks flattened.",
                    )

            quality = st.segmented_control(
                "Mesh quality",
                options=list(volume3d.QUALITY_PRESETS),
                default="Balanced",
                key=f"vol_quality_{rid}",
                help="Higher quality uses a finer grid and more triangles.",
            ) or "Balanced"

            smoothness = st.slider(
                "Surface smoothing", min_value=0, max_value=30, value=12,
                key=f"vol_smooth_{rid}",
                help="Taubin smoothing iterations. Removes voxel ripples "
                     "without shrinking the mesh.",
            )

            show_brain = st.toggle("Brain envelope", value=True, key=f"vol_brain_{rid}")
            show_plane = st.toggle("MRI slice plane", value=True, key=f"vol_plane_{rid}")
            show_axes = st.toggle("Axes", value=False, key=f"vol_axes_{rid}")

            slice_count = report["slice_count"]
            default_slice = volume3d.best_slice_index(report["tumor_stack"], report["brain_stack"])
            plane_index = default_slice
            if show_plane and slice_count > 1:
                plane_index = st.slider(
                    "Slice plane position",
                    min_value=1, max_value=slice_count, value=default_slice + 1,
                    key=f"vol_plane_pos_{rid}",
                    help="Defaults to the slice with the largest tumor area.",
                ) - 1

    with st.spinner("Building 3D meshes..."):
        recon = build_3d_meshes(
            report["brain_stack"], report["tumor_stack"],
            slice_spacing, quality, smoothness,
        )

    with viewer_col:
        with st.container(border=True):
            if recon["brain"] is None and recon["tumor"] is None:
                ui.empty_state(
                    "Nothing to reconstruct",
                    "No structures were detected in the uploaded slices.",
                )
            else:
                fig = volume3d.build_figure(
                    recon,
                    gray_stack=report["gray_stack"],
                    brain_stack=report["brain_stack"],
                    show_brain=show_brain,
                    slice_index=plane_index if show_plane else None,
                )
                st.plotly_chart(
                    ui.style_3d_figure(fig, show_axes=show_axes),
                    width="stretch",
                    theme="streamlit",
                    config={"displaylogo": False},
                )
                faces = sum(m.n_faces for m in (recon["brain"], recon["tumor"]) if m is not None)
                st.caption(
                    f"{faces:,} triangles · {recon['grid']}×{recon['grid']} grid · "
                    f"built in {recon['seconds']:.2f}s"
                )

    tumor_mesh = recon["tumor"]
    physical = use_dicom and report.get("pixel_mm")
    if physical:
        row_mm, col_mm = report["pixel_mm"]

    if tumor_mesh is not None:
        first, last = tumor_mesh.stats["slice_range"]
        multi = last > first
        volume_px3 = tumor_mesh.stats["volume_px3"]
        if physical:
            volume_card = {
                "label": "Tumor volume",
                "value": f"{volume_px3 * col_mm * col_mm * row_mm / 1000:,.2f} mL",
                "sub": "From the mesh, using DICOM spacing",
            }
        else:
            volume_card = {
                "label": "Tumor volume",
                "value": f"{volume_px3:,.0f}",
                "sub": "px³ on the 224-px grid, from the mesh",
            }
        mass_cards = [
            volume_card,
            {
                "label": "Tumor extent",
                "value": f"{first + 1}–{last + 1}" if multi else f"{first + 1}",
                "sub": "Slices containing the mass" if multi else "Slice containing the mass",
            },
            {
                "label": "Separate masses",
                "value": f"{recon['components']}",
                "sub": "After removing noise specks",
            },
        ]
    else:
        mass_cards = [{"label": "Tumor volume", "value": "0",
                       "sub": "No tumor surface reconstructed"}]

    ui.stat_cards(mass_cards + [
        {
            "label": "Tumor area",
            "value": f"{report['tumor_pct']:.2f}%",
            "sub": f"{report['tumor_pixels']:,} of {report['total_pixels']:,} px",
        },
        {
            "label": "Slices",
            "value": f"{report['pertinent_count']} / {report['slice_count']}",
            "sub": "With tumor pattern",
        },
    ])

    ui.section_header("04", "Diagnostic detail")

    detail_left, detail_right = st.columns([1, 1.4], gap="large")

    with detail_left:
        with st.container(border=True):
            ui.card_title("Averaged class probabilities", "Tumor slices")
            if report["best_class"] is not None:
                ui.probability_bars(CLASS_LABELS, report["avg_probabilities"])
            else:
                st.caption("Not applicable. No tumor slices in this volume.")

    with detail_right:
        with st.container(border=True):
            ui.card_title("Slice influence ranking", "Highest first")
            st.dataframe(
                report["ranking"],
                width="stretch",
                hide_index=True,
                height=320,
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", width="small"),
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0.0, max_value=1.0, format="percent",
                    ),
                    "Tumor pixels": st.column_config.NumberColumn(
                        "Tumor pixels", format="localized",
                    ),
                },
            )

    render_exports(report, recon, slice_spacing, physical)


def render_exports(report, recon, slice_spacing, physical):
    ui.section_header(
        "05",
        "Export",
        "Surfaces for 3D printing or CAD (STL, OBJ) and mask volumes for medical "
        "imaging tools such as 3D Slicer or ITK-SNAP (NIfTI).",
    )

    grid_to_224 = 224.0 / recon["grid"]
    if physical:
        row_mm, col_mm = report["pixel_mm"]
        scale = (grid_to_224 * col_mm, grid_to_224 * row_mm, grid_to_224 * col_mm)
        voxel = (report["spacing_mm"], row_mm, col_mm)
        units = "millimetres"
    else:
        scale = (grid_to_224,) * 3
        voxel = (float(slice_spacing), 1.0, 1.0)
        units = "224-px grid units (no physical spacing available)"

    st.caption(f"Exported in {units}.")

    columns = st.columns(4)
    tumor, brain = recon["tumor"], recon["brain"]
    rid = report["id"]

    with columns[0]:
        st.download_button(
            "Tumor surface (STL)", icon=":material/deployed_code:",
            data=export3d.mesh_to_stl(tumor, scale, "Tumor") if tumor is not None else b"",
            file_name="NeuroScan_tumor.stl", mime="model/stl",
            disabled=tumor is None, on_click="ignore", width="stretch",
            key=f"exp_stl_{rid}",
        )
    with columns[1]:
        st.download_button(
            "Tumor surface (OBJ)", icon=":material/deployed_code:",
            data=export3d.mesh_to_obj(tumor, scale, "Tumor") if tumor is not None else b"",
            file_name="NeuroScan_tumor.obj", mime="model/obj",
            disabled=tumor is None, on_click="ignore", width="stretch",
            key=f"exp_obj_{rid}",
        )
    with columns[2]:
        st.download_button(
            "Brain surface (STL)", icon=":material/deployed_code:",
            data=export3d.mesh_to_stl(brain, scale, "Brain") if brain is not None else b"",
            file_name="NeuroScan_brain.stl", mime="model/stl",
            disabled=brain is None, on_click="ignore", width="stretch",
            key=f"exp_brain_{rid}",
        )
    with columns[3]:
        masks = io.BytesIO()
        with zipfile.ZipFile(masks, "w", zipfile.ZIP_STORED) as archive:
            archive.writestr("tumor_mask.nii.gz", export3d.stack_to_nifti(report["tumor_stack"], voxel))
            archive.writestr("brain_mask.nii.gz", export3d.stack_to_nifti(report["brain_stack"], voxel))
            archive.writestr("mri.nii.gz", export3d.stack_to_nifti(report["gray_stack"], voxel))
        st.download_button(
            "Masks & MRI (NIfTI)", icon=":material/folder_zip:",
            data=masks.getvalue(),
            file_name="NeuroScan_volume_nifti.zip", mime="application/zip",
            on_click="ignore", width="stretch", key=f"exp_nii_{rid}",
        )


if processing_mode == MODE_VOLUME and "volume_report" in st.session_state:

    render_volume_report(st.session_state["volume_report"])

    new_scan_button(
        "Clear results & start a new volume",
        ["volume_report"],
        "3d_upload_version",
        key="volume_new_scan",
    )


# COMPARE SCANS MODE

def burden(series, results):
    """
    Tumor burden of one scan: area for a single slice, volume for a series.
    Returns value, units, physical flag, best slice index and the aggregate.
    """
    agg = core.aggregate_slices(results, CLASS_NAMES)
    pixels = [r["tumor_pixels"] for r in results]
    phys = physical_spacing(series) if len(results) > 1 else (
        (None, series["pixel_mm"]) if series.get("pixel_mm") else None
    )
    # Tumor pixels are on the 224 segmentation grid.
    if len(results) == 1:
        if phys:
            row_mm, col_mm = phys[1]
            value, units = pixels[0] * row_mm * col_mm / 100.0, "cm²"
        else:
            value, units = float(pixels[0]), "px"
    else:
        if phys:
            spacing, (row_mm, col_mm) = phys
            value, units = sum(pixels) * row_mm * col_mm * spacing / 1000.0, "mL"
        else:
            value, units = float(sum(pixels)), "px (summed over slices)"
    return {
        "value": value,
        "units": units,
        "physical": phys is not None,
        "best": int(np.argmax(pixels)) if max(pixels) > 0 else len(results) // 2,
        "agg": agg,
        "slices": len(results),
    }


def format_burden(b):
    if b["units"] in ("mL", "cm²"):
        return f"{b['value']:,.2f} {b['units']}"
    return f"{b['value']:,.0f} {b['units']}"


if processing_mode == MODE_COMPARE:

    st.session_state.setdefault("compare_version", 0)
    cv = st.session_state["compare_version"]

    ui.section_header(
        "01",
        "Longitudinal comparison",
        "Compare a baseline and a follow-up scan of the same patient to see how the "
        "tumor burden changed. Each side takes one slice or a whole series.",
    )

    patient_label = st.text_input(
        "Patient ID (optional)", key=f"cmp_patient_{cv}", placeholder="e.g. NS-00142",
    )

    sides = {}
    base_col, follow_col = st.columns(2, gap="large")
    for column, side, title, default_date in (
        (base_col, "baseline", "Baseline scan", None),
        (follow_col, "followup", "Follow-up scan", date.today()),
    ):
        with column:
            with st.container(border=True):
                ui.card_title(title, "Images or DICOM")
                scan_date = st.date_input(
                    "Scan date", value=default_date, key=f"cmp_date_{side}_{cv}",
                )
                files = st.file_uploader(
                    title, type=UPLOAD_TYPES, accept_multiple_files=True,
                    key=f"cmp_upload_{side}_{cv}", label_visibility="collapsed",
                )
                sides[side] = {"files": files, "date": scan_date}

    ui.callout(
        "Comparable measurements",
        "Changes are only meaningful when both scans use the same sequence, "
        "orientation and slice coverage. With DICOM spacing on both sides, burden "
        "is reported in mL (series) or cm² (single slice); otherwise in pixels.",
        kind="info",
        icon="i",
    )

    ready = all(s["files"] for s in sides.values())

    if st.button(
        "Compare scans",
        icon=":material/compare:",
        type="primary",
        width="stretch",
        disabled=not ready,
    ):
        loaded = {}
        for side, info in sides.items():
            series = load_series(info["files"])
            if series["error"]:
                ui.callout(f"Can't use the {side} scan", html.escape(series["error"]),
                           kind="danger", icon="!")
                st.stop()
            loaded[side] = series

        measured = {}
        for side, label in (("baseline", "baseline"), ("followup", "follow-up")):
            results = analyze_series(loaded[side], label)
            if results is None:
                st.stop()
            b = burden(loaded[side], results)
            best = b["best"]
            image = loaded[side]["images"][best]
            mask = (results[best]["tumor_prob"] > pipeline.SEG_THRESHOLD).astype(np.uint8) * 255
            b["image"] = image
            b["overlay"] = pipeline.make_overlay(image, mask, alpha)
            b["best_name"] = loaded[side]["names"][best]
            measured[side] = b

        base, follow = measured["baseline"], measured["followup"]
        if base["units"] != follow["units"]:
            # Fall back to pixel units on both sides.
            for b in (base, follow):
                b["value"] = float(b["agg"]["tumor_pixels"])
                b["units"] = "px" if b["slices"] == 1 else "px (summed over slices)"
            unit_note = (
                "The two scans don't share units (DICOM spacing or slice count "
                "differs), so both are compared in pixels."
            )
        else:
            unit_note = None

        dates = [sides["baseline"]["date"], sides["followup"]["date"]]
        report = {
            "patient": patient_label,
            "baseline": base,
            "followup": follow,
            "dates": dates,
            "change": core.compare_measurements(base["value"], follow["value"]),
            "unit_note": unit_note,
        }
        st.session_state["compare_report"] = report
        add_history(
            "compare",
            f"Comparison · {core.TREND_LABELS[report['change']['trend']]}",
            patient_label or "Baseline vs follow-up",
            report,
        )

    if "compare_report" in st.session_state:

        report = st.session_state["compare_report"]
        base, follow, change = report["baseline"], report["followup"], report["change"]
        d0, d1 = report["dates"]

        ui.section_header(
            "02",
            "Comparison result",
            (f"Patient {report['patient']} · " if report["patient"] else "")
            + f"{base['slices']} vs {follow['slices']} slices",
        )

        trend = change["trend"]
        kind = {"grew": "danger", "new": "danger", "stable": "info",
                "shrank": "success", "resolved": "success", "absent": "success"}[trend]
        pct_text = (
            f"{change['change_pct']:+.1f}%" if change["change_pct"] is not None else "n/a"
        )
        ui.diagnosis_banner(
            title=core.TREND_LABELS[trend],
            kicker="Tumor burden change",
            note=f"{format_burden(base)} at baseline → {format_burden(follow)} at follow-up "
                 f"({pct_text}). Changes under {core.STABLE_CHANGE_PCT:.0f}% count as stable.",
            confidence=None,
            kind=kind,
        )

        if report["unit_note"]:
            ui.callout("Units", report["unit_note"], kind="warning", icon="!")

        interval = (d1 - d0).days if d0 and d1 else None

        ui.stat_cards([
            {"label": "Baseline burden", "value": format_burden(base),
             "sub": f"{d0:%d %b %Y}" if d0 else "No date"},
            {"label": "Follow-up burden", "value": format_burden(follow),
             "sub": f"{d1:%d %b %Y}" if d1 else "No date"},
            {"label": "Change", "value": pct_text,
             "sub": core.TREND_LABELS[trend]},
            {"label": "Interval", "value": f"{interval} days" if interval is not None else "n/a",
             "sub": "Between scan dates"},
        ])

        def finding(agg):
            if agg["best_class"] is None:
                return "No Tumor", None
            return display_class(agg["best_class"]), agg["avg_confidence"]

        rows = []
        for label, b, d in (("Baseline", base, d0), ("Follow-up", follow, d1)):
            name, conf = finding(b["agg"])
            rows.append({
                "Scan": label,
                "Date": d.isoformat() if d else "",
                "Finding": name,
                "Confidence": float(conf) if conf is not None else None,
                "Slices with tumor": f"{b['agg']['pertinent_count']} / {b['slices']}",
                "Tumor burden": format_burden(b),
            })

        st.dataframe(
            rows, width="stretch", hide_index=True,
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0.0, max_value=1.0, format="percent",
                ),
            },
        )

        ui.section_header(
            "03",
            "Largest tumor slice",
            "The slice with the most segmented tumor on each side.",
        )
        ui.image_grid([
            (base["image"], "Baseline", "Baseline MRI", base["best_name"]),
            (base["overlay"], "Overlay", "Baseline tumor", format_burden(base)),
            (follow["image"], "Follow-up", "Follow-up MRI", follow["best_name"]),
            (follow["overlay"], "Overlay", "Follow-up tumor", format_burden(follow)),
        ])

        new_scan_button(
            "Clear results & start a new comparison",
            ["compare_report"],
            "compare_version",
            key="compare_new_scan",
        )

    elif not ready:

        st.write("")
        ui.empty_state(
            "Waiting for both scans",
            "Upload a baseline and a follow-up scan to compare them.",
        )


# ABOUT NEUROSCAN

ui.section_header("i", "About NeuroScan")

about_pipeline, about_performance, about_model, about_disclaimer = st.tabs([
    "How it works",
    "Model performance",
    "Model information",
    "Medical disclaimer",
])

with about_pipeline:

    st.write("")

    ui.pipeline([
        ("Ingest", "PNG/JPG or DICOM is decoded, windowed, converted to RGB and resized."),
        ("Screen", "Images that don't look like brain MRI are flagged before analysis."),
        ("Classify", "EfficientNet-B0 predicts the tumor class with a confidence grade."),
        ("Explain", "Grad-CAM or Grad-CAM++ highlights the regions behind the prediction."),
        ("Segment", "U-Net predicts a pixel-level tumor mask, cross-checked with the classifier."),
        ("Report", "Findings, images and a clinician sign-off are compiled into a PDF."),
    ])

    st.caption(
        "Batch mode repeats this for every file and bundles the reports and a CSV "
        "summary into a ZIP. 3D mode batches slices through both models, "
        "interpolates the masks between slices and meshes them with marching cubes. "
        "Compare mode measures tumor burden on two scans and reports the change."
    )

with about_performance:

    st.write("")
    metrics = core.MODEL_METRICS

    ui.stat_cards([
        {"label": "Accuracy", "value": f"{metrics['accuracy'] * 100:.2f}%",
         "sub": f"{metrics['test_images']:,} held-out test images"},
        {"label": "Precision", "value": f"{metrics['precision']:.3f}", "sub": "Weighted average"},
        {"label": "Recall", "value": f"{metrics['recall']:.3f}", "sub": "Weighted average"},
        {"label": "F1 score", "value": f"{metrics['f1']:.3f}", "sub": "Weighted average"},
    ])

    cm_col, table_col = st.columns([1.2, 1], gap="large")
    labels = [display_class(c) for c in metrics["classes"]]
    confusion = np.asarray(metrics["confusion"])

    with cm_col:
        with st.container(border=True):
            ui.card_title("Confusion matrix", "Test set")
            row_share = confusion / confusion.sum(axis=1, keepdims=True)
            heatmap = go.Figure(go.Heatmap(
                z=row_share,
                x=labels,
                y=labels,
                customdata=confusion,
                text=confusion,
                texttemplate="%{text}",
                textfont={"size": 13},
                colorscale=[[0.0, "rgba(59,130,246,0.06)"], [1.0, "#1D4ED8"]],
                zmin=0, zmax=1,
                xgap=2, ygap=2,
                showscale=False,
                hovertemplate="True %{y}, predicted %{x}<br>%{customdata} images "
                              "(%{z:.1%} of true %{y})<extra></extra>",
            ))
            heatmap.update_layout(
                height=360,
                margin=dict(l=0, r=0, t=10, b=0),
                xaxis=dict(title="Predicted class", side="bottom", showgrid=False),
                yaxis=dict(title="True class", autorange="reversed", showgrid=False),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(heatmap, width="stretch", theme="streamlit",
                            config={"displaylogo": False, "displayModeBar": False})
            st.caption("Cell shade is the share of each true class. Counts are images.")

    with table_col:
        with st.container(border=True):
            ui.card_title("Per-class results")
            st.dataframe(
                [
                    {
                        "Class": display_class(name),
                        "Precision": vals["precision"],
                        "Recall": vals["recall"],
                        "F1": vals["f1"],
                        "Test images": vals["support"],
                    }
                    for name, vals in metrics["per_class"].items()
                ],
                width="stretch",
                hide_index=True,
                column_config={
                    "Precision": st.column_config.NumberColumn(format="%.2f"),
                    "Recall": st.column_config.NumberColumn(format="%.2f"),
                    "F1": st.column_config.NumberColumn(format="%.2f"),
                },
            )
            st.caption(
                "Healthy scans are recognised almost perfectly (99% recall). The "
                "main weakness is glioma: 43 of 300 test gliomas were labelled "
                "meningioma, which is why close glioma/meningioma calls are "
                "flagged for review."
            )

with about_model:

    st.write("")

    info = MODELS["info"]
    ui.spec_grid([
        ("NeuroScan version", core.APP_VERSION),
        ("Classifier", "EfficientNet-B0"),
        ("Classifier weights", info["classifier_weights"]),
        ("Segmentation", "U-Net"),
        ("Segmentation weights", info["segmentation_weights"]),
        ("Explainability", ", ".join(pipeline.CAM_METHODS)),
        ("Classes", f"{len(CLASS_NAMES)}"),
        ("Input size", "224 × 224"),
        ("Device", info["device"]),
        ("Training data", "~5,000 brain MRI images"),
    ])

with about_disclaimer:

    st.write("")

    ui.callout(
        "Not a medical device",
        "NeuroScan is a research prototype. It is <b>not</b> intended to replace "
        "professional medical diagnosis or the opinion of a qualified radiologist "
        "or physician. Always consult a qualified medical professional before "
        "making clinical decisions.",
        kind="warning",
        icon="!",
    )


ui.footer(core.APP_VERSION)


# SESSION HISTORY (rendered last so this run's analyses are included)

with history_slot:
    history = st.session_state.get("history", [])
    if not history:
        st.caption("Analyses you run in this session appear here so you can reopen them.")
    for entry in history:
        mode, _ = HISTORY_KINDS[entry["kind"]]
        st.button(
            f"{entry['title']} · {entry['time']}",
            key=f"history_{entry['id']}",
            help=entry["subtitle"],
            icon=MODE_ICONS[mode],
            on_click=open_history,
            args=(entry["id"],),
            type="tertiary",
            width="stretch",
        )
    if history:
        st.button("Clear history", key="history_clear", on_click=clear_history,
                  icon=":material/delete:", type="tertiary")
