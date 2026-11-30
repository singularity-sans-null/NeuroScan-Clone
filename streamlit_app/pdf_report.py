"""
pdf_report.py
-------------

Generates the downloadable NeuroScan PDF report.

Layout follows a plain clinical-report style: a compact letterhead,
key/value blocks separated by hairline rules, a single accent colour,
and a running footer ("Page X of Y") on every page.

Images are passed in memory (PIL images, numpy arrays or file paths), so
nothing is written to a shared temp folder.
"""

from datetime import datetime
from io import BytesIO
import html
import secrets

import numpy as np
from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Palette & type
# ---------------------------------------------------------------------------

INK = colors.HexColor("#1a1d21")
MUTED = colors.HexColor("#6b7280")
RULE = colors.HexColor("#d4d7dc")
ACCENT = colors.HexColor("#1f3a5f")
PANEL = colors.HexColor("#f4f5f7")
WARN_PANEL = colors.HexColor("#fdf3e1")
WARN = colors.HexColor("#b45309")

MARGIN = 18 * mm
PAGE_W, PAGE_H = A4
CONTENT_W = PAGE_W - 2 * MARGIN

BASE = "Helvetica"
BOLD = "Helvetica-Bold"


def _style(name, **kw):
    defaults = dict(fontName=BASE, fontSize=9.5, leading=13, textColor=INK)
    defaults.update(kw)
    return ParagraphStyle(name, **defaults)


S = {
    "brand": _style("brand", fontName=BOLD, fontSize=15, leading=18, textColor=ACCENT),
    "doc_title": _style("doc_title", fontSize=9.5, textColor=MUTED),
    "meta": _style("meta", fontSize=8.5, leading=12, textColor=MUTED, alignment=TA_RIGHT),
    "section": _style("section", fontName=BOLD, fontSize=8, leading=10,
                      textColor=ACCENT, spaceBefore=0, spaceAfter=0),
    "label": _style("label", fontSize=8, leading=10, textColor=MUTED),
    "value": _style("value", fontName=BOLD, fontSize=10, leading=13),
    "result": _style("result", fontName=BOLD, fontSize=16, leading=20),
    "body": _style("body", fontSize=9, leading=13),
    "caption": _style("caption", fontSize=8, leading=10, textColor=MUTED),
    "small": _style("small", fontSize=7.5, leading=10.5, textColor=MUTED),
    "warn": _style("warn", fontSize=8.5, leading=12, textColor=WARN),
}


def _esc(value):
    return html.escape(str(value))


def _label(prediction_name):
    text = str(prediction_name).replace("notumor", "no tumor").replace("_", " ")
    return text.capitalize()


def _section(title):
    """Small-caps style section label with a hairline under it."""
    t = Table([[Paragraph(title.upper(), S["section"])]], colWidths=[CONTENT_W])
    t.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, -1), 0.6, ACCENT),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def _kv_grid(pairs, cols=4):
    """Label-over-value cells laid out in a grid, no borders."""
    cells = [
        [Paragraph(label, S["label"]), Paragraph(value, S["value"])]
        for label, value in pairs
    ]
    rows = []
    for i in range(0, len(cells), cols):
        chunk = cells[i:i + cols]
        chunk += [""] * (cols - len(chunk))
        rows.append(chunk)

    inner = []
    for row in rows:
        inner.append([
            Table([[c[0]], [c[1]]], style=[
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
            ]) if c else ""
            for c in row
        ])

    t = Table(inner, colWidths=[CONTENT_W / cols] * cols)
    t.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return t


def _rows_table(rows, widths=(0.45, 0.55)):
    """Two-column label/value rows separated by hairlines."""
    table = Table(
        [[Paragraph(a, S["body"]), Paragraph(b, S["body"])] for a, b in rows],
        colWidths=[CONTENT_W * widths[0], CONTENT_W * widths[1]],
    )
    table.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TEXTCOLOR", (0, 0), (0, -1), MUTED),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return table


def _png_buffer(image):
    """PIL image, numpy array (uint8, float 0-1 or bool) or path -> PNG buffer."""
    if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
        return image
    if not isinstance(image, PILImage.Image):
        array = np.asarray(image)
        if array.dtype == bool:
            array = array.astype(np.uint8) * 255
        elif np.issubdtype(array.dtype, np.floating):
            scale = 255.0 if array.size and array.max() <= 1.0 else 1.0
            array = np.clip(array * scale, 0, 255)
        image = PILImage.fromarray(np.asarray(array).astype(np.uint8))
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def _image_or_blank(image, size):
    try:
        img = Image(_png_buffer(image), width=size, height=size)
        img.hAlign = "CENTER"
        return img
    except Exception:
        return Paragraph("Image unavailable", S["caption"])


def _footer_canvas(report_ref):
    """Canvas class that draws the running footer with 'Page X of Y'."""

    class FooterCanvas(rl_canvas.Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved_pages = []

        def showPage(self):
            self._saved_pages.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total = len(self._saved_pages)
            for state in self._saved_pages:
                self.__dict__.update(state)
                self._draw_footer(total)
                super().showPage()
            super().save()

        def _draw_footer(self, total):
            self.saveState()
            y = MARGIN - 8 * mm
            self.setStrokeColor(RULE)
            self.setLineWidth(0.5)
            self.line(MARGIN, y + 4 * mm, PAGE_W - MARGIN, y + 4 * mm)
            self.setFont(BASE, 7.5)
            self.setFillColor(MUTED)
            self.drawString(
                MARGIN, y,
                f"NeuroScan  |  {report_ref}  |  For research and educational use only",
            )
            self.drawRightString(
                PAGE_W - MARGIN, y, f"Page {self._pageNumber} of {total}"
            )
            self.restoreState()

    return FooterCanvas


def new_report_ref(now=None):
    """Unique report reference, e.g. NS-20261127-143005-7F3A."""
    now = now or datetime.now()
    return f"NS-{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2).upper()}"


def create_pdf_report(
    patient_id,
    patient_age,
    patient_sex,
    report_date,
    prediction_name,
    confidence,
    tumor_percentage,
    tumor_pixels,
    total_pixels,
    original_image,
    gradcam_image,
    mask_image,
    overlay_image,
    logo_path,
    probabilities=None,
    assessment=None,
    agreement_note=None,
    model_info=None,
    review=None,
    app_version=None,
    cam_label="Grad-CAM",
    report_ref=None,
):
    """
    Build the PDF and return it as a BytesIO.

    probabilities: optional list of (class label, probability).
    assessment: optional core.assess_confidence() result.
    agreement_note: optional classifier/segmentation disagreement text.
    model_info: optional {label: value} describing models and weights.
    review: optional clinician review dict with reviewer, final_finding,
        agrees, notes, reviewed_at, mask_adjusted, tumor_percentage.
        Without it, a blank sign-off block is printed.
    """
    buffer = BytesIO()
    generated = datetime.now()
    report_ref = report_ref or new_report_ref(generated)

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN + 4 * mm,
        title=f"NeuroScan Report - {patient_id}",
        author="NeuroScan",
    )

    story = []

    # ------------------------------------------------------------------
    # Letterhead
    # ------------------------------------------------------------------
    # ReportLab reads image files lazily at build time, so check up front.
    try:
        with open(logo_path, "rb") as handle:
            logo = Image(BytesIO(handle.read()), width=13 * mm, height=13 * mm)
    except (OSError, TypeError):
        logo = ""

    brand = [
        Paragraph("NeuroScan", S["brand"]),
        Paragraph("Brain MRI Analysis Report", S["doc_title"]),
    ]
    status = "Clinician reviewed" if review else "Awaiting clinician review"
    meta = Paragraph(
        f"Report ref. {report_ref}<br/>"
        f"Generated {generated:%d %b %Y, %H:%M}<br/>"
        f"Status: {status}",
        S["meta"],
    )

    head = Table(
        [[logo, brand, meta]],
        colWidths=[17 * mm, CONTENT_W * 0.5, CONTENT_W * 0.5 - 17 * mm],
    )
    head.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LINEBELOW", (0, 0), (-1, -1), 1.2, INK),
    ]))
    story += [head, Spacer(1, 5 * mm)]

    # ------------------------------------------------------------------
    # Patient
    # ------------------------------------------------------------------
    scan_date = (
        report_date.strftime("%d %b %Y")
        if hasattr(report_date, "strftime") else str(report_date)
    )
    story += [
        _section("Patient"),
        _kv_grid([
            ("Patient ID", _esc(patient_id) or "-"),
            ("Age", _esc(patient_age)),
            ("Sex", _esc(patient_sex)),
            ("Scan date", _esc(scan_date)),
        ]),
        Spacer(1, 6 * mm),
    ]

    # ------------------------------------------------------------------
    # Findings
    # ------------------------------------------------------------------
    label = _label(prediction_name)
    uncertain = bool(assessment and assessment["level"] == "low")

    result_panel = Table(
        [[
            [
                Paragraph(
                    "Model classification (uncertain)" if uncertain
                    else "Model classification",
                    S["label"],
                ),
                Paragraph(_esc(label), S["result"]),
            ],
            [
                Paragraph("Confidence", S["label"]),
                Paragraph(f"{confidence * 100:.1f}%", S["result"]),
            ],
        ]],
        colWidths=[CONTENT_W * 0.65, CONTENT_W * 0.35],
    )
    result_panel.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), WARN_PANEL if uncertain else PANEL),
        ("LINEBEFORE", (0, 0), (0, -1), 2.5, WARN if uncertain else ACCENT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))

    rows = []
    if assessment:
        level = {
            "high": "High",
            "moderate": "Moderate",
            "low": "<b>Low - clinician review recommended</b>",
        }.get(assessment["level"], _esc(assessment["level"]))
        rows += [
            ["Confidence level", level],
            [
                "Next most likely class",
                f"{_esc(_label(assessment['second_name']))} "
                f"({assessment['second_prob'] * 100:.1f}%)",
            ],
        ]
    rows += [
        ["Segmented tumour area", f"{tumor_percentage:.2f}% of slice"],
        ["Tumour pixels", f"{tumor_pixels:,}"],
        ["Total pixels", f"{total_pixels:,}"],
    ]

    story += [
        _section("Findings"), Spacer(1, 3 * mm),
        result_panel, Spacer(1, 3 * mm),
        _rows_table(rows),
    ]

    notes = []
    if assessment and assessment["level"] != "high":
        notes.append(assessment["message"])
    if agreement_note:
        notes.append(agreement_note)
    for note in notes:
        story += [
            Spacer(1, 2 * mm),
            Paragraph(f"<b>Note.</b> {_esc(note)}", S["warn" if uncertain else "small"]),
        ]

    if probabilities:
        story += [
            Spacer(1, 4 * mm),
            Paragraph("Class probabilities", S["label"]),
            Spacer(1, 1 * mm),
            _rows_table([
                [_esc(name), f"{float(p) * 100:.2f}%"] for name, p in probabilities
            ]),
        ]
    story.append(Spacer(1, 6 * mm))

    # ------------------------------------------------------------------
    # Images
    # ------------------------------------------------------------------
    size = 52 * mm
    col = CONTENT_W / 2
    adjusted = bool(review and review.get("mask_adjusted"))

    def fig(image, n, caption):
        return [
            _image_or_blank(image, size),
            Paragraph(f"<b>Fig. {n}</b>  {caption}", S["caption"]),
        ]

    figs = Table(
        [
            [fig(original_image, 1, "Input MRI slice"),
             fig(gradcam_image, 2, f"{_esc(cam_label)} attention map")],
            [fig(mask_image, 3, "Segmentation mask (clinician-adjusted)" if adjusted
                 else "Predicted segmentation mask"),
             fig(overlay_image, 4, "Mask overlaid on input")],
        ],
        colWidths=[col, col],
    )
    figs.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story += [KeepTogether([_section("Imaging"), Spacer(1, 3 * mm), figs])]

    # ------------------------------------------------------------------
    # Clinician review
    # ------------------------------------------------------------------
    block = [_section("Clinician review"), Spacer(1, 3 * mm)]
    if review:
        verdict = "Agrees with AI result" if review.get("agrees") else "<b>Overrides AI result</b>"
        review_rows = [
            ["Final finding", f"<b>{_esc(review.get('final_finding') or label)}</b>"],
            ["Review outcome", verdict],
            ["Reviewed by", _esc(review.get("reviewer") or "-")],
            ["Reviewed at", _esc(review.get("reviewed_at") or "-")],
        ]
        if adjusted and review.get("tumor_percentage") is not None:
            review_rows.append([
                "Adjusted tumour area", f"{review['tumor_percentage']:.2f}% of slice",
            ])
        if review.get("notes"):
            review_rows.append(["Notes", _esc(review["notes"]).replace("\n", "<br/>")])
        block.append(_rows_table(review_rows))
    else:
        blank = "_" * 40
        block.append(_rows_table([
            ["Final finding", blank],
            ["Reviewed by", blank],
            ["Signature", blank],
            ["Date", blank],
        ]))
    story += [Spacer(1, 6 * mm), KeepTogether(block)]

    # ------------------------------------------------------------------
    # Model & software
    # ------------------------------------------------------------------
    if model_info or app_version:
        info_rows = []
        if app_version:
            info_rows.append(["NeuroScan version", _esc(app_version)])
        for key, value in (model_info or {}).items():
            info_rows.append([_esc(key), _esc(value)])
        story += [
            Spacer(1, 6 * mm),
            KeepTogether([
                _section("Model & software"), Spacer(1, 3 * mm), _rows_table(info_rows),
            ]),
        ]

    # ------------------------------------------------------------------
    # Disclaimer
    # ------------------------------------------------------------------
    story += [
        Spacer(1, 5 * mm),
        Paragraph(
            "<b>Disclaimer.</b> This report was produced automatically by the "
            "NeuroScan software (University of Ibadan) for research and "
            "educational purposes. It is not a diagnosis and must not replace "
            "review by a qualified radiologist or physician.",
            S["small"],
        ),
    ]

    doc.build(story, canvasmaker=_footer_canvas(report_ref))
    buffer.seek(0)
    return buffer
