from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# SimpliScribe cohesive clinical teal design system
# ---------------------------------------------------------------------------
TEAL = colors.HexColor("#0f766e")
TEAL_DEEP = colors.HexColor("#115e59")
TEAL_TINT = colors.HexColor("#f0fdfa")
TEAL_SOFT = colors.HexColor("#ccfbf1")
TEAL_BORDER = colors.HexColor("#99f6e4")

INK = colors.HexColor("#0f172a")
SLATE_700 = colors.HexColor("#334155")
MUTED = colors.HexColor("#475569")
MUTED_LIGHT = colors.HexColor("#94a3b8")
SURFACE = colors.HexColor("#f8fafc")
BORDER = colors.HexColor("#cbd5e1")
BORDER_LIGHT = colors.HexColor("#e2e8f0")

AMBER_TEXT = colors.HexColor("#92400e")
AMBER_ACCENT = colors.HexColor("#b45309")
AMBER_BG = colors.HexColor("#fffbeb")
AMBER_BORDER = colors.HexColor("#fcd34d")

ROSE_TEXT = colors.HexColor("#9f1239")
ROSE_ACCENT = colors.HexColor("#be123c")
ROSE_BG = colors.HexColor("#fff1f2")
ROSE_BORDER = colors.HexColor("#fda4af")

MARGIN_X = 14 * mm
TOP_MARGIN = 21 * mm
BOTTOM_MARGIN = 17 * mm
CONTENT_W = A4[0] - 2 * MARGIN_X  # exact 182 mm
FRAME_H = A4[1] - TOP_MARGIN - BOTTOM_MARGIN

_UNICODE_REPLACEMENTS: dict[str, str] = {
    "\u20b9": "Rs. ",  # ₹ Indian Rupee sign (not in WinAnsi / Helvetica)
    "\u2713": "[ok]",  # ✓
    "\u2714": "[ok]",  # ✔
    "\u2717": "[x]",  # ✗
    "\u2718": "[x]",  # ✘
    "\u2192": "->",  # →
    "\u2190": "<-",  # ←
    "\u2194": "<->",  # ↔
    "\u2265": ">=",  # ≥
    "\u2264": "<=",  # ≤
    "\u2260": "!=",  # ≠
    "\u2212": "-",  # minus sign
    "\u2010": "-",  # hyphen
    "\u2011": "-",  # non-breaking hyphen
    "\u2012": "-",  # figure dash
    "\u26a0": "[!]",  # ⚠
    "\ufe0f": "",  # variation selector
    "\u2139": "[i]",  # ℹ
    "\u25cf": "*",  # ●
    "\u25e6": "-",  # ◦
    "\u25aa": "-",  # ▪
    "\u25b8": ">",  # ▸
    "\u00a0": " ",  # NBSP
    "\u200b": "",  # ZWSP
    "\u200c": "",  # ZWNJ
    "\u200d": "",  # ZWJ
    "\ufeff": "",  # BOM
}


def _sanitize_pdf_text(text: str) -> str:
    """Normalize text so built-in Type1 WinAnsi fonts never emit tofu glyphs."""
    if not text:
        return ""
    for src, dst in _UNICODE_REPLACEMENTS.items():
        if src in text:
            text = text.replace(src, dst)
    # Strip control characters except newline/tab; preserve cp1252-safe chars (—, –, ½, ¼, ¾, •, etc.)
    cleaned: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch in "\n\r\t":
            cleaned.append(ch)
        elif code < 32:
            continue
        else:
            try:
                ch.encode("cp1252")
                cleaned.append(ch)
            except UnicodeEncodeError:
                cleaned.append("?")
    return "".join(cleaned)


def safe_text(value: Any, fallback: str = "Not available") -> str:
    if value is None:
        return fallback
    text = _sanitize_pdf_text(str(value)).strip()
    return text if text else fallback


def safe_list(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return [safe_text(item, "") for item in values if safe_text(item, "")]


def display_status(value: Any) -> str:
    return safe_text(value, "needs_review").replace("_", " ").strip().title()


def display_timestamp(value: Any) -> str:
    text = safe_text(value, "Not available")
    if text == "Not available":
        return text
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return (
            parsed.strftime("%d %b %Y, %H:%M UTC")
            if parsed.tzinfo
            else parsed.strftime("%d %b %Y, %H:%M")
        )
    except ValueError:
        return text


def paragraph(text: Any, style: ParagraphStyle) -> Paragraph:
    escaped = (
        safe_text(text, "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )
    return Paragraph(escaped, style)


def _format_number(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else f"{value:g}"
    text = safe_text(value, "")
    if not text:
        return ""
    try:
        num = float(text)
    except ValueError:
        return text
    return str(int(num)) if num.is_integer() else f"{num:g}"


def _format_slot_value(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return safe_text(value, "—")
    if num <= 0:
        return "—"
    frac_map = {0.25: "¼", 0.5: "½", 0.75: "¾", 1.5: "1½", 2.5: "2½"}
    for target, label in frac_map.items():
        if abs(num - target) < 1e-6:
            return label
    return _format_number(num)


def _format_units_label(total_units: Any) -> str | None:
    if isinstance(total_units, bool) or total_units is None:
        return None
    try:
        num = float(total_units)
    except (TypeError, ValueError):
        cleaned = safe_text(total_units, "")
        return f"{cleaned} units" if cleaned else None
    formatted = _format_number(num)
    unit_word = "unit" if abs(num - 1.0) < 1e-6 else "units"
    return f"{formatted} {unit_word}"


def _format_ocr_confidence(pipeline: dict[str, Any], analysis: dict[str, Any]) -> str:
    raw_conf = pipeline.get("ocr_confidence")
    if raw_conf is None:
        raw_conf = analysis.get("ocr_confidence")
    if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool):
        val = float(raw_conf)
        pct = val * 100.0 if 0.0 <= val <= 1.0 else val
        return f"{pct:.0f}%"
    return "Not reported"


def _format_timing_and_duration(med: dict[str, Any], sig: dict[str, Any] | None) -> tuple[str, str]:
    if sig:
        meal_text = safe_text(sig.get("timing_label"), "")
        if not meal_text:
            rel = sig.get("meal_relation")
            if rel == "after_food":
                meal_text = "After food"
            elif rel == "before_food":
                meal_text = "Before food"
            else:
                meal_text = "Any time"
        if sig.get("is_sos"):
            if meal_text.upper() == "SOS" or meal_text.lower() == "as needed":
                meal_text = "As needed (SOS)"
            elif "sos" not in meal_text.lower():
                rel = sig.get("meal_relation")
                if rel in {"after_food", "before_food"}:
                    meal_text = f"{meal_text}, SOS"
                else:
                    meal_text = "As needed (SOS)"
        dur_base = safe_text(med.get("duration"), "N/A")
        units_label = _format_units_label(sig.get("total_units"))
        if units_label is not None:
            if dur_base == "N/A" and sig.get("is_stat"):
                dur_cell = f"STAT ({units_label})"
            elif dur_base == "N/A":
                dur_cell = units_label
            else:
                dur_cell = f"{dur_base} ({units_label})"
        elif sig.get("is_sos"):
            dur_cell = f"{dur_base} (SOS)" if dur_base != "N/A" else "As needed"
        else:
            dur_cell = dur_base
        return meal_text, dur_cell
    freq = safe_text(med.get("frequency"), "—")
    dur = safe_text(med.get("duration"), "N/A")
    return freq, dur


class _BrandMark(Flowable):
    """Exact square rounded teal brand mark with centered bold 'S'."""

    def __init__(self, size: float = 12 * mm, bg: colors.Color = TEAL, fg: colors.Color = colors.white):
        super().__init__()
        self.size = size
        self.width = size
        self.height = size
        self.bg = bg
        self.fg = fg

    def draw(self) -> None:
        c = self.canv
        c.saveState()
        radius = self.size * 0.22
        c.setFillColor(self.bg)
        c.roundRect(0, 0, self.size, self.size, radius, fill=1, stroke=0)
        c.setFillColor(self.fg)
        font_size = self.size * 0.62
        c.setFont("Helvetica-Bold", font_size)
        c.drawCentredString(self.size / 2.0, (self.size - font_size * 0.72) / 2.0, "S")
        c.restoreState()


class _NumberedCanvas(pdfcanvas.Canvas):
    """Two-pass canvas rendering aligned header/footer chrome with 'Page X of Y'."""

    def __init__(
        self,
        *args,
        app_name: str = "SimpliScribe",
        header_tag: str = "",
        footer_text: str = "",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._app_name = app_name
        self._header_tag = header_tag
        self._footer_text = footer_text

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int) -> None:
        self.saveState()
        page_w, page_h = A4
        left = MARGIN_X
        right = page_w - MARGIN_X

        # Header brand mark + name + optional right-side tag
        top_y = page_h - 12.2 * mm
        mark_size = 6.2 * mm
        self.setFillColor(TEAL)
        self.roundRect(left, top_y - 1.2 * mm, mark_size, mark_size, 1.3 * mm, fill=1, stroke=0)
        self.setFillColor(colors.white)
        self.setFont("Helvetica-Bold", 8.2)
        self.drawCentredString(left + mark_size / 2.0, top_y + 0.85 * mm, "S")

        self.setFillColor(INK)
        self.setFont("Helvetica-Bold", 9.4)
        self.drawString(left + mark_size + 2.6 * mm, top_y + 0.85 * mm, _sanitize_pdf_text(self._app_name))

        if self._header_tag:
            self.setFillColor(MUTED)
            self.setFont("Helvetica", 7.2)
            self.drawRightString(right, top_y + 1.0 * mm, _sanitize_pdf_text(self._header_tag))

        self.setStrokeColor(BORDER)
        self.setLineWidth(0.55)
        self.line(left, page_h - 15.8 * mm, right, page_h - 15.8 * mm)

        # Footer hairline + mode-aware label + Page X of Y
        self.setStrokeColor(BORDER)
        self.setLineWidth(0.55)
        self.line(left, 13.0 * mm, right, 13.0 * mm)
        self.setFont("Helvetica", 7.2)
        self.setFillColor(MUTED)
        self.drawString(left, 8.6 * mm, _sanitize_pdf_text(self._footer_text))
        self.drawRightString(right, 8.6 * mm, f"Page {self._pageNumber} of {total_pages}")
        self.restoreState()


def _create_document(buffer: BytesIO, title: str) -> BaseDocTemplate:
    """Create an A4 doc template whose Frame has zero padding so all content spans exactly 182 mm."""
    doc = BaseDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=TOP_MARGIN,
        bottomMargin=BOTTOM_MARGIN,
        title=_sanitize_pdf_text(title),
    )
    frame = Frame(
        MARGIN_X,
        BOTTOM_MARGIN,
        CONTENT_W,
        FRAME_H,
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
        id="main",
    )
    doc.addPageTemplates([PageTemplate(id="page", frames=[frame])])
    return doc


def _build_callout_box(
    content: Paragraph | list[Any],
    *,
    width: float = CONTENT_W,
    bg: colors.Color = TEAL_TINT,
    border: colors.Color = TEAL_BORDER,
    accent_bar: colors.Color | None = None,
    pad_x: float = 9,
    pad_y: float = 6,
) -> Table:
    cell = content if isinstance(content, list) else [content]
    tbl = Table([[cell]], colWidths=[width], hAlign="LEFT")
    cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("BOX", (0, 0), (-1, -1), 0.6, border),
        ("LEFTPADDING", (0, 0), (-1, -1), pad_x + (2.5 if accent_bar is not None else 0)),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad_x),
        ("TOPPADDING", (0, 0), (-1, -1), pad_y),
        ("BOTTOMPADDING", (0, 0), (-1, -1), pad_y),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]
    if accent_bar is not None:
        cmds.append(("LINEBEFORE", (0, 0), (0, -1), 2.8, accent_bar))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def _build_brand_banner(
    *,
    kicker: str,
    title: str,
    subtitle: str,
    badge_text: str | None = None,
    styles: dict[str, ParagraphStyle],
) -> Table:
    """Clean single-row banner spanning exact 182 mm with no nested overflowing tables."""
    text_items: list[Any] = [
        paragraph(kicker, styles["kicker"]),
        paragraph(title, styles["hero"]),
        paragraph(subtitle, styles["subheading"]),
    ]
    if badge_text:
        col_widths = [16 * mm, 122 * mm, 44 * mm]
        badge = Table(
            [[paragraph(badge_text, styles["badge"])]],
            colWidths=[40 * mm],
            hAlign="RIGHT",
        )
        badge.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), TEAL),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("ROUNDEDCORNERS", [4, 4, 4, 4]),
                ]
            )
        )
        row = [[_BrandMark(12 * mm, bg=TEAL, fg=colors.white), text_items, badge]]
    else:
        col_widths = [16 * mm, CONTENT_W - 16 * mm]
        row = [[_BrandMark(12 * mm, bg=TEAL, fg=colors.white), text_items]]

    banner = Table(row, colWidths=col_widths, hAlign="LEFT")
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), TEAL_TINT),
                ("BOX", (0, 0), (-1, -1), 0.7, TEAL_BORDER),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, TEAL),
                ("LEFTPADDING", (0, 0), (0, 0), 8),
                ("RIGHTPADDING", (0, 0), (0, 0), 4),
                ("LEFTPADDING", (1, 0), (1, 0), 6),
                ("RIGHTPADDING", (1, 0), (-1, 0), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("VALIGN", (-1, 0), (-1, 0), "MIDDLE"),
                ("ALIGN", (0, 0), (0, 0), "CENTER"),
            ]
        )
    )
    return banner


def build_detail_table(
    rows: list[list[Any]],
    col_widths: list[float],
    background: str = "#ffffff",
    *,
    pad_x: float = 7,
    pad_y: float = 4.5,
    border_color: colors.Color = BORDER,
    grid_color: colors.Color = BORDER_LIGHT,
    valign: str = "TOP",
) -> Table:
    table = Table(rows, colWidths=col_widths, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(background)),
                ("BOX", (0, 0), (-1, -1), 0.55, border_color),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, grid_color),
                ("VALIGN", (0, 0), (-1, -1), valign),
                ("LEFTPADDING", (0, 0), (-1, -1), pad_x),
                ("RIGHTPADDING", (0, 0), (-1, -1), pad_x),
                ("TOPPADDING", (0, 0), (-1, -1), pad_y),
                ("BOTTOMPADDING", (0, 0), (-1, -1), pad_y),
            ]
        )
    )
    return table


def _safe_keep_together(items: list[Any], max_w: float = CONTENT_W, max_h: float = FRAME_H) -> Any:
    """Wrap items in KeepTogether only if their summed height fits inside one frame height."""
    total_h = 0.0
    for item in items:
        try:
            _w, height = item.wrap(max_w, max_h)
            total_h += float(height)
        except Exception:
            return KeepTogether(items)
        if total_h > max_h - 4:
            return items
    return KeepTogether(items)


def _make_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    body = ParagraphStyle(
        "SSBody",
        parent=base["BodyText"],
        fontName="Helvetica",
        fontSize=8.8,
        leading=11.8,
        textColor=SLATE_700,
        alignment=TA_LEFT,
        spaceBefore=0,
        spaceAfter=0,
    )
    return {
        "body": body,
        "body_sm": ParagraphStyle(
            "SSBodySm",
            parent=body,
            fontSize=8.0,
            leading=10.5,
        ),
        "body_bold": ParagraphStyle(
            "SSBodyBold",
            parent=body,
            fontName="Helvetica-Bold",
            textColor=INK,
        ),
        "hero": ParagraphStyle(
            "SSHero",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=17.5,
            leading=21,
            textColor=INK,
            alignment=TA_LEFT,
            spaceBefore=1,
            spaceAfter=2,
        ),
        "kicker": ParagraphStyle(
            "SSKicker",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=7.4,
            leading=9.2,
            textColor=TEAL,
        ),
        "badge": ParagraphStyle(
            "SSBadge",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=7.0,
            leading=9.0,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
        "title": ParagraphStyle(
            "SSTitle",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=15.5,
            textColor=INK,
            spaceBefore=1,
            spaceAfter=2,
        ),
        "med_title": ParagraphStyle(
            "SSMedTitle",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.2,
            leading=13.5,
            textColor=INK,
            spaceBefore=0,
            spaceAfter=0,
        ),
        "med_subtitle": ParagraphStyle(
            "SSMedSubtitle",
            parent=body,
            fontSize=8.1,
            leading=10.2,
            textColor=MUTED,
            spaceBefore=1,
            spaceAfter=0,
        ),
        "heading": ParagraphStyle(
            "SSHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13,
            textColor=TEAL_DEEP,
            spaceBefore=0,
            spaceAfter=3,
        ),
        "subheading": ParagraphStyle(
            "SSSubheading",
            parent=body,
            fontSize=8.6,
            leading=11.2,
            textColor=MUTED,
        ),
        "meta": ParagraphStyle(
            "SSMeta",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=7.0,
            leading=9.0,
            textColor=MUTED,
            textTransform="uppercase",
        ),
        "chip": ParagraphStyle(
            "SSChip",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=7.6,
            leading=9.5,
            textColor=TEAL_DEEP,
        ),
        "chip_warn": ParagraphStyle(
            "SSChipWarn",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=7.4,
            leading=9.2,
            textColor=AMBER_ACCENT,
            alignment=TA_RIGHT,
        ),
        "chip_ok": ParagraphStyle(
            "SSChipOk",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=7.4,
            leading=9.2,
            textColor=TEAL_DEEP,
            alignment=TA_RIGHT,
        ),
        "note": ParagraphStyle(
            "SSNote",
            parent=body,
            fontSize=8.4,
            leading=11.2,
            textColor=TEAL_DEEP,
        ),
        "warning": ParagraphStyle(
            "SSWarning",
            parent=body,
            fontSize=8.2,
            leading=10.9,
            textColor=AMBER_TEXT,
        ),
        "danger": ParagraphStyle(
            "SSDanger",
            parent=body,
            fontSize=8.2,
            leading=10.9,
            textColor=ROSE_TEXT,
        ),
        "direction": ParagraphStyle(
            "SSDirection",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=9.8,
            leading=12.6,
            textColor=INK,
        ),
        "ocr": ParagraphStyle(
            "SSOCR",
            parent=body,
            fontName="Courier",
            fontSize=7.9,
            leading=11.0,
            textColor=INK,
        ),
        "sched_hdr": ParagraphStyle(
            "SSSchedHdr",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=7.1,
            leading=9.0,
            textColor=colors.white,
            alignment=TA_LEFT,
        ),
        "sched_hdr_c": ParagraphStyle(
            "SSSchedHdrC",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=7.1,
            leading=9.0,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
        "sched_cell": ParagraphStyle(
            "SSSchedCell",
            parent=body,
            fontSize=7.8,
            leading=10.0,
            textColor=INK,
            alignment=TA_LEFT,
        ),
        "sched_cell_muted": ParagraphStyle(
            "SSSchedCellMuted",
            parent=body,
            fontSize=7.4,
            leading=9.5,
            textColor=MUTED,
            alignment=TA_LEFT,
        ),
        "sched_slot_on": ParagraphStyle(
            "SSSchedSlotOn",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=8.6,
            leading=10.5,
            textColor=TEAL_DEEP,
            alignment=TA_CENTER,
        ),
        "sched_slot_off": ParagraphStyle(
            "SSSchedSlotOff",
            parent=body,
            fontSize=8.4,
            leading=10.5,
            textColor=MUTED_LIGHT,
            alignment=TA_CENTER,
        ),
        "right": ParagraphStyle(
            "SSRight",
            parent=body,
            alignment=TA_RIGHT,
        ),
    }


def _collect_duplicate_warnings(analysis: dict[str, Any], pipeline: dict[str, Any]) -> list[dict[str, Any]]:
    raw = pipeline.get("duplicate_salt_warnings")
    if not isinstance(raw, list) or not raw:
        raw = analysis.get("duplicate_salt_warnings")
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict)]


def _format_duplicate_warning_text(duplicate_warnings: list[dict[str, Any]]) -> str:
    lines = ["Duplicate active ingredient detected — verify with pharmacist/clinician."]
    for dup in duplicate_warnings:
        meds_text = ", ".join(
            f"{safe_text(item.get('name'), 'Unknown')} ({safe_text(item.get('strength'), 'N/A')})"
            for item in (dup.get("medications") or [])
            if isinstance(item, dict)
        )
        cum = dup.get("cumulative_strength_mg")
        cum_text = f" | combined single-dose total {_format_number(cum)} mg" if cum is not None else ""
        lines.append(f"• {safe_text(dup.get('display_salt'), 'Shared ingredient')}: {meds_text}{cum_text}")
    return "\n".join(lines)


def _format_lasa_message(med: dict[str, Any]) -> str:
    neighbors = med.get("lasa_neighbors") if isinstance(med.get("lasa_neighbors"), list) else []
    neighbor_text = ", ".join(
        f"{safe_text(item.get('name'), '')} ({safe_text(item.get('composition'), '')})"
        if safe_text(item.get("composition"), "")
        else safe_text(item.get("name"), "")
        for item in neighbors[:2]
        if isinstance(item, dict) and safe_text(item.get("name"), "")
    )
    if neighbor_text:
        return f"Look-alike/sound-alike (LASA) risk: verify against {neighbor_text}."
    return "Look-alike/sound-alike (LASA) risk: verify spelling and active ingredient against the original prescription."


def _build_review_schedule_section(medications: list[dict[str, Any]], styles: dict[str, ParagraphStyle]) -> KeepTogether:
    col_widths = [42 * mm, 18 * mm, 16 * mm, 18 * mm, 16 * mm, 14 * mm, 26 * mm, 32 * mm]  # sum = 182 mm
    schedule_rows: list[list[Paragraph]] = [
        [
            paragraph("Medicine", styles["sched_hdr"]),
            paragraph("Strength", styles["sched_hdr"]),
            paragraph("Morning", styles["sched_hdr_c"]),
            paragraph("Afternoon", styles["sched_hdr_c"]),
            paragraph("Evening", styles["sched_hdr_c"]),
            paragraph("Night", styles["sched_hdr_c"]),
            paragraph("Timing", styles["sched_hdr"]),
            paragraph("Duration & Total Units", styles["sched_hdr"]),
        ]
    ]
    cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.35, BORDER_LIGHT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]
    for row_idx, med in enumerate(medications, start=1):
        sig = med.get("sig") if isinstance(med.get("sig"), dict) else None
        if row_idx % 2 == 0:
            cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), SURFACE))
        slot_cells: list[Paragraph] = []
        for col_idx, slot_key in enumerate(("morning", "afternoon", "evening", "night"), start=2):
            val = sig.get(slot_key) if sig else None
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                slot_cells.append(paragraph(_format_slot_value(val), styles["sched_slot_on"]))
                cmds.append(("BACKGROUND", (col_idx, row_idx), (col_idx, row_idx), TEAL_SOFT))
            else:
                slot_cells.append(paragraph("—", styles["sched_slot_off"]))

        timing_text, dur_cell = _format_timing_and_duration(med, sig)
        schedule_rows.append(
            [
                paragraph(safe_text(med.get("name"), "Unknown"), styles["sched_cell"]),
                paragraph(safe_text(med.get("dosage"), "N/A"), styles["sched_cell"]),
                *slot_cells,
                paragraph(timing_text, styles["sched_cell"]),
                paragraph(dur_cell, styles["sched_cell"]),
            ]
        )

    table = Table(schedule_rows, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle(cmds))
    return KeepTogether(
        [
            paragraph("Daily Dosing Schedule (Verify Before Use)", styles["heading"]),
            table,
        ]
    )


def _build_patient_schedule_section(medications: list[dict[str, Any]], styles: dict[str, ParagraphStyle]) -> KeepTogether:
    col_widths = [54 * mm, 16 * mm, 19 * mm, 16 * mm, 15 * mm, 30 * mm, 32 * mm]  # sum = 182 mm
    schedule_rows: list[list[Any]] = [
        [
            paragraph("Medicine", styles["sched_hdr"]),
            paragraph("Morning", styles["sched_hdr_c"]),
            paragraph("Afternoon", styles["sched_hdr_c"]),
            paragraph("Evening", styles["sched_hdr_c"]),
            paragraph("Night", styles["sched_hdr_c"]),
            paragraph("Timing", styles["sched_hdr"]),
            paragraph("Duration / Total", styles["sched_hdr"]),
        ]
    ]
    cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.35, BORDER_LIGHT),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, 0), 6),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
    ]
    med_name_style = ParagraphStyle(
        "SSPatMedName",
        parent=styles["sched_cell"],
        fontName="Helvetica-Bold",
        fontSize=9.2,
        leading=11.4,
        textColor=INK,
    )
    med_meta_style = ParagraphStyle(
        "SSPatMedMeta",
        parent=styles["sched_cell_muted"],
        fontSize=7.4,
        leading=9.6,
        textColor=MUTED,
        spaceBefore=1.2,
    )
    pat_slot_on = ParagraphStyle(
        "SSPatSlotOn",
        parent=styles["sched_slot_on"],
        fontSize=10.5,
        leading=12.5,
    )
    pat_slot_off = ParagraphStyle(
        "SSPatSlotOff",
        parent=styles["sched_slot_off"],
        fontSize=9.5,
        leading=12,
    )

    for row_idx, med in enumerate(medications, start=1):
        sig = med.get("sig") if isinstance(med.get("sig"), dict) else None
        if row_idx % 2 == 0:
            cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), SURFACE))

        name = safe_text(med.get("name"), "Unknown medication")
        dose = safe_text(med.get("dosage"), "")
        med_type = safe_text(med.get("type"), "")
        meta_bits = [b for b in (dose if dose != "N/A" else "", med_type) if b]
        name_line = f"{name} — {' • '.join(meta_bits)}" if meta_bits else name

        med_cell_items: list[Any] = [paragraph(name_line, med_name_style)]
        human_sched = safe_text(sig.get("human_schedule"), "") if sig else ""
        if human_sched:
            med_cell_items.append(paragraph(human_sched, med_meta_style))
        else:
            freq = safe_text(med.get("frequency"), "")
            dur = safe_text(med.get("duration"), "")
            fallback_parts = [p for p in (freq, f"for {dur}" if dur and dur != "N/A" else "") if p]
            if fallback_parts:
                med_cell_items.append(paragraph(" ".join(fallback_parts), med_meta_style))
        if med.get("patient_entered"):
            med_cell_items.append(
                paragraph("Patient-entered — confirm with your pharmacist.", ParagraphStyle(
                    "SSPatEntered",
                    parent=med_meta_style,
                    fontName="Helvetica-Bold",
                    textColor=AMBER_ACCENT,
                ))
            )

        slot_cells: list[Paragraph] = []
        for col_idx, slot_key in enumerate(("morning", "afternoon", "evening", "night"), start=1):
            val = sig.get(slot_key) if sig else None
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                slot_cells.append(paragraph(_format_slot_value(val), pat_slot_on))
                cmds.append(("BACKGROUND", (col_idx, row_idx), (col_idx, row_idx), TEAL_SOFT))
            else:
                slot_cells.append(paragraph("—", pat_slot_off))

        timing_text, dur_cell = _format_timing_and_duration(med, sig)
        schedule_rows.append(
            [
                med_cell_items,
                *slot_cells,
                paragraph(timing_text, styles["sched_cell"]),
                paragraph(dur_cell, styles["sched_cell"]),
            ]
        )

    table = Table(schedule_rows, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle(cmds))
    return KeepTogether(
        [
            paragraph("Your Daily Medication Schedule", styles["heading"]),
            Spacer(1, 1.5 * mm),
            table,
        ]
    )


def build_patient_schedule_pdf(analysis: dict[str, Any], app_name: str = "SimpliScribe") -> bytes:
    """Build a calm, spacious, patient-ready medication schedule PDF.

    Strictly excludes internal OCR/debug/provider/consensus/withheld-VLM/dataset clutter.
    """
    buffer = BytesIO()
    doc = _create_document(buffer, f"{app_name} Patient Medication Schedule")
    styles = _make_styles()

    medications = analysis.get("medications") if isinstance(analysis.get("medications"), list) else []
    pipeline = analysis.get("pipeline") if isinstance(analysis.get("pipeline"), dict) else {}

    patient_name = safe_text(analysis.get("patient_name"))
    doctor_name = safe_text(analysis.get("doctor_name"))
    prescription_date = safe_text(analysis.get("date"))
    confirmed_at = display_timestamp(analysis.get("reviewed_at") or analysis.get("created_at"))

    story: list[Any] = []
    story.append(
        _build_brand_banner(
            kicker="PATIENT HANDOUT",
            title="PATIENT MEDICATION SCHEDULE",
            subtitle="Clear daily dosing guide prepared from your reviewed prescription.",
            badge_text="REVIEWED & CONFIRMED",
            styles=styles,
        )
    )
    story.append(Spacer(1, 4 * mm))

    identity_table = build_detail_table(
        [
            [
                paragraph("Patient", styles["meta"]),
                paragraph(patient_name, styles["body_bold"]),
                paragraph("Prescriber", styles["meta"]),
                paragraph(doctor_name, styles["body"]),
            ],
            [
                paragraph("Prescription date", styles["meta"]),
                paragraph(prescription_date, styles["body"]),
                paragraph("Confirmed", styles["meta"]),
                paragraph(confirmed_at, styles["body"]),
            ],
        ],
        col_widths=[34 * mm, 57 * mm, 28 * mm, 63 * mm],  # sum = 182 mm
        background="#f8fafc",
        pad_x=7,
        pad_y=5.5,
        valign="MIDDLE",
    )
    story.append(identity_table)
    story.append(Spacer(1, 3.5 * mm))

    story.append(
        _build_callout_box(
            paragraph(
                "Follow your doctor's instructions. Contact your doctor or pharmacist before changing any dose.",
                styles["note"],
            ),
            bg=TEAL_TINT,
            border=TEAL_BORDER,
            accent_bar=TEAL,
            pad_y=5.5,
        )
    )
    story.append(Spacer(1, 3.5 * mm))

    # Active clinical alerts ONLY if present
    duplicate_warnings = _collect_duplicate_warnings(analysis, pipeline)
    if duplicate_warnings:
        story.append(
            _build_callout_box(
                paragraph(_format_duplicate_warning_text(duplicate_warnings), styles["danger"]),
                bg=ROSE_BG,
                border=ROSE_BORDER,
                accent_bar=ROSE_ACCENT,
                pad_y=5.5,
            )
        )
        story.append(Spacer(1, 2.5 * mm))

    med_alerts: list[tuple[str, bool]] = []
    for med in medications:
        if not isinstance(med, dict):
            continue
        med_name = safe_text(med.get("name"), "Medication")
        if med.get("patient_entered"):
            med_alerts.append(
                (
                    f"{med_name}: Patient-entered line. A pharmacist must verify it against the original prescription.",
                    False,
                )
            )
        if med.get("lasa_risk"):
            med_alerts.append((f"{med_name}: {_format_lasa_message(med)}", True))
        for flag in safe_list(med.get("dosing_flags")):
            med_alerts.append((f"{med_name}: Dosing check: {flag}", False))

    if med_alerts:
        alert_items: list[Any] = [
            paragraph("Safety notes to check with your pharmacist", ParagraphStyle(
                "SSPatAlertTitle",
                parent=styles["body_bold"],
                fontSize=8.4,
                leading=10.8,
                textColor=AMBER_TEXT,
                spaceAfter=2,
            ))
        ]
        for msg, _is_lasa in med_alerts:
            alert_items.append(paragraph(f"• {msg}", styles["warning"]))
        story.append(
            _build_callout_box(
                alert_items,
                bg=AMBER_BG,
                border=AMBER_BORDER,
                accent_bar=AMBER_ACCENT,
                pad_y=5.5,
            )
        )
        story.append(Spacer(1, 3.5 * mm))

    if medications:
        story.append(_build_patient_schedule_section(medications, styles))
    else:
        story.append(
            _build_callout_box(
                paragraph(
                    "No medications are listed on this schedule. Please check with your doctor or pharmacist.",
                    styles["warning"],
                ),
                bg=AMBER_BG,
                border=AMBER_BORDER,
                accent_bar=AMBER_ACCENT,
            )
        )

    story.append(Spacer(1, 6 * mm))

    # Patient-friendly Important Reminders box
    reminder_title = ParagraphStyle(
        "SSReminderTitle",
        parent=styles["heading"],
        fontSize=9.5,
        leading=12,
        textColor=TEAL_DEEP,
        spaceBefore=0,
        spaceAfter=3,
    )
    reminder_item = ParagraphStyle(
        "SSReminderItem",
        parent=styles["body_sm"],
        fontSize=8.2,
        leading=11.4,
        textColor=SLATE_700,
    )
    reminders_block = _build_callout_box(
        [
            paragraph("Important Reminders", reminder_title),
            paragraph("• Take each dose at roughly the same time every day and follow the meal timing shown above.", reminder_item),
            paragraph("• Finish the full prescribed course (especially antibiotics), even if you start feeling better.", reminder_item),
            paragraph("• Store medicines in a cool, dry place out of reach of children and away from direct sunlight.", reminder_item),
            paragraph("• Do not double up on a missed dose or share prescribed medicines without asking your pharmacist.", reminder_item),
            paragraph("• Seek immediate medical help if you experience a rash, swelling, trouble breathing, or severe side effects.", reminder_item),
        ],
        bg=SURFACE,
        border=BORDER,
        accent_bar=TEAL,
        pad_y=7,
    )
    story.append(KeepTogether([reminders_block]))

    footer_text = "Patient Medication Schedule • Confirmed by human reviewer"
    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: _NumberedCanvas(
            *args,
            app_name=app_name,
            header_tag="Patient Medication Schedule",
            footer_text=footer_text,
            **kwargs,
        ),
    )
    return buffer.getvalue()


def build_pdf_report(
    analysis: dict[str, Any],
    app_name: str = "SimpliScribe",
    mode: str = "review",
) -> bytes:
    """Build either the full clinical review report (`mode='review'`) or patient schedule (`mode='patient'`)."""
    if mode == "patient":
        return build_patient_schedule_pdf(analysis, app_name=app_name)

    buffer = BytesIO()
    doc = _create_document(buffer, f"{app_name} Prescription Report")
    styles = _make_styles()

    medications = analysis.get("medications") if isinstance(analysis.get("medications"), list) else []
    dataset_names = sorted({name for med in medications if isinstance(med, dict) for name in safe_list(med.get("source_datasets"))})
    file_name = safe_text(analysis.get("filename"), "Prescription Upload")
    report_id = safe_text(analysis.get("id") or analysis.get("analysis_id"))
    created_at = display_timestamp(analysis.get("created_at"))
    raw_text = safe_text(analysis.get("raw_text"), "No OCR text captured.")
    patient_name = safe_text(analysis.get("patient_name"))
    doctor_name = safe_text(analysis.get("doctor_name"))
    prescription_date = safe_text(analysis.get("date"))
    pipeline = analysis.get("pipeline") if isinstance(analysis.get("pipeline"), dict) else {}
    confidence_text = _format_ocr_confidence(pipeline, analysis)
    review_versions = analysis.get("review_versions") if isinstance(analysis.get("review_versions"), list) else []

    story: list[Any] = []
    story.append(
        _build_brand_banner(
            kicker="PRESCRIPTION REVIEW BRIEF",
            title="Prescription Analysis Report",
            subtitle="Structured from OCR for review. Confirm every medication detail against the original prescription before use.",
            styles=styles,
        )
    )
    story.append(Spacer(1, 3 * mm))

    identity_table = build_detail_table(
        [
            [
                paragraph("Patient", styles["meta"]),
                paragraph(patient_name, styles["body"]),
                paragraph("Prescriber", styles["meta"]),
                paragraph(doctor_name, styles["body"]),
            ],
            [
                paragraph("Prescription date", styles["meta"]),
                paragraph(prescription_date, styles["body"]),
                paragraph("Analysed", styles["meta"]),
                paragraph(created_at, styles["body"]),
            ],
            [
                paragraph("Document", styles["meta"]),
                paragraph(file_name, styles["body"]),
                paragraph("OCR confidence", styles["meta"]),
                paragraph(confidence_text, styles["body"]),
            ],
        ],
        col_widths=[34 * mm, 57 * mm, 28 * mm, 63 * mm],  # sum = 182 mm
        background="#f8fafc",
        pad_x=6,
        pad_y=3.5,
        valign="MIDDLE",
    )
    story.append(identity_table)
    story.append(Spacer(1, 2.5 * mm))

    story.append(
        _build_callout_box(
            paragraph(
                "This report is a review aid. Dosage, duration, and medication names should be validated with clinician or pharmacist guidance before any medicine is taken.",
                styles["note"],
            ),
            bg=TEAL_TINT,
            border=TEAL_BORDER,
            accent_bar=TEAL,
            pad_y=4.5,
        )
    )

    duplicate_warnings = _collect_duplicate_warnings(analysis, pipeline)
    if duplicate_warnings:
        story.append(Spacer(1, 2.5 * mm))
        story.append(
            _build_callout_box(
                paragraph(_format_duplicate_warning_text(duplicate_warnings), styles["danger"]),
                bg=ROSE_BG,
                border=ROSE_BORDER,
                accent_bar=ROSE_ACCENT,
                pad_y=4.5,
            )
        )

    story.append(Spacer(1, 3 * mm))
    if medications:
        story.append(_build_review_schedule_section(medications, styles))
        story.append(Spacer(1, 3.5 * mm))

    story.append(paragraph(f"Medication summary ({len(medications)})", styles["title"]))
    story.append(
        paragraph(
            "Read each direction beside the original prescription. Amber review boxes identify fields that need extra attention.",
            styles["subheading"],
        )
    )
    story.append(Spacer(1, 2.5 * mm))

    if not medications:
        story.append(
            build_detail_table(
                [
                    [
                        paragraph("NO MEDICATIONS STRUCTURED", styles["chip"]),
                        paragraph(
                            "OCR text was captured, but no medicine line could be safely structured.\nReview the original prescription and retry with a clearer scan.",
                            styles["body"],
                        ),
                    ]
                ],
                col_widths=[48 * mm, 134 * mm],  # sum = 182 mm
                background="#fffbeb",
                border_color=AMBER_BORDER,
                grid_color=AMBER_BORDER,
                pad_y=6,
                valign="MIDDLE",
            )
        )
        story.append(Spacer(1, 3 * mm))

    for index, med in enumerate(medications, start=1):
        if not isinstance(med, dict):
            continue
        medication_name = safe_text(med.get("name"), "Unknown medication")
        dosing_flags = safe_list(med.get("dosing_flags"))
        dosing_flag_set = set(dosing_flags)
        review_reasons = [reason for reason in safe_list(med.get("review_reasons")) if reason not in dosing_flag_set]
        requires_review = bool(med.get("requires_review")) or bool(review_reasons) or bool(dosing_flags)
        sig = med.get("sig") if isinstance(med.get("sig"), dict) else None
        direction = " | ".join(
            [
                safe_text(med.get("dosage"), "Dose not captured"),
                safe_text(med.get("frequency"), "Frequency not captured"),
                safe_text(med.get("duration"), "Duration not captured"),
            ]
        )

        # Tight, balanced card header without asymmetric spaceAfter below name
        med_header = Table(
            [
                [
                    paragraph(f"{index:02d}", styles["chip"]),
                    [
                        paragraph(medication_name, styles["med_title"]),
                        paragraph(
                            f"{safe_text(med.get('type'), 'Medication')} - {safe_text(med.get('category'), 'General')}",
                            styles["med_subtitle"],
                        ),
                    ],
                    paragraph("REVIEW" if requires_review else "EXTRACTED", styles["chip_warn"] if requires_review else styles["chip_ok"]),
                ]
            ],
            colWidths=[11 * mm, 145 * mm, 26 * mm],  # sum = 182 mm
            hAlign="LEFT",
        )
        med_header.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), AMBER_BG if requires_review else TEAL_TINT),
                    ("BOX", (0, 0), (-1, -1), 0.6, AMBER_BORDER if requires_review else TEAL_BORDER),
                    ("LINEBEFORE", (0, 0), (0, -1), 2.8, AMBER_ACCENT if requires_review else TEAL),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (0, 0), 7),
                    ("RIGHTPADDING", (0, 0), (0, 0), 2),
                    ("LEFTPADDING", (1, 0), (1, 0), 4),
                    ("RIGHTPADDING", (1, 0), (1, 0), 4),
                    ("LEFTPADDING", (2, 0), (2, 0), 4),
                    ("RIGHTPADDING", (2, 0), (2, 0), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ]
            )
        )

        direction_table = build_detail_table(
            [[paragraph("PRESCRIBED DIRECTIONS", styles["meta"]), paragraph(direction, styles["direction"])]],
            col_widths=[42 * mm, 140 * mm],  # sum = 182 mm
            pad_x=7,
            pad_y=3.5,
            valign="MIDDLE",
        )

        medication_card: list[Any] = [med_header, Spacer(1, 1.2 * mm), direction_table]
        if med.get("patient_entered"):
            medication_card.extend(
                [
                    Spacer(1, 1.2 * mm),
                    _build_callout_box(
                        paragraph(
                            "Patient-entered line. A pharmacist must verify it against the original prescription.",
                            styles["warning"],
                        ),
                        bg=AMBER_BG,
                        border=AMBER_BORDER,
                        accent_bar=AMBER_ACCENT,
                        pad_x=7,
                        pad_y=3.5,
                    ),
                ]
            )
        if med.get("lasa_risk"):
            medication_card.extend(
                [
                    Spacer(1, 1.2 * mm),
                    _build_callout_box(
                        paragraph(_format_lasa_message(med), styles["warning"]),
                        bg=AMBER_BG,
                        border=AMBER_BORDER,
                        accent_bar=AMBER_ACCENT,
                        pad_x=7,
                        pad_y=3.5,
                    ),
                ]
            )
        if dosing_flags:
            medication_card.extend(
                [
                    Spacer(1, 1.2 * mm),
                    _build_callout_box(
                        paragraph("Dosing check: " + " ".join(dosing_flags), styles["warning"]),
                        bg=AMBER_BG,
                        border=AMBER_BORDER,
                        accent_bar=AMBER_ACCENT,
                        pad_x=7,
                        pad_y=3.5,
                    ),
                ]
            )
        if review_reasons or (requires_review and not dosing_flags):
            review_text = (
                " ".join(f"{pos}. {reason}" for pos, reason in enumerate(review_reasons, start=1))
                or "Confirm this medication against the original prescription."
            )
            medication_card.extend(
                [
                    Spacer(1, 1.2 * mm),
                    _build_callout_box(
                        paragraph(f"Needs review: {review_text}", styles["warning"]),
                        bg=AMBER_BG,
                        border=AMBER_BORDER,
                        accent_bar=AMBER_ACCENT,
                        pad_x=7,
                        pad_y=3.5,
                    ),
                ]
            )

        detail_rows: list[list[Paragraph]] = []
        detail_pairs: list[tuple[str, Any]] = []
        if sig and isinstance(sig.get("human_schedule"), str) and sig["human_schedule"].strip():
            detail_pairs.append(("Compiled schedule", sig["human_schedule"]))
        detail_pairs.extend(
            [
                ("Composition", med.get("composition")),
                ("Manufacturer", med.get("manufacturer")),
                ("Pack size", med.get("pack_size")),
                ("Source", med.get("source")),
                ("Medication note", med.get("insight")),
                ("Common uses", ", ".join(safe_list(med.get("uses")))),
                ("Side effects", ", ".join(safe_list(med.get("side_effects"))[:8])),
                (
                    "If unavailable - local dataset (not a switch instruction)",
                    ", ".join(safe_list(med.get("substitutes"))[:6]),
                ),
                (
                    "Reference classes",
                    "; ".join(
                        safe_text(item, "")
                        for item in (med.get("therapeutic_class"), med.get("chemical_class"), med.get("action_class"))
                        if isinstance(item, str) and item.strip()
                    ),
                ),
            ]
        )
        for label, value in detail_pairs:
            if isinstance(value, str) and value.strip():
                detail_rows.append([paragraph(label, styles["meta"]), paragraph(value.strip(), styles["body_sm"])])
        if detail_rows:
            medication_card.extend(
                [
                    Spacer(1, 1.2 * mm),
                    build_detail_table(
                        detail_rows,
                        col_widths=[42 * mm, 140 * mm],  # sum = 182 mm
                        background="#f8fafc",
                        pad_x=7,
                        pad_y=3.0,
                    ),
                ]
            )
        medication_card.append(Spacer(1, 3.5 * mm))
        wrapped = _safe_keep_together(medication_card)
        if isinstance(wrapped, list):
            story.extend(wrapped)
        else:
            story.append(wrapped)

    # Verification appendix on its own final page
    story.append(PageBreak())
    story.append(paragraph("Verification appendix", styles["title"]))
    story.append(Spacer(1, 1.5 * mm))
    story.append(paragraph("Raw OCR extract", styles["heading"]))
    story.append(
        paragraph(
            "Compare this text directly with the source image. Line breaks are preserved because they can affect medication interpretation.",
            styles["subheading"],
        )
    )
    story.append(Spacer(1, 2.5 * mm))
    story.append(
        _build_callout_box(
            paragraph(raw_text or "No OCR text captured.", styles["ocr"]),
            bg=SURFACE,
            border=BORDER,
            pad_x=8,
            pad_y=7,
        )
    )
    story.append(Spacer(1, 5 * mm))
    story.append(paragraph("Report trace", styles["heading"]))

    trace_rows: list[list[Paragraph]] = [
        [paragraph("Report ID", styles["meta"]), paragraph(report_id, styles["body_sm"])],
        [
            paragraph("Prescription state", styles["meta"]),
            paragraph(display_status(analysis.get("prescription_state") or "review_required"), styles["body_sm"]),
        ],
        [
            paragraph("Dataset sources", styles["meta"]),
            paragraph(", ".join(dataset_names) if dataset_names else "OCR only", styles["body_sm"]),
        ],
        [
            paragraph("Requested provider", styles["meta"]),
            paragraph(safe_text(pipeline.get("requested_provider"), "Not reported"), styles["body_sm"]),
        ],
        [
            paragraph("Used provider", styles["meta"]),
            paragraph(safe_text(pipeline.get("used_provider"), "Not reported"), styles["body_sm"]),
        ],
        [
            paragraph("Review status", styles["meta"]),
            paragraph(display_status(analysis.get("review_status")), styles["body_sm"]),
        ],
    ]
    if analysis.get("reviewed_at"):
        trace_rows.append(
            [paragraph("Reviewed at", styles["meta"]), paragraph(display_timestamp(analysis.get("reviewed_at")), styles["body_sm"])]
        )
    if analysis.get("reviewed_by"):
        trace_rows.append(
            [paragraph("Reviewed by", styles["meta"]), paragraph(safe_text(analysis.get("reviewed_by")), styles["body_sm"])]
        )
    trace_rows.append(
        [paragraph("Prior review states", styles["meta"]), paragraph(str(len(review_versions)), styles["body_sm"])]
    )

    consensus_meta = pipeline.get("consensus") if isinstance(pipeline.get("consensus"), dict) else None
    if consensus_meta and str(consensus_meta.get("mode") or "") in {"dual_consensus", "vlm_fallback"}:
        vision_state = "Vision used" if consensus_meta.get("vision_used") else "OCR fallback only"
        consensus_summary = (
            f"{consensus_meta.get('mode')} ({vision_state}) — "
            f"agreed: {int(consensus_meta.get('agreed_count') or 0)}, "
            f"conflicts: {int(consensus_meta.get('conflict_count') or 0)}, "
            f"OCR-only: {int(consensus_meta.get('ocr_only_count') or 0)}, "
            f"Vision-only: {int(consensus_meta.get('vlm_only_count') or 0)}"
        )
        trace_rows.append(
            [paragraph("Verification consensus", styles["meta"]), paragraph(consensus_summary, styles["body_sm"])]
        )

    if consensus_meta:
        suppressed_items = (
            consensus_meta.get("suppressed_vlm_ungrounded")
            if isinstance(consensus_meta.get("suppressed_vlm_ungrounded"), list)
            else []
        )
        suppressed_count = int(consensus_meta.get("suppressed_vlm_ungrounded_count") or len(suppressed_items) or 0)
        if suppressed_count > 0 or suppressed_items:
            names = [
                safe_text(item.get("name"), "")
                for item in suppressed_items
                if isinstance(item, dict) and safe_text(item.get("name"), "")
            ]
            summary = f"{suppressed_count} withheld"
            if names:
                summary += f" ({', '.join(names)})"
            trace_rows.append(
                [paragraph("Withheld Vision reads", styles["meta"]), paragraph(summary, styles["body_sm"])]
            )

    if pipeline.get("degraded") or pipeline.get("error_code"):
        trace_rows.append(
            [
                paragraph("Degraded output", styles["meta"]),
                paragraph(
                    safe_text(pipeline.get("error_code"), "DEGRADED")
                    + ". "
                    + " ".join(safe_list(pipeline.get("warnings"))),
                    styles["body_sm"],
                ),
            ]
        )

    story.append(
        build_detail_table(
            trace_rows,
            col_widths=[42 * mm, 140 * mm],  # sum = 182 mm
            background="#f8fafc",
            pad_x=7,
            pad_y=4.0,
        )
    )

    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: _NumberedCanvas(
            *args,
            app_name=app_name,
            header_tag="Clinical Review Report",
            footer_text="Review aid only — verify against the original prescription",
            **kwargs,
        ),
    )
    return buffer.getvalue()
