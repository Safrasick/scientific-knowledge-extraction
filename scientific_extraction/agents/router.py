from __future__ import annotations

import re

from scientific_extraction.llm_client import LLMClient
from scientific_extraction.schemas import ContentFormat, PDFRegion


class FormatRouterAgent:
    """
    Ordnet Regionen ueber mehrere Signale statt ueber Einzelkeywords zu.

    Besonders wichtig:
    - Tabellen werden ueber ihre Quelle erkannt
    - Reaktionsgleichungen werden von normalen Formeln getrennt
    - visuelle Regionen werden in chart / drawing / image aufgeteilt
    - Table-Figures werden nicht doppelt als image gespeichert
    """

    chart_tokens = {
        "plot",
        "curve",
        "graph",
        "diagram",
        "nyquist",
        "bode",
        "polarization",
        "potential",
        "current",
        "impedance",
        "frequency",
        "time",
        "rate",
        "bar chart",
        "scatter",
        "vs",
    }
    drawing_tokens = {
        "schematic",
        "representation",
        "mechanism",
        "apparatus",
        "setup",
        "illustration",
        "workflow",
        "process",
        "cross-section",
    }
    image_tokens = {
        "optical",
        "sem",
        "micrograph",
        "microscopy",
        "photograph",
        "photo",
        "morphology",
        "image of sample",
        "surface image",
    }

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client

    def detect(self, region: PDFRegion, page_regions: list[PDFRegion] | None = None) -> ContentFormat:
        text = (region.raw_text or "").strip()
        lowered = text.lower()
        region_kind = str(region.metadata.get("region_kind", "")).lower()

        if region.source_kind == "table_bbox" or region_kind == "table":
            return ContentFormat.TABLE

        if region_kind == "reaction_equation" or self._looks_like_reaction_equation(lowered):
            return ContentFormat.REACTION_EQUATION

        if region_kind == "equation":
            heuristic = ContentFormat.EQUATION if self._looks_like_equation(lowered) else ContentFormat.TEXT
            return self._refine_with_llm(region, heuristic)

        if region_kind == "visual":
            if self._is_duplicate_of_table(region, page_regions or []):
                return ContentFormat.UNKNOWN
            heuristic = self._classify_visual(region)
            return self._refine_with_llm(region, heuristic)

        if region_kind == "text":
            if self._looks_like_reaction_equation(lowered):
                return ContentFormat.REACTION_EQUATION
            if self._looks_like_equation(lowered):
                return self._refine_with_llm(region, ContentFormat.EQUATION)
            return ContentFormat.TEXT

        if text:
            return ContentFormat.TEXT

        return ContentFormat.UNKNOWN

    def _classify_visual(self, region: PDFRegion) -> ContentFormat:
        caption = str(region.metadata.get("caption_hint", "")).lower()
        in_region_text = str(region.metadata.get("in_region_text", "")).lower()
        combined_text = " ".join(part for part in [caption, in_region_text, (region.raw_text or "").lower()] if part)
        features = region.metadata.get("visual_features", {}) or {}

        horizontal_lines = int(features.get("horizontal_line_count", 0))
        vertical_lines = int(features.get("vertical_line_count", 0))
        rectangular_contours = int(features.get("rectangular_contour_count", 0))
        edge_density = float(features.get("edge_density", 0.0))
        source_kind = region.source_kind or str(region.metadata.get("source_kind", ""))
        numeric_label_count = self._count_numeric_tokens(combined_text)
        has_axes = horizontal_lines >= 1 and vertical_lines >= 1

        chart_score = 0
        drawing_score = 0
        image_score = 0

        if source_kind == "embedded_image":
            image_score += 2
        if source_kind == "vector_drawing":
            drawing_score += 2
            chart_score += 1

        if self._contains_any(combined_text, self.chart_tokens):
            chart_score += 3
        if self._contains_any(combined_text, self.drawing_tokens):
            drawing_score += 4
        if self._contains_any(combined_text, self.image_tokens):
            image_score += 4

        if has_axes:
            chart_score += 3
        if numeric_label_count >= 3:
            chart_score += 1
        if re.search(r"\b\d+(?:\.\d+)?\s*(v|mv|a|ma|hz|khz|s|min|h|wt\.?\s*%|ohm)\b", combined_text):
            chart_score += 1

        if rectangular_contours >= 3:
            drawing_score += 1
        if self._contains_any(combined_text, {"step", "process", "workflow", "pipeline"}):
            drawing_score += 1

        if not has_axes and source_kind == "embedded_image":
            image_score += 1
        if not has_axes and edge_density >= 0.08:
            image_score += 1

        if "schematic" in combined_text or "representation" in combined_text:
            drawing_score += 2
            chart_score -= 1
        if re.search(r"\b(optical|sem|micrograph|photograph|morphology)\b", combined_text):
            image_score += 2
            chart_score -= 1
        if re.search(r"\b(plot|curve|nyquist|bode|polarization|bar chart|scatter)\b", combined_text):
            chart_score += 2

        best_format = max(
            (
                (ContentFormat.CHART, chart_score),
                (ContentFormat.DRAWING, drawing_score),
                (ContentFormat.IMAGE, image_score),
            ),
            key=lambda item: item[1],
        )

        if best_format[1] <= 1:
            return ContentFormat.IMAGE if source_kind == "embedded_image" else ContentFormat.DRAWING
        return best_format[0]

    def _is_duplicate_of_table(self, region: PDFRegion, page_regions: list[PDFRegion]) -> bool:
        caption = str(region.metadata.get("caption_hint", "")).lower()
        caption_label = str(region.metadata.get("caption_label", "")).lower()
        if not caption.startswith("table") and not caption_label.startswith("table-"):
            return False

        for page_region in page_regions:
            if page_region is region:
                continue
            if page_region.source_kind != "table_bbox":
                continue
            other_label = str(page_region.metadata.get("caption_label", "")).lower()
            if caption_label and caption_label == other_label:
                return True
            if page_region.page_number == region.page_number:
                return True
        return False

    def _looks_like_reaction_equation(self, text: str) -> bool:
        if not text or text.startswith(("figure", "fig.", "table")):
            return False
        if not re.search(r"(<->|⇌|->|→|←|=>)", text):
            return False
        chemical_tokens = re.findall(
            r"(?:[A-Z][a-z]?\d*(?:\([a-z]+\))?(?:\d*[+-]|[+-]\d*)?|e-)",
            text,
        )
        return len(chemical_tokens) >= 3

    def _looks_like_equation(self, text: str) -> bool:
        if not text or text.startswith(("figure", "fig.", "table")):
            return False

        words = re.findall(r"[A-Za-z]+", text)
        symbol_count = sum(1 for character in text if character in "=+-*/^()[]{}<>|")
        long_sentence = len(words) > 12 and (text.endswith(".") or "," in text)
        if long_sentence:
            return False

        formula_pattern = bool(
            re.search(r"[A-Za-z]\s*=\s*|[A-Za-z0-9]\([A-Za-z0-9]\)|\(\d+\)\s*$", text)
        )
        return formula_pattern and symbol_count >= 2

    def _count_numeric_tokens(self, text: str) -> int:
        return len(re.findall(r"\b\d+(?:\.\d+)?\b", text))

    def _contains_any(self, text: str, terms: set[str]) -> bool:
        return any(term in text for term in terms)

    def _refine_with_llm(self, region: PDFRegion, heuristic: ContentFormat) -> ContentFormat:
        if self.llm_client is None or not self.llm_client.available:
            return heuristic

        region_kind = str(region.metadata.get("region_kind", "")).lower()
        should_consult_llm = (
            region_kind == "visual"
            or heuristic == ContentFormat.EQUATION
            or (
                heuristic == ContentFormat.TEXT
                and bool(region.metadata.get("caption_hint"))
                and len(str(region.raw_text or "")) > 300
            )
        )
        if not should_consult_llm:
            return heuristic

        payload = {
            "heuristic_label": heuristic.value,
            "source_kind": region.source_kind,
            "region_kind": region_kind,
            "caption_hint": region.metadata.get("caption_hint", ""),
            "in_region_text": region.metadata.get("in_region_text", ""),
            "raw_text": (region.raw_text or "")[:2500],
            "visual_features": region.metadata.get("visual_features", {}),
        }
        response = self.llm_client.classify_region(payload)
        if not isinstance(response, dict):
            return heuristic

        label = str(response.get("label", "")).strip().lower()
        mapped = self._map_llm_label(label)
        if mapped is None:
            return heuristic

        region.metadata["llm_label"] = label
        region.metadata["llm_reason"] = str(response.get("reason", "")).strip()
        return mapped

    def _map_llm_label(self, label: str) -> ContentFormat | None:
        mapping = {
            "text": ContentFormat.TEXT,
            "table": ContentFormat.TABLE,
            "equation": ContentFormat.EQUATION,
            "reaction_equation": ContentFormat.REACTION_EQUATION,
            "chart": ContentFormat.CHART,
            "line_chart": ContentFormat.CHART,
            "drawing": ContentFormat.DRAWING,
            "flowchart": ContentFormat.DRAWING,
            "image": ContentFormat.IMAGE,
        }
        return mapping.get(label)
