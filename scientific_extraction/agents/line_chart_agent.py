from __future__ import annotations

import re
import shutil

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

from scientific_extraction.agents.base import BaseExtractionAgent
from scientific_extraction.schemas import ContentFormat, ExtractionResult, PDFRegion


class ChartExtractionAgent(BaseExtractionAgent):
    agent_name = "chart_extraction_agent"

    def extract(self, region: PDFRegion) -> ExtractionResult:
        """
        Verarbeitet Diagramme und andere chart-aehnliche Figures.

        Die Klasse sammelt chart-relevante Signale fuer spaetere Vergleiche:
        - Achsenhinweise
        - chart-typische Caption-Begriffe
        - einfache numerische Labels
        - referenzierbares PNG fuer die UI
        """
        caption = str(region.metadata.get("caption_hint", "")).strip()
        title = caption or f"chart-page-{region.page_number}"
        text = " ".join(
            part
            for part in [
                caption,
                str(region.metadata.get("in_region_text", "")).strip(),
                (region.raw_text or "").strip(),
            ]
            if part
        )
        visual_features = dict(region.metadata.get("visual_features", {}) or {})
        chart_terms = self._extract_chart_terms(text)
        numeric_tokens = re.findall(r"\b\d+(?:\.\d+)?\b", text)
        asset_path = self._copy_named_asset(region, title)

        if region.image_path is not None and cv2 is not None:
            image = cv2.imread(str(region.image_path))
            if image is not None:
                visual_features.setdefault("image_height", int(image.shape[0]))
                visual_features.setdefault("image_width", int(image.shape[1]))
                visual_features.setdefault("channel_count", int(image.shape[2]))

        axis_score = int(visual_features.get("horizontal_line_count", 0) >= 1) + int(
            visual_features.get("vertical_line_count", 0) >= 1
        )
        confidence = 0.55 + min(len(chart_terms) * 0.06, 0.24) + min(axis_score * 0.08, 0.16)
        confidence = round(min(confidence, 0.95), 2)

        return ExtractionResult(
            **self._common_result_kwargs(region),
            detected_format=ContentFormat.CHART,
            title=title,
            caption=caption,
            summary="Diagramm oder chart-aehnliche Figure erkannt.",
            raw_content=str(region.image_path) if region.image_path else text,
            structured_data={
                **visual_features,
                "chart_terms": chart_terms,
                "numeric_tokens": numeric_tokens[:20],
                "axis_score": axis_score,
                "in_region_text": region.metadata.get("in_region_text", ""),
                "llm_label": region.metadata.get("llm_label", ""),
                "llm_reason": region.metadata.get("llm_reason", ""),
            },
            asset_paths=[str(asset_path)] if asset_path else [],
            confidence=confidence,
            notes=[
                "Chart-Erkennung basiert auf Caption, Text im Bildbereich und einfachen CV-Merkmalen.",
                "Die PNG-Datei bleibt als referenzierbare Figure fuer die UI erhalten.",
            ],
        )

    def _extract_chart_terms(self, text: str) -> list[str]:
        lowered = text.lower()
        candidates = [
            "plot",
            "curve",
            "graph",
            "diagram",
            "nyquist",
            "bode",
            "bar",
            "scatter",
            "polarization",
            "potential",
            "current",
            "frequency",
            "impedance",
            "time",
            "rate",
            "vs",
        ]
        return [term for term in candidates if term in lowered]

    def _copy_named_asset(self, region: PDFRegion, title: str):
        source_path = region.image_path
        if source_path is None:
            return None
        generated_name = self.asset_manager.generate_name(
            format_name="charts",
            pdf_stem=region.pdf_path.stem,
            page_number=region.page_number,
            seed_text=title or region.raw_text or "",
            fallback_parts=[region.region_id],
        )
        asset_path = self.asset_manager.make_asset_path(
            format_name="charts",
            pdf_stem=region.pdf_path.stem,
            generated_name=generated_name,
            suffix=source_path.suffix or ".png",
        )
        shutil.copy2(source_path, asset_path)
        return asset_path
