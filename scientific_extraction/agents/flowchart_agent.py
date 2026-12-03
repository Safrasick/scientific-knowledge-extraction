from __future__ import annotations

import shutil

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

from scientific_extraction.agents.base import BaseExtractionAgent
from scientific_extraction.schemas import ContentFormat, ExtractionResult, PDFRegion


class DrawingExtractionAgent(BaseExtractionAgent):
    agent_name = "drawing_extraction_agent"

    def extract(self, region: PDFRegion) -> ExtractionResult:
        """
        Verarbeitet schematische Darstellungen, Aufbauten und Mechanismus-Skizzen.

        Diese Klasse ersetzt die fruehere grobe Flowchart-Kategorie und fasst
        Zeichnungen bewusster als `drawing` zusammen.
        """
        caption = str(region.metadata.get("caption_hint", "")).strip()
        title = caption or f"drawing-page-{region.page_number}"
        visual_features = dict(region.metadata.get("visual_features", {}) or {})
        asset_path = None
        contour_count = 0
        large_shape_count = 0

        if region.image_path is not None and cv2 is not None:
            image = cv2.imread(str(region.image_path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                _, thresholded = cv2.threshold(image, 220, 255, cv2.THRESH_BINARY_INV)
                contours, _hierarchy = cv2.findContours(
                    thresholded,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                contour_count = len(contours)
                large_shape_count = sum(1 for contour in contours if cv2.contourArea(contour) > 250)
                asset_path = self._copy_named_asset(region, title)

        text = " ".join(
            part
            for part in [
                caption,
                str(region.metadata.get("in_region_text", "")).strip(),
                (region.raw_text or "").strip(),
            ]
            if part
        ).lower()
        drawing_terms = [
            term
            for term in [
                "schematic",
                "representation",
                "mechanism",
                "apparatus",
                "setup",
                "workflow",
                "process",
                "cross-section",
            ]
            if term in text
        ]
        confidence = 0.58 + min(len(drawing_terms) * 0.07, 0.21)
        if large_shape_count >= 3:
            confidence += 0.08
        confidence = round(min(confidence, 0.94), 2)

        return ExtractionResult(
            **self._common_result_kwargs(region),
            detected_format=ContentFormat.DRAWING,
            title=title,
            caption=caption,
            summary="Schematische Darstellung oder technische Zeichnung erkannt.",
            raw_content=str(region.image_path) if region.image_path else None,
            structured_data={
                **visual_features,
                "drawing_terms": drawing_terms,
                "contour_count": contour_count,
                "large_shape_count": large_shape_count,
                "in_region_text": region.metadata.get("in_region_text", ""),
                "llm_label": region.metadata.get("llm_label", ""),
                "llm_reason": region.metadata.get("llm_reason", ""),
            },
            asset_paths=[str(asset_path)] if asset_path else [],
            confidence=confidence,
            notes=[
                "Diese Klasse ist fuer Schemata, Apparate und Mechanismus-Skizzen gedacht.",
                "Prozessgrafiken sind hier eingeschlossen, solange sie keine klassischen Charts sind.",
            ],
        )

    def _copy_named_asset(self, region: PDFRegion, title: str):
        source_path = region.image_path
        if source_path is None:
            return None
        generated_name = self.asset_manager.generate_name(
            format_name="drawings",
            pdf_stem=region.pdf_path.stem,
            page_number=region.page_number,
            seed_text=title or region.raw_text or "",
            fallback_parts=[region.region_id],
        )
        asset_path = self.asset_manager.make_asset_path(
            format_name="drawings",
            pdf_stem=region.pdf_path.stem,
            generated_name=generated_name,
            suffix=source_path.suffix or ".png",
        )
        shutil.copy2(source_path, asset_path)
        return asset_path
