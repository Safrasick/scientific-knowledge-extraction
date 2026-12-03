from __future__ import annotations

import shutil

from PIL import Image, ImageStat

from scientific_extraction.agents.base import BaseExtractionAgent
from scientific_extraction.schemas import ContentFormat, ExtractionResult, PDFRegion


class ImageExtractionAgent(BaseExtractionAgent):
    agent_name = "image_extraction_agent"

    def extract(self, region: PDFRegion) -> ExtractionResult:
        """
        Liefert technische Basisinformationen zu echten Rasterbildern.

        Ziel ist hier bewusst nicht "jede Figure", sondern echte Bildregionen
        wie Fotos, SEM, Mikroskopie oder andere rasterbasierte Inhalte.
        """
        image_info: dict[str, int | float | str] = {}
        caption = str(region.metadata.get("caption_hint", "")).strip()
        title = caption or f"image-page-{region.page_number}"
        asset_path = None
        visual_features = region.metadata.get("visual_features", {}) or {}

        if region.image_path is not None:
            with Image.open(region.image_path) as image:
                stat = ImageStat.Stat(image.convert("RGB"))
                image_info = {
                    "width": image.width,
                    "height": image.height,
                    "mode": image.mode,
                    "mean_red": round(stat.mean[0], 2),
                    "mean_green": round(stat.mean[1], 2),
                    "mean_blue": round(stat.mean[2], 2),
                }
            asset_path = self._copy_named_asset(region, title, "images")

        return ExtractionResult(
            **self._common_result_kwargs(region),
            detected_format=ContentFormat.IMAGE,
            title=title,
            caption=caption,
            summary="Rasterbild oder fotografische Abbildung erkannt.",
            raw_content=str(region.image_path) if region.image_path else None,
            structured_data={
                **image_info,
                **visual_features,
                "in_region_text": region.metadata.get("in_region_text", ""),
                "llm_label": region.metadata.get("llm_label", ""),
                "llm_reason": region.metadata.get("llm_reason", ""),
                "embedded_images_on_page": region.metadata.get("image_count", 0),
                "drawings_on_page": region.metadata.get("drawing_count", 0),
            },
            asset_paths=[str(asset_path)] if asset_path else [],
            confidence=0.75 if region.image_path else 0.0,
            notes=[
                "Der Router bevorzugt diese Klasse fuer optische, SEM- und fotografische Inhalte.",
                "Bildbeschreibung per LLM kann spaeter optional ergaenzt werden.",
            ],
        )

    def _copy_named_asset(self, region: PDFRegion, title: str, folder: str):
        generated_name = self.asset_manager.generate_name(
            format_name=folder,
            pdf_stem=region.pdf_path.stem,
            page_number=region.page_number,
            seed_text=title or region.raw_text or "",
            fallback_parts=[region.region_id],
        )
        source_path = region.image_path
        if source_path is None:
            return None
        asset_path = self.asset_manager.make_asset_path(
            format_name=folder,
            pdf_stem=region.pdf_path.stem,
            generated_name=generated_name,
            suffix=source_path.suffix or ".png",
        )
        shutil.copy2(source_path, asset_path)
        return asset_path
