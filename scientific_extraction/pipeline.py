from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re

from scientific_extraction.asset_manager import AssetManager
from scientific_extraction.agents.equation_agent import EquationExtractionAgent, ReactionEquationExtractionAgent
from scientific_extraction.agents.flowchart_agent import DrawingExtractionAgent
from scientific_extraction.agents.image_agent import ImageExtractionAgent
from scientific_extraction.agents.line_chart_agent import ChartExtractionAgent
from scientific_extraction.agents.router import FormatRouterAgent
from scientific_extraction.agents.table_agent import TableExtractionAgent
from scientific_extraction.agents.text_agent import TextExtractionAgent
from scientific_extraction.config import AppConfig
from scientific_extraction.knowledge_base import KnowledgeBaseBuilder
from scientific_extraction.llm_client import LLMClient
from scientific_extraction.parsers.pdf_loader import PDFLoader
from scientific_extraction.schemas import ContentFormat, ExtractionResult, PDFRegion


class ScientificExtractionPipeline:
    """
    Zentrale Orchestrierung des gesamten Workflows.

    Ablauf:
    1. PDFs finden
    2. Seiten in Regionen zerlegen
    3. Region klassifizieren
    4. spezialisierte Extractor-Agenten ausfuehren
    5. Ergebnisse, Wissensbasis und Query-Index schreiben
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.loader = PDFLoader(output_dir=config.output_dir)
        self.asset_manager = AssetManager(
            output_dir=config.output_dir,
            openai_api_key=config.openai_api_key,
            llm_base_url=config.llm_base_url,
            llm_model=config.llm_model,
        )
        self.llm_client = LLMClient(
            api_key=config.openai_api_key,
            base_url=config.llm_base_url,
            model=config.llm_model,
        )
        self.router = FormatRouterAgent(llm_client=self.llm_client)
        self.knowledge_base_builder = KnowledgeBaseBuilder(
            output_dir=config.output_dir,
            llm_client=self.llm_client if config.enable_llm_enrichment else None,
        )
        self.extractors = {
            ContentFormat.TEXT: TextExtractionAgent(self.asset_manager, self.llm_client),
            ContentFormat.TABLE: TableExtractionAgent(self.asset_manager, self.llm_client),
            ContentFormat.IMAGE: ImageExtractionAgent(self.asset_manager, self.llm_client),
            ContentFormat.CHART: ChartExtractionAgent(self.asset_manager, self.llm_client),
            ContentFormat.DRAWING: DrawingExtractionAgent(self.asset_manager, self.llm_client),
            ContentFormat.EQUATION: EquationExtractionAgent(self.asset_manager, self.llm_client),
            ContentFormat.REACTION_EQUATION: ReactionEquationExtractionAgent(self.asset_manager, self.llm_client),
        }
        self.skipped_regions = 0

    def run(self) -> list[ExtractionResult]:
        pdf_paths = self._collect_pdf_paths()
        all_results: list[ExtractionResult] = []

        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        for pdf_path in pdf_paths:
            document_results = self._process_single_pdf(pdf_path)
            all_results.extend(document_results)
            self._write_document_results(pdf_path, document_results)

        self._write_global_results(all_results)
        self.knowledge_base_builder.build_and_write(all_results)
        return all_results

    def _collect_pdf_paths(self) -> list[Path]:
        discovered: list[Path] = []
        seen: set[Path] = set()

        for input_dir in self.config.pdf_input_dirs:
            if not input_dir.exists():
                continue

            for pdf_path in sorted(input_dir.rglob("*.pdf")):
                resolved = pdf_path.resolve()
                if resolved not in seen:
                    discovered.append(resolved)
                    seen.add(resolved)

        return discovered

    def _process_single_pdf(self, pdf_path: Path) -> list[ExtractionResult]:
        regions = self.loader.load_regions(pdf_path)
        regions_by_page: dict[int, list[PDFRegion]] = defaultdict(list)
        for region in regions:
            regions_by_page[region.page_number].append(region)

        document_results: list[ExtractionResult] = []
        for region in regions:
            detected_format = self.router.detect(region, page_regions=regions_by_page[region.page_number])
            if detected_format == ContentFormat.UNKNOWN:
                self.skipped_regions += 1
                continue

            extractor = self.extractors.get(detected_format)
            if extractor is None:
                self.skipped_regions += 1
                continue

            result = extractor.extract(region)
            document_results.append(result)

        return self._postprocess_document_results(document_results)

    def _postprocess_document_results(self, document_results: list[ExtractionResult]) -> list[ExtractionResult]:
        cleaned_results: list[ExtractionResult] = []
        seen_signatures: set[tuple[object, ...]] = set()
        ordered_results = sorted(document_results, key=self._result_sort_key)

        page_caption_labels: dict[int, set[str]] = defaultdict(set)
        for result in ordered_results:
            if result.detected_format != ContentFormat.TEXT:
                label = self._caption_label_from_result(result)
                if label:
                    page_caption_labels[result.page_number].add(label)

        for result in ordered_results:
            if result.detected_format == ContentFormat.TABLE and not result.asset_paths:
                self.skipped_regions += 1
                continue

            if result.detected_format in {ContentFormat.EQUATION, ContentFormat.REACTION_EQUATION}:
                has_raw_content = bool(result.raw_content)
                if isinstance(result.raw_content, list):
                    has_raw_content = any(str(item).strip() for item in result.raw_content)
                if not has_raw_content:
                    self.skipped_regions += 1
                    continue

            if result.detected_format == ContentFormat.TEXT:
                is_caption_block = bool(result.structured_data.get("is_caption_block", False))
                caption_label = str(result.structured_data.get("caption_label", "")).lower()
                if is_caption_block and caption_label and caption_label in page_caption_labels[result.page_number]:
                    self.skipped_regions += 1
                    continue

            if self._is_redundant_visual_result(result, cleaned_results):
                self.skipped_regions += 1
                continue

            signature = (
                str(result.pdf_path),
                result.page_number,
                result.detected_format.value,
                (result.caption or result.title or result.region_id).strip().lower(),
                tuple(result.asset_paths),
            )
            if signature in seen_signatures:
                self.skipped_regions += 1
                continue
            seen_signatures.add(signature)
            cleaned_results.append(result)

        return cleaned_results

    def _result_sort_key(self, result: ExtractionResult) -> tuple[int, float]:
        visual_formats = {ContentFormat.IMAGE, ContentFormat.CHART, ContentFormat.DRAWING}
        area = self._bbox_area(result)
        return (0 if result.detected_format in visual_formats else 1, -area)

    def _is_redundant_visual_result(
        self,
        result: ExtractionResult,
        accepted_results: list[ExtractionResult],
    ) -> bool:
        visual_formats = {ContentFormat.IMAGE, ContentFormat.CHART, ContentFormat.DRAWING}
        if result.detected_format not in visual_formats or result.bbox is None:
            return False

        result_area = self._bbox_area(result)
        if result_area <= 0:
            return False

        result_label = self._normalize_visual_label(result)
        for existing in accepted_results:
            if existing.detected_format != result.detected_format or existing.bbox is None:
                continue
            if existing.page_number != result.page_number or existing.pdf_path != result.pdf_path:
                continue

            existing_label = self._normalize_visual_label(existing)
            if result_label and existing_label:
                if result_label == existing_label:
                    return True
                continue

            overlap_ratio = self._bbox_overlap_ratio(result, existing)
            if overlap_ratio >= 0.82:
                existing_area = self._bbox_area(existing)
                if result_area <= existing_area:
                    return True

        return False

    def _normalize_visual_label(self, result: ExtractionResult) -> str:
        text = " ".join(part for part in [result.caption, result.title] if part).strip().lower()
        text = re.sub(r"\s+", " ", text)
        return text

    def _bbox_area(self, result: ExtractionResult) -> float:
        if result.bbox is None:
            return 0.0
        return max(result.bbox.x1 - result.bbox.x0, 0.0) * max(result.bbox.y1 - result.bbox.y0, 0.0)

    def _bbox_overlap_ratio(self, left: ExtractionResult, right: ExtractionResult) -> float:
        if left.bbox is None or right.bbox is None:
            return 0.0

        x0 = max(left.bbox.x0, right.bbox.x0)
        y0 = max(left.bbox.y0, right.bbox.y0)
        x1 = min(left.bbox.x1, right.bbox.x1)
        y1 = min(left.bbox.y1, right.bbox.y1)
        if x1 <= x0 or y1 <= y0:
            return 0.0

        intersection = (x1 - x0) * (y1 - y0)
        smaller_area = max(min(self._bbox_area(left), self._bbox_area(right)), 1.0)
        return intersection / smaller_area

    def _caption_label_from_result(self, result: ExtractionResult) -> str:
        text = " ".join(part for part in [result.caption, result.title] if part).lower()
        match = re.search(r"\b(figure|fig\.|table)\s*([a-z0-9]+)\b", text)
        if not match:
            return ""
        label_name = "figure" if match.group(1).startswith("fig") else match.group(1)
        return f"{label_name}-{match.group(2)}"

    def _write_document_results(
        self,
        pdf_path: Path,
        document_results: list[ExtractionResult],
    ) -> None:
        per_document_dir = self.config.output_dir / "documents"
        per_document_dir.mkdir(parents=True, exist_ok=True)

        payload = {
            "pdf_name": pdf_path.name,
            "pdf_path": str(pdf_path),
            "result_count": len(document_results),
            "results": [result.model_dump(mode="json") for result in document_results],
        }

        output_path = per_document_dir / f"{pdf_path.stem}_results.json"
        output_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _write_global_results(self, all_results: list[ExtractionResult]) -> None:
        result_payload = [result.model_dump(mode="json") for result in all_results]
        (self.config.output_dir / "all_results.json").write_text(
            json.dumps(result_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        format_counts: dict[str, int] = {}
        for result in all_results:
            key = result.detected_format.value
            format_counts[key] = format_counts.get(key, 0) + 1

        summary_payload = {
            "pdf_input_dirs": [str(path) for path in self.config.pdf_input_dirs],
            "result_count": len(all_results),
            "format_counts": format_counts,
            "skipped_regions": self.skipped_regions,
            "knowledge_base_path": str(self.config.output_dir / "knowledge_base.json"),
            "query_index_path": str(self.config.output_dir / "query_index.json"),
        }

        (self.config.output_dir / "run_summary.json").write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
