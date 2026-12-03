from __future__ import annotations

from abc import ABC, abstractmethod

from scientific_extraction.asset_manager import AssetManager
from scientific_extraction.llm_client import LLMClient
from scientific_extraction.schemas import ExtractionResult, PDFRegion


class BaseExtractionAgent(ABC):
    """
    Kleine gemeinsame Basisklasse fuer alle spezialiserten Extractor-Agenten.

    Die Methode `extract` bekommt immer genau eine `PDFRegion` und liefert
    genau ein einheitliches `ExtractionResult` zurueck.
    """

    agent_name: str = "base_agent"

    def __init__(self, asset_manager: AssetManager, llm_client: LLMClient | None = None) -> None:
        self.asset_manager = asset_manager
        self.llm_client = llm_client or LLMClient(
            api_key=asset_manager.openai_api_key,
            base_url=asset_manager.llm_base_url,
            model=asset_manager.llm_model,
        )

    @abstractmethod
    def extract(self, region: PDFRegion) -> ExtractionResult:
        raise NotImplementedError

    def _common_result_kwargs(self, region: PDFRegion) -> dict[str, object]:
        return {
            "pdf_path": region.pdf_path,
            "page_number": region.page_number,
            "region_id": region.region_id,
            "source_kind": region.source_kind,
            "bbox": region.bbox,
        }
