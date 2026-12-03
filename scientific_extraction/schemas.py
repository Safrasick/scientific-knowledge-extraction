from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class ContentFormat(str, Enum):
    TEXT = "text"
    TABLE = "table"
    CHART = "chart"
    DRAWING = "drawing"
    IMAGE = "image"
    EQUATION = "equation"
    REACTION_EQUATION = "reaction_equation"
    UNKNOWN = "unknown"


class BoundingBox(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class PDFRegion(BaseModel):
    """
    Beschreibt eine bearbeitbare Einheit in einem PDF.

    Eine Region ist bewusst feingranular:
    - Textblock
    - Tabellen-Bereich
    - eingebettetes Rasterbild
    - Vektorzeichnung / Figur
    - Gleichungs- oder Reaktionsgleichungsblock
    """

    pdf_path: Path
    page_number: int
    region_id: str
    source_kind: str = ""
    bbox: BoundingBox | None = None
    raw_text: str | None = None
    image_path: Path | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExtractionResult(BaseModel):
    pdf_path: Path
    page_number: int
    region_id: str
    detected_format: ContentFormat
    source_kind: str = ""
    bbox: BoundingBox | None = None
    title: str = ""
    caption: str = ""
    summary: str = ""
    raw_content: Any = None
    structured_data: dict[str, Any] = Field(default_factory=dict)
    latex: str | None = None
    asset_paths: list[str] = Field(default_factory=list)
    confidence: float | None = None
    notes: list[str] = Field(default_factory=list)


class UnifiedKnowledgeRecord(BaseModel):
    record_id: str
    pdf_name: str
    pdf_path: Path
    page_number: int
    region_id: str
    detected_format: ContentFormat
    source_kind: str = ""
    title: str = ""
    caption: str = ""
    summary: str = ""
    query_text: str = ""
    normalized_entities: list[str] = Field(default_factory=list)
    chemicals: list[str] = Field(default_factory=list)
    materials: list[str] = Field(default_factory=list)
    measurements: list[dict[str, str]] = Field(default_factory=list)
    comparable_dimensions: dict[str, Any] = Field(default_factory=dict)
    latex: str | None = None
    asset_paths: list[str] = Field(default_factory=list)
    references: dict[str, Any] = Field(default_factory=dict)
