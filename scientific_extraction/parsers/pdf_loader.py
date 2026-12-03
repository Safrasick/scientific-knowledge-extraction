from __future__ import annotations

from pathlib import Path
import math
import re

import pdfplumber
from PIL import Image, ImageStat

from scientific_extraction.schemas import BoundingBox, PDFRegion

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None

try:
    import fitz
except ModuleNotFoundError:
    fitz = None


class PDFLoader:
    """
    Zerlegt PDFs in moeglichst saubere Regionen.

    Die wichtigste Aenderung gegenueber dem frueheren Stand:
    - keine Seitenlogik als Haupteinheit
    - stattdessen Textbloecke, Tabellen, eingebettete Bilder,
      Vektorzeichnungen und isolierte Gleichungsbloecke
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir

    def load_regions(self, pdf_path: Path) -> list[PDFRegion]:
        regions: list[PDFRegion] = []

        with pdfplumber.open(pdf_path) as plumber_pdf:
            fitz_pdf = fitz.open(pdf_path) if fitz is not None else None

            try:
                for page_index, plumber_page in enumerate(plumber_pdf.pages, start=1):
                    fitz_page = fitz_pdf.load_page(page_index - 1) if fitz_pdf is not None else None
                    page_text = (plumber_page.extract_text() or "").strip()
                    blocks = fitz_page.get_text("blocks") if fitz_page is not None else []
                    text_dict_blocks = fitz_page.get_text("dict").get("blocks", []) if fitz_page is not None else []

                    page_metadata = self._collect_page_metadata(
                        plumber_page=plumber_page,
                        fitz_page=fitz_page,
                        raw_text=page_text,
                    )

                    table_regions, occupied_boxes = self._build_table_regions(
                        pdf_path=pdf_path,
                        page_number=page_index,
                        plumber_page=plumber_page,
                        blocks=blocks,
                        page_text=page_text,
                        page_metadata=page_metadata,
                    )
                    regions.extend(table_regions)

                    image_regions, image_boxes = self._build_embedded_image_regions(
                        pdf_path=pdf_path,
                        page_number=page_index,
                        fitz_page=fitz_page,
                        blocks=blocks,
                        text_dict_blocks=text_dict_blocks,
                        page_text=page_text,
                        page_metadata=page_metadata,
                    )
                    regions.extend(image_regions)
                    occupied_boxes.extend(image_boxes)

                    drawing_regions, drawing_boxes = self._build_drawing_regions(
                        pdf_path=pdf_path,
                        page_number=page_index,
                        fitz_page=fitz_page,
                        blocks=blocks,
                        page_text=page_text,
                        page_metadata=page_metadata,
                        existing_boxes=occupied_boxes,
                    )
                    regions.extend(drawing_regions)
                    occupied_boxes.extend(drawing_boxes)

                    regions.extend(
                        self._build_text_and_equation_regions(
                            pdf_path=pdf_path,
                            page_number=page_index,
                            fitz_page=fitz_page,
                            blocks=blocks,
                            page_text=page_text,
                            page_metadata=page_metadata,
                            occupied_boxes=occupied_boxes,
                        )
                    )
            finally:
                if fitz_pdf is not None:
                    fitz_pdf.close()

        return regions

    def _build_table_regions(
        self,
        pdf_path: Path,
        page_number: int,
        plumber_page: pdfplumber.page.Page,
        blocks: list[tuple],
        page_text: str,
        page_metadata: dict[str, int | float | str],
    ) -> tuple[list[PDFRegion], list[tuple[float, float, float, float]]]:
        regions: list[PDFRegion] = []
        occupied_boxes: list[tuple[float, float, float, float]] = []

        table_objects = plumber_page.find_tables() if hasattr(plumber_page, "find_tables") else []
        if table_objects:
            raw_tables = [(table_object.extract() or [], table_object.bbox) for table_object in table_objects]
        else:
            raw_tables = [((table or []), None) for table in (plumber_page.extract_tables() or [])]

        for table_index, (table_data, bbox) in enumerate(raw_tables, start=1):
            cleaned_table = self._clean_table(table_data)
            validation = self._validate_table(cleaned_table)
            if not validation["is_valid"]:
                continue

            caption = ""
            bounding_box = None
            nearest_any_caption = ""
            if bbox is not None:
                bounding_box = BoundingBox(x0=float(bbox[0]), y0=float(bbox[1]), x1=float(bbox[2]), y1=float(bbox[3]))
                occupied_boxes.append((float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])))
                if fitz is not None:
                    nearest_any_caption = self._find_nearest_caption(blocks, fitz.Rect(*bbox))
                    caption = self._find_nearest_caption(blocks, fitz.Rect(*bbox), allowed_prefixes=("table",))
            if not caption:
                caption = self._find_caption_near_keyword(page_text, "table", table_index)
            if not caption and nearest_any_caption.lower().startswith(("figure", "fig.")):
                continue

            regions.append(
                PDFRegion(
                    pdf_path=pdf_path,
                    page_number=page_number,
                    region_id=f"{pdf_path.stem}-page-{page_number}-table-{table_index}",
                    source_kind="table_bbox",
                    bbox=bounding_box,
                    raw_text=self._table_to_text(cleaned_table),
                    metadata={
                        **page_metadata,
                        "region_kind": "table",
                        "table_index": table_index,
                        "table_data": cleaned_table,
                        "table_rows": validation["row_count"],
                        "table_columns": validation["column_count"],
                        "table_fill_ratio": validation["fill_ratio"],
                        "header_fill_ratio": validation["header_fill_ratio"],
                        "caption_hint": caption,
                        "caption_label": self._extract_caption_label(caption),
                        "source_kind": "table_bbox",
                    },
                )
            )

        return regions, occupied_boxes

    def _build_embedded_image_regions(
        self,
        pdf_path: Path,
        page_number: int,
        fitz_page: object | None,
        blocks: list[tuple],
        text_dict_blocks: list[dict],
        page_text: str,
        page_metadata: dict[str, int | float | str],
    ) -> tuple[list[PDFRegion], list[tuple[float, float, float, float]]]:
        if fitz_page is None or fitz is None:
            return [], []

        page_rect = fitz_page.rect
        page_area = page_rect.width * page_rect.height
        seen: set[tuple[int, int, int, int]] = set()
        regions: list[PDFRegion] = []
        occupied_boxes: list[tuple[float, float, float, float]] = []

        for image_index, image_info in enumerate(fitz_page.get_images(full=True), start=1):
            xref = image_info[0]
            for rect in fitz_page.get_image_rects(xref):
                area_ratio = (rect.width * rect.height) / page_area if page_area else 0.0
                if area_ratio < 0.012:
                    continue

                rounded_key = tuple(int(value) for value in (rect.x0, rect.y0, rect.x1, rect.y1))
                if rounded_key in seen:
                    continue
                seen.add(rounded_key)

                caption, caption_rect = self._find_nearest_caption_info(blocks, rect)
                render_rect = self._extend_visual_rect_with_caption(rect, caption_rect)
                clip_path = self._render_clip(
                    fitz_page=fitz_page,
                    pdf_path=pdf_path,
                    page_number=page_number,
                    rect=render_rect,
                    clip_kind="images",
                    clip_index=len(regions) + 1,
                )
                if clip_path is None:
                    continue

                in_region_text = self._find_text_in_rect(blocks, render_rect)
                visual_features = self._analyze_clip(clip_path)
                raw_text = "\n".join(part for part in [caption, in_region_text] if part).strip()
                bbox = BoundingBox(
                    x0=float(render_rect.x0),
                    y0=float(render_rect.y0),
                    x1=float(render_rect.x1),
                    y1=float(render_rect.y1),
                )

                regions.append(
                    PDFRegion(
                        pdf_path=pdf_path,
                        page_number=page_number,
                        region_id=f"{pdf_path.stem}-page-{page_number}-image-{image_index}-{len(regions) + 1}",
                        source_kind="embedded_image",
                        bbox=bbox,
                        raw_text=raw_text,
                        image_path=clip_path,
                        metadata={
                            **page_metadata,
                            "region_kind": "visual",
                            "caption_hint": caption,
                            "caption_label": self._extract_caption_label(caption),
                            "in_region_text": in_region_text,
                            "source_kind": "embedded_image",
                            "area_ratio": round(area_ratio, 4),
                            "visual_features": visual_features,
                        },
                    )
                )
                occupied_boxes.append(
                    (float(render_rect.x0), float(render_rect.y0), float(render_rect.x1), float(render_rect.y1))
                )

        for block_index, block in enumerate(text_dict_blocks, start=1):
            if int(block.get("type", 0)) != 1:
                continue
            bbox_values = block.get("bbox")
            if not bbox_values or len(bbox_values) != 4:
                continue

            rect = fitz.Rect(*bbox_values)
            area_ratio = (rect.width * rect.height) / page_area if page_area else 0.0
            if area_ratio < 0.012:
                continue

            rounded_key = tuple(int(value) for value in (rect.x0, rect.y0, rect.x1, rect.y1))
            if rounded_key in seen:
                continue
            seen.add(rounded_key)

            caption, caption_rect = self._find_nearest_caption_info(blocks, rect)
            render_rect = self._extend_visual_rect_with_caption(rect, caption_rect)
            clip_path = self._render_clip(
                fitz_page=fitz_page,
                pdf_path=pdf_path,
                page_number=page_number,
                rect=render_rect,
                clip_kind="images",
                clip_index=len(regions) + 1,
            )
            if clip_path is None:
                continue

            in_region_text = self._find_text_in_rect(blocks, render_rect)
            visual_features = self._analyze_clip(clip_path)
            raw_text = "\n".join(part for part in [caption, in_region_text] if part).strip()
            bbox = BoundingBox(
                x0=float(render_rect.x0),
                y0=float(render_rect.y0),
                x1=float(render_rect.x1),
                y1=float(render_rect.y1),
            )

            regions.append(
                PDFRegion(
                    pdf_path=pdf_path,
                    page_number=page_number,
                    region_id=f"{pdf_path.stem}-page-{page_number}-image-block-{block_index}",
                    source_kind="embedded_image",
                    bbox=bbox,
                    raw_text=raw_text,
                    image_path=clip_path,
                    metadata={
                        **page_metadata,
                        "region_kind": "visual",
                        "caption_hint": caption,
                        "caption_label": self._extract_caption_label(caption),
                        "in_region_text": in_region_text,
                        "source_kind": "embedded_image",
                        "area_ratio": round(area_ratio, 4),
                        "visual_features": visual_features,
                        "image_block_source": "text_dict_block",
                    },
                )
            )
            occupied_boxes.append(
                (float(render_rect.x0), float(render_rect.y0), float(render_rect.x1), float(render_rect.y1))
            )

        return regions, occupied_boxes

    def _build_drawing_regions(
        self,
        pdf_path: Path,
        page_number: int,
        fitz_page: object | None,
        blocks: list[tuple],
        page_text: str,
        page_metadata: dict[str, int | float | str],
        existing_boxes: list[tuple[float, float, float, float]],
    ) -> tuple[list[PDFRegion], list[tuple[float, float, float, float]]]:
        if fitz_page is None or fitz is None:
            return [], []

        page_rect = fitz_page.rect
        page_area = page_rect.width * page_rect.height
        rects: list[object] = []

        for drawing in fitz_page.get_drawings():
            rect = drawing.get("rect")
            if rect is None:
                continue
            if rect.width < 35 or rect.height < 35:
                continue
            if (rect.width * rect.height) / page_area < 0.015:
                continue
            if self._overlaps_known_box(rect, existing_boxes):
                continue
            rects.append(rect)

        merged_rects = self._merge_rects(rects)
        regions: list[PDFRegion] = []
        occupied_boxes: list[tuple[float, float, float, float]] = []

        for cluster_index, rect in enumerate(merged_rects, start=1):
            caption, caption_rect = self._find_nearest_caption_info(blocks, rect)
            render_rect = self._extend_visual_rect_with_caption(rect, caption_rect)
            in_region_text = self._find_text_in_rect(blocks, render_rect)

            # Reine Deko-Linien oder Randboxen wollen wir nicht als Figur behandeln.
            if not caption and not in_region_text:
                continue

            clip_path = self._render_clip(
                fitz_page=fitz_page,
                pdf_path=pdf_path,
                page_number=page_number,
                rect=render_rect,
                clip_kind="drawings",
                clip_index=cluster_index,
            )
            if clip_path is None:
                continue

            visual_features = self._analyze_clip(clip_path)
            raw_text = "\n".join(part for part in [caption, in_region_text] if part).strip()
            bbox = BoundingBox(
                x0=float(render_rect.x0),
                y0=float(render_rect.y0),
                x1=float(render_rect.x1),
                y1=float(render_rect.y1),
            )

            regions.append(
                PDFRegion(
                    pdf_path=pdf_path,
                    page_number=page_number,
                    region_id=f"{pdf_path.stem}-page-{page_number}-drawing-{cluster_index}",
                    source_kind="vector_drawing",
                    bbox=bbox,
                    raw_text=raw_text,
                    image_path=clip_path,
                    metadata={
                        **page_metadata,
                        "region_kind": "visual",
                        "caption_hint": caption,
                        "caption_label": self._extract_caption_label(caption),
                        "in_region_text": in_region_text,
                        "source_kind": "vector_drawing",
                            "area_ratio": round((render_rect.width * render_rect.height) / page_area, 4),
                            "visual_features": visual_features,
                        },
                    )
                )
            occupied_boxes.append(
                (float(render_rect.x0), float(render_rect.y0), float(render_rect.x1), float(render_rect.y1))
            )

        return regions, occupied_boxes

    def _build_text_and_equation_regions(
        self,
        pdf_path: Path,
        page_number: int,
        fitz_page: object | None,
        blocks: list[tuple],
        page_text: str,
        page_metadata: dict[str, int | float | str],
        occupied_boxes: list[tuple[float, float, float, float]],
    ) -> list[PDFRegion]:
        if fitz_page is None or fitz is None:
            return self._build_fallback_text_regions(
                pdf_path=pdf_path,
                page_number=page_number,
                page_text=page_text,
                page_metadata=page_metadata,
            )

        regions: list[PDFRegion] = []

        for block_index, block in enumerate(blocks, start=1):
            x0, y0, x1, y1, text, *_rest = block
            lines = self._normalize_lines(str(text))
            if not lines:
                continue

            rect = fitz.Rect(x0, y0, x1, y1)
            joined_text = "\n".join(lines)
            is_caption = self._looks_like_caption(joined_text)

            # Text innerhalb einer Bild- oder Tabellenflaeche fuehrt schnell zu
            # Doppelklassifikation. Captions duerfen aber bleiben.
            if not is_caption and self._overlaps_known_box(rect, occupied_boxes, overlap_threshold=0.55):
                continue

            reaction_lines: list[str] = []
            equation_lines: list[str] = []
            text_lines: list[str] = []

            for line in lines:
                if self._is_reaction_equation_line(line):
                    reaction_lines.append(line)
                    continue
                if self._is_equation_line(line):
                    equation_lines.append(line)
                    continue
                text_lines.append(line)

            bbox = BoundingBox(x0=float(x0), y0=float(y0), x1=float(x1), y1=float(y1))

            if reaction_lines:
                regions.append(
                    PDFRegion(
                        pdf_path=pdf_path,
                        page_number=page_number,
                        region_id=f"{pdf_path.stem}-page-{page_number}-block-{block_index}-reaction",
                        source_kind="equation_block",
                        bbox=bbox,
                        raw_text="\n".join(reaction_lines),
                        metadata={
                            **page_metadata,
                            "region_kind": "reaction_equation",
                            "caption_hint": joined_text if is_caption else "",
                            "source_kind": "equation_block",
                        },
                    )
                )

            if equation_lines:
                regions.append(
                    PDFRegion(
                        pdf_path=pdf_path,
                        page_number=page_number,
                        region_id=f"{pdf_path.stem}-page-{page_number}-block-{block_index}-equation",
                        source_kind="equation_block",
                        bbox=bbox,
                        raw_text="\n".join(equation_lines),
                        metadata={
                            **page_metadata,
                            "region_kind": "equation",
                            "caption_hint": joined_text if is_caption else "",
                            "source_kind": "equation_block",
                        },
                    )
                )

            compact_text_lines = [line for line in text_lines if len(line) >= 2]
            if compact_text_lines:
                regions.append(
                    PDFRegion(
                        pdf_path=pdf_path,
                        page_number=page_number,
                        region_id=f"{pdf_path.stem}-page-{page_number}-block-{block_index}-text",
                        source_kind="text_block",
                        bbox=bbox,
                        raw_text="\n".join(compact_text_lines),
                        metadata={
                            **page_metadata,
                            "region_kind": "text",
                            "is_caption_block": is_caption,
                            "caption_label": self._extract_caption_label(joined_text) if is_caption else "",
                            "source_kind": "text_block",
                        },
                    )
                )

        return regions

    def _build_fallback_text_regions(
        self,
        pdf_path: Path,
        page_number: int,
        page_text: str,
        page_metadata: dict[str, int | float | str],
    ) -> list[PDFRegion]:
        if not page_text.strip():
            return []

        reaction_lines = [line for line in self._normalize_lines(page_text) if self._is_reaction_equation_line(line)]
        equation_lines = [line for line in self._normalize_lines(page_text) if self._is_equation_line(line)]
        text_lines = [
            line
            for line in self._normalize_lines(page_text)
            if line not in reaction_lines and line not in equation_lines
        ]

        regions: list[PDFRegion] = []
        if reaction_lines:
            regions.append(
                PDFRegion(
                    pdf_path=pdf_path,
                    page_number=page_number,
                    region_id=f"{pdf_path.stem}-page-{page_number}-reaction",
                    source_kind="equation_block",
                    raw_text="\n".join(reaction_lines),
                    metadata={**page_metadata, "region_kind": "reaction_equation", "source_kind": "equation_block"},
                )
            )
        if equation_lines:
            regions.append(
                PDFRegion(
                    pdf_path=pdf_path,
                    page_number=page_number,
                    region_id=f"{pdf_path.stem}-page-{page_number}-equation",
                    source_kind="equation_block",
                    raw_text="\n".join(equation_lines),
                    metadata={**page_metadata, "region_kind": "equation", "source_kind": "equation_block"},
                )
            )
        if text_lines:
            regions.append(
                PDFRegion(
                    pdf_path=pdf_path,
                    page_number=page_number,
                    region_id=f"{pdf_path.stem}-page-{page_number}-text",
                    source_kind="text_block",
                    raw_text="\n".join(text_lines),
                    metadata={**page_metadata, "region_kind": "text", "source_kind": "text_block"},
                )
            )
        return regions

    def _collect_page_metadata(
        self,
        plumber_page: pdfplumber.page.Page,
        fitz_page: object | None,
        raw_text: str,
    ) -> dict[str, int | float | str]:
        words = plumber_page.extract_words() or []
        if fitz_page is not None:
            images = fitz_page.get_images(full=True)
            drawings = fitz_page.get_drawings()
            text_blocks = fitz_page.get_text("blocks")
        else:
            images = []
            drawings = []
            text_blocks = []

        return {
            "char_count": len(raw_text),
            "word_count": len(words),
            "line_count": len([line for line in raw_text.splitlines() if line.strip()]),
            "page_width": int(plumber_page.width),
            "page_height": int(plumber_page.height),
            "image_count": len(images),
            "drawing_count": len(drawings),
            "text_block_count": len(text_blocks),
        }

    def _clean_table(self, table: list[list[str | None]]) -> list[list[str]]:
        cleaned_rows: list[list[str]] = []
        for row in table:
            cleaned_row = [(cell or "").strip() for cell in row]
            if any(cell for cell in cleaned_row):
                cleaned_rows.append(cleaned_row)
        return cleaned_rows

    def _validate_table(self, table: list[list[str]]) -> dict[str, int | float | bool]:
        row_count = len(table)
        column_count = max((len(row) for row in table), default=0)
        cell_count = max(row_count * column_count, 1)
        non_empty_count = sum(1 for row in table for cell in row if cell.strip())
        fill_ratio = non_empty_count / cell_count
        header = table[0] if table else []
        header_fill_ratio = (
            sum(1 for cell in header if cell.strip()) / max(len(header), 1)
            if header
            else 0.0
        )

        is_valid = (
            row_count >= 2
            and column_count >= 2
            and fill_ratio >= 0.30
            and non_empty_count >= 4
        )

        return {
            "row_count": row_count,
            "column_count": column_count,
            "fill_ratio": round(fill_ratio, 3),
            "header_fill_ratio": round(header_fill_ratio, 3),
            "is_valid": is_valid,
        }

    def _table_to_text(self, table: list[list[str]]) -> str:
        return "\n".join(" | ".join(row) for row in table)

    def _normalize_lines(self, text: str) -> list[str]:
        normalized: list[str] = []
        for line in text.splitlines():
            cleaned = " ".join(line.split()).strip()
            if cleaned:
                normalized.append(cleaned)
        return normalized

    def _is_reaction_equation_line(self, line: str) -> bool:
        lowered = line.lower().strip()
        if not lowered or lowered.startswith(("figure", "fig.", "table")):
            return False

        arrow_match = re.search(r"(<->|⇌|->|→|←|=>)", line)
        if not arrow_match:
            return False

        chemical_tokens = re.findall(
            r"(?:[A-Z][a-z]?\d*(?:\([a-z]+\))?(?:\d*[+-]|[+-]\d*)?|e-)",
            line,
        )
        return len(chemical_tokens) >= 3

    def _is_equation_line(self, line: str) -> bool:
        lowered = line.lower().strip()
        if not lowered or lowered.startswith(("figure", "fig.", "table")):
            return False
        if self._is_reaction_equation_line(line):
            return False
        if lowered.startswith(("when ", "where ", "with ", "for ", "thus ", "and ", "or ", "if ")):
            return False

        words = re.findall(r"[A-Za-z]+", line)
        symbol_count = sum(1 for character in line if character in "=+-*/^()[]{}<>|")
        digit_count = sum(1 for character in line if character.isdigit())
        ends_with_equation_number = bool(re.search(r"\(\d+\)\s*$", line))
        has_formula_tokens = bool(
            re.search(r"[A-Za-z]\s*=\s*|[A-Za-z0-9]\([A-Za-z0-9]\)|[A-Za-z]+_[A-Za-z0-9]+", line)
        )
        long_sentence = len(words) > 8 and (line.endswith(".") or "," in line)
        mostly_plain_words = len(words) > 10 and symbol_count < 2

        if long_sentence or mostly_plain_words:
            return False

        if re.fullmatch(r"\(\d+\)", line.strip()):
            return False

        return (
            (symbol_count >= 2 and digit_count >= 1 and len(words) <= 12)
            or (ends_with_equation_number and (symbol_count >= 2 or has_formula_tokens))
            or (has_formula_tokens and symbol_count >= 2 and len(words) <= 10)
        )

    def _looks_like_caption(self, text: str) -> bool:
        compact = " ".join(text.split()).lower()
        return bool(re.match(r"^(figure|fig\.|table)\s*[a-z0-9]+", compact))

    def _extract_caption_label(self, caption: str) -> str:
        match = re.search(r"\b(figure|fig\.|table)\s*([a-z0-9]+)\b", caption.lower())
        if not match:
            return ""
        label_name = "figure" if match.group(1).startswith("fig") else match.group(1)
        return f"{label_name}-{match.group(2)}"

    def _find_caption_near_keyword(self, raw_text: str, keyword: str, index: int) -> str:
        pattern = re.compile(rf"({keyword}\s*{index}\b.*)", re.IGNORECASE)
        for line in raw_text.splitlines():
            compact = " ".join(line.split()).strip()
            match = pattern.search(compact)
            if match:
                return match.group(1).strip()
        return ""

    def _find_nearest_caption(
        self,
        blocks: list[tuple],
        rect: object,
        allowed_prefixes: tuple[str, ...] = ("figure", "fig.", "table"),
    ) -> str:
        caption, _caption_rect = self._find_nearest_caption_info(
            blocks=blocks,
            rect=rect,
            allowed_prefixes=allowed_prefixes,
        )
        return caption

    def _find_nearest_caption_info(
        self,
        blocks: list[tuple],
        rect: object,
        allowed_prefixes: tuple[str, ...] = ("figure", "fig.", "table"),
    ) -> tuple[str, object | None]:
        candidate_caption = ""
        candidate_rect = None
        best_distance = float("inf")

        for block in blocks:
            x0, y0, x1, y1, text, *_rest = block
            cleaned = " ".join(str(text).split())
            if not cleaned or not self._looks_like_caption(cleaned):
                continue
            lowered = cleaned.lower()
            if not lowered.startswith(allowed_prefixes):
                continue

            vertical_distance = min(abs(y0 - rect.y1), abs(rect.y0 - y1))
            horizontal_overlap = not (x1 < rect.x0 or x0 > rect.x1)
            if horizontal_overlap and vertical_distance < 120 and vertical_distance < best_distance:
                best_distance = vertical_distance
                candidate_caption = cleaned
                candidate_rect = fitz.Rect(x0, y0, x1, y1) if fitz is not None else None

        return candidate_caption, candidate_rect

    def _extend_visual_rect_with_caption(self, rect: object, caption_rect: object | None) -> object:
        if fitz is None or caption_rect is None:
            return rect
        if abs(caption_rect.y0 - rect.y1) > 140 and abs(rect.y0 - caption_rect.y1) > 140:
            return rect
        return fitz.Rect(rect) | fitz.Rect(caption_rect)

    def _find_text_in_rect(self, blocks: list[tuple], rect: object, margin: float = 4.0) -> str:
        if fitz is None:
            return ""

        expanded = fitz.Rect(rect.x0 - margin, rect.y0 - margin, rect.x1 + margin, rect.y1 + margin)
        snippets: list[str] = []

        for block in blocks:
            x0, y0, x1, y1, text, *_rest = block
            block_rect = fitz.Rect(x0, y0, x1, y1)
            if not expanded.intersects(block_rect):
                continue
            cleaned = " ".join(str(text).split())
            if cleaned:
                snippets.append(cleaned)

        return "\n".join(dict.fromkeys(snippets))

    def _merge_rects(self, rects: list[object]) -> list[object]:
        if fitz is None:
            return rects

        merged: list[object] = []
        for rect in rects:
            expanded = fitz.Rect(rect.x0 - 10, rect.y0 - 10, rect.x1 + 10, rect.y1 + 10)
            matched_index: int | None = None
            for index, existing in enumerate(merged):
                if existing.intersects(expanded) or self._rect_distance(existing, expanded) < 30:
                    matched_index = index
                    break

            if matched_index is None:
                merged.append(fitz.Rect(expanded))
            else:
                merged[matched_index] = merged[matched_index] | expanded

        return merged

    def _rect_distance(self, rect_a: object, rect_b: object) -> float:
        dx = max(rect_a.x0 - rect_b.x1, rect_b.x0 - rect_a.x1, 0)
        dy = max(rect_a.y0 - rect_b.y1, rect_b.y0 - rect_a.y1, 0)
        return math.sqrt(dx * dx + dy * dy)

    def _overlaps_known_box(
        self,
        rect: object,
        boxes: list[tuple[float, float, float, float]],
        overlap_threshold: float = 0.15,
    ) -> bool:
        if fitz is None:
            return False

        rect_area = max(rect.width * rect.height, 1)
        for box in boxes:
            known_rect = fitz.Rect(*box)
            intersection = known_rect & rect
            if intersection.is_empty:
                continue
            overlap_ratio = (intersection.width * intersection.height) / rect_area
            if overlap_ratio >= overlap_threshold:
                return True
        return False

    def _render_clip(
        self,
        fitz_page: object,
        pdf_path: Path,
        page_number: int,
        rect: object,
        clip_kind: str,
        clip_index: int,
    ) -> Path | None:
        if fitz is None:
            return None

        clip_dir = self.output_dir / "clips" / clip_kind / pdf_path.stem
        clip_dir.mkdir(parents=True, exist_ok=True)

        page_rect = fitz_page.rect
        clip_rect = fitz.Rect(rect.x0 - 6, rect.y0 - 6, rect.x1 + 6, rect.y1 + 6) & page_rect
        if clip_rect.width <= 2 or clip_rect.height <= 2:
            return None

        clip_path = clip_dir / f"page_{page_number}_{clip_kind}_{clip_index}.png"
        try:
            pix = fitz_page.get_pixmap(clip=clip_rect, dpi=220)
            pix.save(clip_path)
        except Exception:
            return None

        Image.open(clip_path).close()
        return clip_path

    def _analyze_clip(self, clip_path: Path) -> dict[str, float | int]:
        metrics: dict[str, float | int] = {}

        with Image.open(clip_path) as image:
            rgb = image.convert("RGB")
            stat = ImageStat.Stat(rgb)
            metrics.update(
                {
                    "width": int(rgb.width),
                    "height": int(rgb.height),
                    "aspect_ratio": round(rgb.width / max(rgb.height, 1), 3),
                    "pixel_stddev": round(sum(stat.stddev) / max(len(stat.stddev), 1), 3),
                }
            )

        if cv2 is None:
            return metrics

        image = cv2.imread(str(clip_path))
        if image is None:
            return metrics

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 180)
        edge_density = float((edges > 0).sum()) / max(edges.size, 1)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=math.pi / 180,
            threshold=35,
            minLineLength=max(25, min(image.shape[0], image.shape[1]) // 5),
            maxLineGap=8,
        )

        horizontal_line_count = 0
        vertical_line_count = 0
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                dx = abs(x2 - x1)
                dy = abs(y2 - y1)
                if dx > dy * 3:
                    horizontal_line_count += 1
                elif dy > dx * 3:
                    vertical_line_count += 1

        _, thresholded = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY_INV)
        contours, _hierarchy = cv2.findContours(
            thresholded,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        rectangular_contour_count = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 200:
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            approximation = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
            if len(approximation) == 4:
                rectangular_contour_count += 1

        metrics.update(
            {
                "edge_density": round(edge_density, 4),
                "horizontal_line_count": int(horizontal_line_count),
                "vertical_line_count": int(vertical_line_count),
                "rectangular_contour_count": int(rectangular_contour_count),
            }
        )
        return metrics
