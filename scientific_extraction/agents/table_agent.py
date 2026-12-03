from __future__ import annotations

import csv
from typing import Any
from pathlib import Path
import re

import pdfplumber

from scientific_extraction.agents.base import BaseExtractionAgent
from scientific_extraction.schemas import ContentFormat, ExtractionResult, PDFRegion


class TableExtractionAgent(BaseExtractionAgent):
    agent_name = "table_extraction_agent"

    def extract(self, region: PDFRegion) -> ExtractionResult:
        """
        Extrahiert Tabellendaten moeglichst robust.

        Bevor erneut ins PDF gegangen wird, nutzen wir zuerst die Daten,
        die der Loader bereits vorbereitet hat.
        """
        table_data = region.metadata.get("table_data")

        if not table_data:
            table_data = self._fallback_load_table(region)

        cleaned_table = self._clean_table(table_data)
        validation = self._validate_table(cleaned_table)
        header, normalized_rows = self._normalize_table_for_output(cleaned_table)
        table_preview = self._build_table_preview(header, normalized_rows)
        row_count = int(validation["row_count"])
        column_count = int(validation["column_count"])
        caption = str(region.metadata.get("caption_hint", "")).strip()
        title = caption or f"table-page-{region.page_number}"
        csv_path = self._write_table_asset(
            region,
            title,
            header if validation["is_valid"] else [],
            normalized_rows if validation["is_valid"] else [],
        )

        return ExtractionResult(
            **self._common_result_kwargs(region),
            detected_format=ContentFormat.TABLE,
            title=title,
            caption=caption,
            summary=f"Tabelle mit ca. {row_count} Zeilen und {column_count} Spalten erkannt.",
            raw_content=table_preview,
            structured_data={
                "row_count": row_count,
                "column_count": column_count,
                "fill_ratio": validation["fill_ratio"],
                "header_fill_ratio": validation["header_fill_ratio"],
                "header": header,
                "preview_rows": table_preview[:5],
                "table_index": region.metadata.get("table_index", 1),
            },
            asset_paths=[str(csv_path)] if csv_path else [],
            confidence=0.92 if validation["is_valid"] else 0.25,
            notes=[
                "Tabellenvorschau wurde als Records-Struktur gespeichert.",
                "Schwache oder fast leere Tabellen werden nicht als CSV exportiert.",
                "Bei zusammengefuehrten Zellen kann manuelle Nacharbeit noetig sein.",
            ],
        )

    def _fallback_load_table(self, region: PDFRegion) -> list[list[str | None]]:
        """
        Falls der Loader keine Tabelle mitgegeben hat, versuchen wir sie
        direkt aus der Seite nachzuladen.
        """
        with pdfplumber.open(region.pdf_path) as pdf:
            page = pdf.pages[region.page_number - 1]
            tables = page.extract_tables() or []

        table_index = int(region.metadata.get("table_index", 1)) - 1
        if 0 <= table_index < len(tables):
            return tables[table_index]
        return []

    def _build_table_preview(self, header: list[str], rows: list[list[str]]) -> list[dict[str, Any]]:
        if not header or not rows:
            return []

        preview_rows: list[dict[str, Any]] = []
        for row in rows:
            padded_row = row + [""] * max(0, len(header) - len(row))
            preview_rows.append(dict(zip(header, padded_row)))
        return preview_rows

    def _clean_table(self, table_data: list[list[str | None]] | None) -> list[list[str]]:
        cleaned_rows: list[list[str]] = []
        for row in table_data or []:
            cleaned_row = [(cell or "").strip() for cell in row]
            if any(cell for cell in cleaned_row):
                cleaned_rows.append(cleaned_row)
        return cleaned_rows

    def _validate_table(self, table_data: list[list[str]]) -> dict[str, int | float | bool]:
        row_count = len(table_data)
        column_count = max((len(row) for row in table_data), default=0)
        cell_count = max(row_count * column_count, 1)
        non_empty_count = sum(1 for row in table_data for cell in row if cell.strip())
        fill_ratio = non_empty_count / cell_count
        header = table_data[0] if table_data else []
        header_fill_ratio = (
            sum(1 for cell in header if cell.strip()) / max(len(header), 1)
            if header
            else 0.0
        )
        is_valid = row_count >= 2 and column_count >= 2 and fill_ratio >= 0.30 and non_empty_count >= 4
        return {
            "row_count": row_count,
            "column_count": column_count,
            "fill_ratio": round(fill_ratio, 3),
            "header_fill_ratio": round(header_fill_ratio, 3),
            "is_valid": is_valid,
        }

    def _normalize_table_for_output(self, table_data: list[list[str]]) -> tuple[list[str], list[list[str]]]:
        if not table_data:
            return [], []

        max_columns = max((len(row) for row in table_data), default=0)
        padded_rows = [row + [""] * max(0, max_columns - len(row)) for row in table_data]
        raw_header = padded_rows[0] if padded_rows else []
        if self._looks_like_data_row(raw_header):
            header = [f"column_{index + 1}" for index in range(max_columns)]
            rows = [row[:max_columns] for row in padded_rows]
        else:
            header = self._build_unique_header(raw_header, max_columns)
            rows = [row[:max_columns] for row in padded_rows[1:]]
        return header, rows

    def _build_unique_header(self, raw_header: list[str], max_columns: int) -> list[str]:
        header: list[str] = []
        seen: dict[str, int] = {}
        for column_index in range(max_columns):
            raw_value = raw_header[column_index] if column_index < len(raw_header) else ""
            candidate = raw_value.strip() if raw_value else ""
            if not candidate:
                candidate = f"column_{column_index + 1}"
            candidate = re.sub(r"\s+", " ", candidate)
            slug = candidate.lower()
            seen[slug] = seen.get(slug, 0) + 1
            if seen[slug] > 1:
                candidate = f"{candidate}_{seen[slug]}"
            header.append(candidate)
        return header

    def _looks_like_data_row(self, row: list[str]) -> bool:
        if not row:
            return True
        non_empty = [cell.strip() for cell in row if cell.strip()]
        if not non_empty:
            return True
        numeric_like = 0
        for cell in non_empty:
            normalized = cell.replace(",", ".").replace(" ", "")
            if re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", normalized):
                numeric_like += 1
        return numeric_like / max(len(non_empty), 1) >= 0.6

    def _write_table_asset(
        self,
        region: PDFRegion,
        title: str,
        header: list[str],
        rows: list[list[str]],
    ) -> Path | None:
        if not header:
            return None

        generated_name = self.asset_manager.generate_name(
            format_name="table",
            pdf_stem=region.pdf_path.stem,
            page_number=region.page_number,
            seed_text=title or region.raw_text or "",
            fallback_parts=[f"table-{region.metadata.get('table_index', 1)}"],
        )
        asset_path = self.asset_manager.make_asset_path(
            format_name="tables",
            pdf_stem=region.pdf_path.stem,
            generated_name=generated_name,
            suffix=".csv",
        )

        with asset_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            for row in rows:
                padded_row = row + [""] * max(0, len(header) - len(row))
                writer.writerow(padded_row[: len(header)])
        return asset_path
