from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from scientific_extraction.llm_client import LLMClient
from scientific_extraction.schemas import ContentFormat, ExtractionResult, UnifiedKnowledgeRecord


class KnowledgeBaseBuilder:
    """
    Baut aus den Extraktionsresultaten einen vereinheitlichten Datensatz.

    Dieser Datensatz ist die Bruecke zwischen:
    - Roh-Extraktion
    - Vergleichbarkeit ueber mehrere Paper
    - spaeterer UI-Abfrage
    - optionaler LLM-Zusammenfassung
    """

    def __init__(self, output_dir: Path, llm_client: LLMClient | None = None) -> None:
        self.output_dir = output_dir
        self.llm_client = llm_client

    def build_and_write(self, results: list[ExtractionResult]) -> dict[str, Any]:
        records = [self._build_record(result) for result in results if result.detected_format != ContentFormat.UNKNOWN]
        document_payload = self._build_document_payload(records)
        corpus_summary = self._build_corpus_summary(records)

        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "record_count": len(records),
            "documents": document_payload,
            "corpus_summary": corpus_summary,
            "records": [record.model_dump(mode="json") for record in records],
        }

        knowledge_base_path = self.output_dir / "knowledge_base.json"
        knowledge_base_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        query_index_payload = {
            "generated_at": payload["generated_at"],
            "record_count": len(records),
            "records": [
                {
                    "record_id": record.record_id,
                    "pdf_name": record.pdf_name,
                    "page_number": record.page_number,
                    "detected_format": record.detected_format.value,
                    "title": record.title,
                    "summary": record.summary,
                    "query_text": record.query_text,
                    "normalized_entities": record.normalized_entities,
                    "chemicals": record.chemicals,
                    "materials": record.materials,
                    "references": record.references,
                    "asset_paths": record.asset_paths,
                }
                for record in records
            ],
        }
        (self.output_dir / "query_index.json").write_text(
            json.dumps(query_index_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        return payload

    def _build_record(self, result: ExtractionResult) -> UnifiedKnowledgeRecord:
        raw_text = self._stringify(result.raw_content)
        source_text = " ".join(
            part
            for part in [result.title, result.caption, result.summary, raw_text, result.latex or ""]
            if part
        )
        structured = result.structured_data or {}
        chemicals = self._collect_chemicals(
            structured.get("chemicals"),
            structured.get("species"),
            self._extract_chemical_mentions(source_text),
        )
        materials = self._collect_strings(
            structured.get("materials"),
            self._extract_material_mentions(source_text),
        )
        measurements = self._extract_measurements(source_text)
        normalized_entities = self._collect_strings(
            chemicals,
            materials,
            structured.get("keywords"),
            structured.get("methods"),
            structured.get("variable_candidates"),
            structured.get("chart_terms"),
            structured.get("drawing_terms"),
        )

        comparable_dimensions = self._extract_comparable_dimensions(result)
        query_text = " ".join(
            part
            for part in [
                source_text,
                " ".join(normalized_entities),
                " ".join(f"{measurement['value']} {measurement['unit']}" for measurement in measurements),
            ]
            if part
        )

        bbox = result.bbox.model_dump() if result.bbox is not None else None
        record_id = f"{result.pdf_path.stem}:{result.page_number}:{result.region_id}"

        return UnifiedKnowledgeRecord(
            record_id=record_id,
            pdf_name=result.pdf_path.name,
            pdf_path=result.pdf_path,
            page_number=result.page_number,
            region_id=result.region_id,
            detected_format=result.detected_format,
            source_kind=result.source_kind,
            title=result.title,
            caption=result.caption,
            summary=result.summary,
            query_text=query_text,
            normalized_entities=normalized_entities,
            chemicals=chemicals,
            materials=materials,
            measurements=measurements,
            comparable_dimensions=comparable_dimensions,
            latex=result.latex,
            asset_paths=result.asset_paths,
            references={
                "pdf_path": str(result.pdf_path),
                "page_number": result.page_number,
                "region_id": result.region_id,
                "source_kind": result.source_kind,
                "bbox": bbox,
                "asset_paths": result.asset_paths,
            },
        )

    def _build_document_payload(self, records: list[UnifiedKnowledgeRecord]) -> list[dict[str, Any]]:
        grouped: dict[str, list[UnifiedKnowledgeRecord]] = defaultdict(list)
        for record in records:
            grouped[record.pdf_name].append(record)

        payload: list[dict[str, Any]] = []
        for pdf_name, document_records in sorted(grouped.items()):
            format_counts = Counter(record.detected_format.value for record in document_records)
            top_entities = Counter(entity for record in document_records for entity in record.normalized_entities)
            summary = self._build_local_document_summary(pdf_name, document_records, format_counts, top_entities)

            llm_summary = None
            if self.llm_client is not None:
                llm_summary = self.llm_client.summarize_document(
                    pdf_name=pdf_name,
                    records=[
                        {
                            "page_number": record.page_number,
                            "format": record.detected_format.value,
                            "title": record.title,
                            "summary": record.summary,
                            "chemicals": record.chemicals,
                            "materials": record.materials,
                            "measurements": record.measurements[:5],
                        }
                        for record in document_records
                    ],
                )

            payload.append(
                {
                    "pdf_name": pdf_name,
                    "pdf_path": str(document_records[0].pdf_path),
                    "record_count": len(document_records),
                    "format_counts": dict(format_counts),
                    "top_entities": [entity for entity, _count in top_entities.most_common(15)],
                    "summary": summary,
                    "llm_summary": llm_summary,
                }
            )
        return payload

    def _build_local_document_summary(
        self,
        pdf_name: str,
        records: list[UnifiedKnowledgeRecord],
        format_counts: Counter[str],
        top_entities: Counter[str],
    ) -> str:
        format_bits = ", ".join(f"{name}: {count}" for name, count in format_counts.most_common())
        top_clean_entities = [entity for entity, _count in top_entities.most_common(6) if self._is_meaningful_entity(entity)]
        if top_clean_entities:
            return (
                f"{pdf_name} contains {len(records)} extracted regions. "
                f"The dominant record types are {format_bits}. "
                f"Frequently recurring topics include {', '.join(top_clean_entities)}."
            )
        return f"{pdf_name} contains {len(records)} extracted regions. The dominant record types are {format_bits}."

    def _build_corpus_summary(self, records: list[UnifiedKnowledgeRecord]) -> dict[str, Any]:
        format_counts = Counter(record.detected_format.value for record in records)
        chemicals = Counter(chemical for record in records for chemical in record.chemicals)
        materials = Counter(material for record in records for material in record.materials)
        return {
            "document_count": len({record.pdf_name for record in records}),
            "format_counts": dict(format_counts),
            "top_chemicals": [chemical for chemical, _count in chemicals.most_common(20)],
            "top_materials": [material for material, _count in materials.most_common(20)],
        }

    def _extract_comparable_dimensions(self, result: ExtractionResult) -> dict[str, Any]:
        structured = result.structured_data or {}
        if result.detected_format == ContentFormat.TABLE:
            return {
                "row_count": structured.get("row_count", 0),
                "column_count": structured.get("column_count", 0),
                "header": structured.get("header", []),
            }
        if result.detected_format == ContentFormat.CHART:
            return {
                "chart_terms": structured.get("chart_terms", []),
                "axis_score": structured.get("axis_score", 0),
                "numeric_tokens": structured.get("numeric_tokens", []),
            }
        if result.detected_format == ContentFormat.DRAWING:
            return {
                "drawing_terms": structured.get("drawing_terms", []),
                "large_shape_count": structured.get("large_shape_count", 0),
            }
        if result.detected_format == ContentFormat.IMAGE:
            return {
                "width": structured.get("width", 0),
                "height": structured.get("height", 0),
                "pixel_stddev": structured.get("pixel_stddev", structured.get("mean_red", 0)),
            }
        if result.detected_format == ContentFormat.EQUATION:
            return {
                "variables": structured.get("variable_candidates", []),
            }
        if result.detected_format == ContentFormat.REACTION_EQUATION:
            return {
                "species": structured.get("species", []),
                "arrow_types": structured.get("arrow_types", []),
            }
        return {
            "keywords": structured.get("keywords", []),
            "methods": structured.get("methods", []),
        }

    def _extract_measurements(self, text: str) -> list[dict[str, str]]:
        pattern = re.compile(
            r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>mA|A|mV|V|Hz|kHz|MHz|s|min|h|wt\.?\s*%|%|mm|cm|nm|um|μm|g|kg|mol/L|M|ppm|MPa|GPa|ohm|Ω|C|K)\b",
            flags=re.IGNORECASE,
        )
        measurements: list[dict[str, str]] = []
        for match in pattern.finditer(text):
            start = max(match.start() - 35, 0)
            context = text[start : match.end() + 35].strip()
            measurements.append(
                {
                    "value": match.group("value"),
                    "unit": match.group("unit"),
                    "context": context,
                }
            )
        return measurements[:20]

    def _extract_chemical_mentions(self, text: str) -> list[str]:
        candidates = {
            match
            for match in re.findall(
                r"\b(?:ethanol|methanol|acetone|water|NaOH|HCl|NaCl|H2SO4|CO2|O2|H2O|Fe2\+|Fe3\+|OH-|Cl-)\b",
                text,
                flags=re.IGNORECASE,
            )
        }
        formula_candidates = {
            match
            for match in re.findall(r"\b[A-Z][a-z]?\d?(?:[A-Z][a-z]?\d?)*(?:[+-]\d*)?\b", text)
            if any(character.isdigit() for character in match)
            and re.match(r"^(?:[A-Z][a-z]?\d*){2,}(?:[+-]\d*)?$", match)
        }
        combined = {self._canonicalize_chemical(candidate) for candidate in candidates | formula_candidates}
        return sorted(candidate for candidate in combined if candidate)

    def _extract_material_mentions(self, text: str) -> list[str]:
        candidates = {
            match.lower()
            for match in re.findall(
                r"\b(?:carbon steel|stainless steel|alloy|magnesium alloy|aluminum alloy|steel|seawater)\b",
                text,
                flags=re.IGNORECASE,
            )
        }
        return sorted(candidates)

    def _collect_strings(self, *values: Any) -> list[str]:
        items: set[str] = set()
        for value in values:
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, str) and item.strip():
                        cleaned = item.strip()
                        if self._is_meaningful_entity(cleaned):
                            items.add(cleaned)
            elif isinstance(value, str) and value.strip():
                cleaned = value.strip()
                if self._is_meaningful_entity(cleaned):
                    items.add(cleaned)
        return sorted(items)

    def _collect_chemicals(self, *values: Any) -> list[str]:
        items: dict[str, str] = {}
        for value in values:
            if isinstance(value, list):
                for item in value:
                    if not isinstance(item, str) or not item.strip():
                        continue
                    canonical = self._canonicalize_chemical(item)
                    if canonical:
                        items[canonical.lower()] = canonical
            elif isinstance(value, str) and value.strip():
                canonical = self._canonicalize_chemical(value)
                if canonical:
                    items[canonical.lower()] = canonical
        return list(items.values())

    def _canonicalize_chemical(self, text: str) -> str:
        cleaned = text.strip()
        if not cleaned:
            return ""

        cleaned = cleaned.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-"))
        cleaned = cleaned.replace("_", "")
        if re.fullmatch(r"[a-z][a-z0-9+\- ]+", cleaned.lower()) and any(character.isalpha() for character in cleaned):
            if cleaned.lower() in {"ethanol", "methanol", "acetone", "water"}:
                return cleaned.lower()

        tokens = re.findall(r"[A-Za-z][a-z]?|\d+|[+-]+", cleaned)
        if not tokens:
            return cleaned

        rebuilt: list[str] = []
        for token in tokens:
            if token.isdigit() or set(token) <= {"+", "-"}:
                rebuilt.append(token)
            elif len(token) == 1:
                rebuilt.append(token.upper())
            else:
                rebuilt.append(token[0].upper() + token[1:].lower())
        canonical = "".join(rebuilt)
        return canonical

    def _is_meaningful_entity(self, text: str) -> bool:
        lowered = text.strip().lower()
        if not lowered:
            return False
        if lowered in {
            "cm",
            "cm2",
            "cm3",
            "mm",
            "mm2",
            "mm3",
            "um",
            "nm",
            "wt",
            "wt%",
            "figure",
            "fig",
            "table",
            "page",
            "https",
            "http",
            "www",
            "com",
            "corros",
            "mater",
        }:
            return False
        if re.fullmatch(r"[0-9.]+", lowered):
            return False
        if re.fullmatch(r"[a-z]{1,2}\d+", lowered):
            return False
        if lowered.endswith(("corros", "mater")):
            return False
        return True

    def _stringify(self, raw_content: Any) -> str:
        if raw_content is None:
            return ""
        if isinstance(raw_content, str):
            return raw_content
        if isinstance(raw_content, list):
            return json.dumps(raw_content, ensure_ascii=False)
        if isinstance(raw_content, dict):
            return json.dumps(raw_content, ensure_ascii=False)
        return str(raw_content)


class QueryEngine:
    """
    Einfache lokale Suche ueber den vereinheitlichten Datensatz.

    Die UI nutzt diese Klasse direkt. Optional kann ein LLM die Treffer
    im zweiten Schritt zu einer Antwort verdichten.
    """

    stop_words = {
        "gib",
        "mir",
        "alle",
        "daten",
        "zu",
        "den",
        "die",
        "das",
        "in",
        "im",
        "auf",
        "papern",
        "papers",
        "paper",
        "and",
        "the",
        "for",
        "with",
        "from",
    }

    def __init__(self, knowledge_base_path: Path, llm_client: LLMClient | None = None) -> None:
        self.knowledge_base_path = knowledge_base_path
        self.llm_client = llm_client

    def load(self) -> dict[str, Any]:
        if not self.knowledge_base_path.exists():
            return {"records": [], "documents": [], "corpus_summary": {}}
        return json.loads(self.knowledge_base_path.read_text(encoding="utf-8"))

    def search(
        self,
        query: str,
        top_k: int = 8,
        formats: list[str] | None = None,
        documents: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        knowledge_base = self.load()
        records = knowledge_base.get("records", [])
        query_tokens = self._tokenize(query)
        lowered_query = query.lower().strip()

        scored_results: list[tuple[float, dict[str, Any]]] = []
        for record in records:
            if formats and record.get("detected_format") not in formats:
                continue
            if documents and record.get("pdf_name") not in documents:
                continue

            query_text = str(record.get("query_text", "")).lower()
            normalized_entities = [entity.lower() for entity in record.get("normalized_entities", [])]
            chemicals = [chemical.lower() for chemical in record.get("chemicals", [])]
            materials = [material.lower() for material in record.get("materials", [])]
            score = 0.0

            if lowered_query and lowered_query in query_text:
                score += 4.0

            for token in query_tokens:
                if token in chemicals:
                    score += 4.0
                elif token in materials:
                    score += 3.5
                elif token in normalized_entities:
                    score += 3.0
                elif re.search(rf"\b{re.escape(token)}\b", query_text):
                    score += 2.0
                elif token in query_text:
                    score += 1.0

            if score > 0:
                scored_results.append((score, record))

        scored_results.sort(
            key=lambda item: (
                -item[0],
                item[1].get("pdf_name", ""),
                item[1].get("page_number", 0),
            )
        )
        return [record for _score, record in scored_results[:top_k]]

    def answer(
        self,
        query: str,
        top_k: int = 8,
        formats: list[str] | None = None,
        documents: list[str] | None = None,
    ) -> dict[str, Any]:
        matches = self.search(query=query, top_k=top_k, formats=formats, documents=documents)
        document_priority = self._rank_documents(matches)
        llm_answer = self.llm_client.answer_query(query, matches) if self.llm_client is not None else None
        return {
            "query": query,
            "answer": llm_answer or self._build_fallback_answer(query, matches),
            "matches": matches,
            "document_priority": document_priority,
        }

    def _build_fallback_answer(self, query: str, matches: list[dict[str, Any]]) -> str:
        if not matches:
            return f"No matching records for '{query}' were found in the current knowledge base."

        priority = self._rank_documents(matches)
        lines = [f"Matches for '{query}':"]
        if priority:
            lines.append(
                "Most relevant papers: "
                + ", ".join(f"{item['pdf_name']} ({item['match_count']} matches)" for item in priority[:3])
            )
        for match in matches[:5]:
            title = match.get("title") or match.get("detected_format", "Record")
            summary = match.get("summary") or "No summary available."
            pdf_name = match.get("pdf_name", "Unknown document")
            page_number = match.get("page_number", "?")
            lines.append(f"- {title} ({pdf_name}, page {page_number}): {summary}")
        return "\n".join(lines)

    def _tokenize(self, query: str) -> list[str]:
        tokens = [
            token.lower()
            for token in re.findall(r"[A-Za-z0-9+\-]+", query)
            if len(token) >= 2
        ]
        return [token for token in tokens if token not in self.stop_words]

    def _rank_documents(self, matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for match in matches:
            grouped[str(match.get("pdf_name", "Unknown document"))].append(match)

        ranked: list[dict[str, Any]] = []
        for pdf_name, items in grouped.items():
            ranked.append(
                {
                    "pdf_name": pdf_name,
                    "match_count": len(items),
                    "top_formats": sorted({str(item.get("detected_format", "")) for item in items}),
                    "pages": sorted({int(item.get("page_number", 0)) for item in items if item.get("page_number")}),
                }
            )

        ranked.sort(key=lambda item: (-item["match_count"], item["pdf_name"]))
        return ranked
