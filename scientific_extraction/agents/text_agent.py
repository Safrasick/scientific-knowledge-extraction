from __future__ import annotations

import re
from pathlib import Path

from scientific_extraction.agents.base import BaseExtractionAgent
from scientific_extraction.schemas import ContentFormat, ExtractionResult, PDFRegion


class TextExtractionAgent(BaseExtractionAgent):
    agent_name = "text_extraction_agent"

    def extract(self, region: PDFRegion) -> ExtractionResult:
        """
        Extract structured information from a text block.

        The agent prefers the shared OpenAI-compatible LLM when available and
        falls back to local heuristics if the API is unavailable or fails.
        """
        text = (region.raw_text or "").strip()
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        llm_structured = self._get_semantic_analysis(text)

        section_guess = str(llm_structured.get("section") or self._guess_section(lines)).strip()
        materials = self._dedupe_strings(llm_structured.get("materials"), self._extract_materials(text))
        methods = self._dedupe_strings(llm_structured.get("methods"), self._extract_methods(text))
        chemicals = self._dedupe_strings(llm_structured.get("chemicals"), self._extract_chemicals(text))
        measurements = self._dedupe_strings(llm_structured.get("measurements"), self._extract_measurements(text))
        keywords = self._dedupe_strings(llm_structured.get("keywords"), self._extract_keywords(text))
        summary = str(llm_structured.get("summary") or self._build_summary(text)).strip()
        title = section_guess or f"text-page-{region.page_number}"
        asset_path = self._write_text_asset(region, title, text)

        notes = []
        if llm_structured.get("_source") == "llm":
            notes.append("Semantic analysis was generated with the configured LLM.")
        else:
            notes.append("Semantic analysis fell back to local heuristic extraction.")
        notes.append("Keywords were cleaned to reduce OCR fragments and unit-like tokens.")

        return ExtractionResult(
            **self._common_result_kwargs(region),
            detected_format=ContentFormat.TEXT,
            title=title,
            summary=summary,
            raw_content=text,
            structured_data={
                "section_guess": section_guess,
                "materials": materials,
                "methods": methods,
                "chemicals": chemicals,
                "measurements": measurements,
                "keywords": keywords,
                "line_count": len(lines),
                "word_count": region.metadata.get("word_count", 0),
                "is_caption_block": bool(region.metadata.get("is_caption_block", False)),
                "caption_label": region.metadata.get("caption_label", ""),
            },
            asset_paths=[str(asset_path)],
            confidence=0.92 if text else 0.0,
            notes=notes,
        )

    def _get_semantic_analysis(self, text: str) -> dict[str, object]:
        if not text.strip():
            return {"_source": "empty"}
        if len(text) < 180:
            return {"_source": "heuristic"}
        if self.llm_client.call_count >= max(self.llm_client.max_calls - 6, 1):
            return {"_source": "heuristic"}

        response = self.llm_client.semantic_text_analysis(text)
        if isinstance(response, dict):
            response["_source"] = "llm"
            return response

        return {"_source": "heuristic"}

    def _build_summary(self, text: str) -> str:
        condensed = re.sub(r"\s+", " ", text).strip()
        return condensed[:420]

    def _guess_section(self, lines: list[str]) -> str:
        for line in lines[:8]:
            if 3 <= len(line) <= 120 and not line.endswith("."):
                return line
        return ""

    def _extract_materials(self, text: str) -> list[str]:
        material_patterns = [
            r"\b[A-Z]{2,}[A-Z0-9-]*\d+\b",
            r"\bsteel\b",
            r"\balloy\b",
            r"\bseawater\b",
            r"\bstainless steel\b",
            r"\baluminum alloy\b",
            r"\bmagnesium alloy\b",
            r"\bcarbon steel\b",
        ]

        matches: set[str] = set()
        lowered = text.lower()
        for pattern in material_patterns:
            for match in re.findall(pattern, text, flags=re.IGNORECASE):
                cleaned = str(match).strip()
                if cleaned and self._is_meaningful_token(cleaned):
                    matches.add(cleaned)

        for phrase in ["carbon steel", "low-alloy steel", "seawater", "marine environment"]:
            if phrase in lowered:
                matches.add(phrase)

        return sorted(matches)

    def _extract_chemicals(self, text: str) -> list[str]:
        lowered = text.lower()
        known_chemicals = [
            "ethanol",
            "methanol",
            "acetone",
            "water",
            "naoh",
            "hcl",
            "nacl",
            "h2so4",
            "co2",
            "o2",
            "h2o",
            "fe2+",
            "fe3+",
            "oh-",
            "cl-",
        ]
        detected = {chemical for chemical in known_chemicals if chemical in lowered}
        for token in re.findall(r"\b[A-Z][a-z]?\d?(?:[A-Z][a-z]?\d?)*(?:[+-]\d*)?\b", text):
            if any(character.isdigit() for character in token) and self._is_meaningful_token(token):
                detected.add(token)
        return sorted(detected)

    def _extract_methods(self, text: str) -> list[str]:
        known_methods = [
            "sem",
            "eds",
            "x-ray diffraction",
            "eis",
            "ocp",
            "polarization resistance",
            "potentiodynamic polarization",
            "cyclic voltammetry",
            "microscopy",
            "raman",
            "xrd",
        ]
        lowered = text.lower()
        return [method for method in known_methods if method in lowered]

    def _extract_measurements(self, text: str) -> list[str]:
        matches = re.findall(
            r"\b\d+(?:\.\d+)?\s*(?:mA|A|mV|V|Hz|kHz|MHz|s|min|h|wt\.?\s*%|%|mm|cm|nm|um|μm|g|kg|mol/L|M|ppm|MPa|GPa|ohm|Ω|C|K)\b",
            text,
            flags=re.IGNORECASE,
        )
        return sorted(dict.fromkeys(match.strip() for match in matches))

    def _extract_keywords(self, text: str) -> list[str]:
        candidate_words = re.findall(r"\b[a-zA-Z][a-zA-Z\-]{3,}\b", text.lower())
        stop_words = {
            "with",
            "that",
            "this",
            "from",
            "were",
            "have",
            "into",
            "using",
            "used",
            "page",
            "study",
            "results",
            "paper",
            "figure",
            "table",
            "https",
            "http",
            "journal",
            "www",
            "com",
            "cm",
            "cm2",
            "cm3",
            "mm",
            "mm2",
            "mm3",
            "nm",
            "um",
            "mater",
            "corros",
        }

        frequencies: dict[str, int] = {}
        for word in candidate_words:
            if word in stop_words or not self._is_meaningful_token(word):
                continue
            frequencies[word] = frequencies.get(word, 0) + 1

        sorted_words = sorted(frequencies.items(), key=lambda item: (-item[1], item[0]))
        return [word for word, _count in sorted_words[:10]]

    def _dedupe_strings(self, *groups: object) -> list[str]:
        items: dict[str, str] = {}
        for group in groups:
            if not isinstance(group, list):
                continue
            for item in group:
                if not isinstance(item, str):
                    continue
                cleaned = " ".join(item.split()).strip()
                if not cleaned or not self._is_meaningful_token(cleaned):
                    continue
                key = cleaned.lower()
                if key not in items:
                    items[key] = cleaned
        return list(items.values())

    def _is_meaningful_token(self, token: str) -> bool:
        lowered = token.strip().lower()
        if not lowered:
            return False
        if lowered in {
            "cm",
            "cm2",
            "cm3",
            "mm",
            "mm2",
            "mm3",
            "nm",
            "um",
            "wt",
            "wt%",
            "figure",
            "table",
            "page",
            "https",
            "http",
            "www",
            "com",
            "mater",
            "corros",
        }:
            return False
        if re.fullmatch(r"[0-9.]+", lowered):
            return False
        return True

    def _write_text_asset(self, region: PDFRegion, title: str, text: str) -> Path:
        generated_name = self.asset_manager.generate_name(
            format_name="text",
            pdf_stem=region.pdf_path.stem,
            page_number=region.page_number,
            seed_text=title or text[:300],
            fallback_parts=["section"],
        )
        asset_path = self.asset_manager.make_asset_path(
            format_name="text",
            pdf_stem=region.pdf_path.stem,
            generated_name=generated_name,
            suffix=".txt",
        )
        asset_path.write_text(text, encoding="utf-8")
        return asset_path
