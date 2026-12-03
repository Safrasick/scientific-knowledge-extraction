from __future__ import annotations

import json
import re
from typing import Any

try:
    from openai import OpenAI
except ModuleNotFoundError:
    OpenAI = None


class LLMClient:
    """
    Kleine OpenAI-kompatible Hilfsschicht.

    Sie ist absichtlich fehlertolerant:
    - ohne API-Key funktioniert die Pipeline weiter lokal
    - JSON-Antworten werden defensiv geparst
    """

    def __init__(
        self,
        api_key: str | None,
        base_url: str | None,
        model: str | None,
        max_calls: int = 24,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.max_calls = max_calls
        self.call_count = 0
        self.failed = False

    @property
    def available(self) -> bool:
        return bool(OpenAI is not None and self.api_key and self.model and not self.failed)

    def semantic_text_analysis(self, text: str) -> dict[str, Any] | None:
        if not self.available:
            return None

        payload = {
            "text": text[:8000],
            "task": "Extract a structured scientific summary for a PDF text region.",
        }
        system_prompt = (
            "You extract structured information from scientific paper text. "
            "Return strict JSON with keys: summary, section, materials, methods, chemicals, measurements, keywords. "
            "Use concise clean English. Remove OCR fragments and incomplete stems. "
            "measurements must be a list of short strings."
        )
        return self._call_json(system_prompt=system_prompt, user_payload=payload)

    def classify_region(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        if not self.available:
            return None

        system_prompt = (
            "You classify scientific PDF regions. "
            "Return strict JSON with keys: label, confidence, reason. "
            "Allowed labels are: text, table, equation, reaction_equation, chart, drawing, image, flowchart, line_chart. "
            "Use flowchart only for process diagrams, line_chart only for diagrams with axes and plotted curves. "
            "Use image for photographs, microscopy, SEM and raster visuals. "
            "Use drawing for schematics, mechanisms and apparatus diagrams."
        )
        return self._call_json(system_prompt=system_prompt, user_payload=payload)

    def summarize_document(self, pdf_name: str, records: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not self.available:
            return None

        payload = {
            "pdf_name": pdf_name,
            "records": records[:25],
        }
        system_prompt = (
            "You are a scientific knowledge extraction assistant. "
            "Return strict JSON with keys: summary, key_entities, comparison_dimensions, key_findings. "
            "comparison_dimensions must be a list of short comparable dimensions. "
            "Write the summary as 2-3 natural English sentences. "
            "Do not start with phrases like 'This file contains information relating to'. "
            "Ignore OCR fragments, truncated stems and low-value tokens."
        )
        return self._call_json(system_prompt=system_prompt, user_payload=payload)

    def answer_query(self, query: str, matches: list[dict[str, Any]]) -> str | None:
        if not self.available:
            return None

        payload = {
            "query": query,
            "matches": matches[:10],
        }
        system_prompt = (
            "Answer the scientific query only from the provided records. "
            "Start by prioritizing the most relevant papers. "
            "Then explain where the supporting evidence is located and what type of record it is. "
            "Cite document names and page numbers inline. "
            "If information is incomplete, say so clearly."
        )
        return self._call_text(system_prompt=system_prompt, user_payload=payload)

    def _call_json(self, system_prompt: str, user_payload: dict[str, Any]) -> dict[str, Any] | None:
        response_text = self._call_text(system_prompt=system_prompt, user_payload=user_payload)
        if not response_text:
            return None

        try:
            return json.loads(response_text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", response_text, flags=re.DOTALL)
            if not match:
                return None
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None

    def _call_text(self, system_prompt: str, user_payload: dict[str, Any]) -> str | None:
        if not self.available or self.call_count >= self.max_calls or OpenAI is None:
            return None

        try:
            self.call_count += 1
            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=8.0,
                max_retries=0,
            )
            response = client.responses.create(
                model=self.model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
            )
            text = (response.output_text or "").strip()
            return text or None
        except Exception:
            self.failed = True
            return None
