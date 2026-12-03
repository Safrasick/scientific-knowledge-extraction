from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

try:
    from openai import OpenAI
except ModuleNotFoundError:
    OpenAI = None


class AssetManager:
    """
    Verwaltet Asset-Ordner und Dateinamen.

    Optional kann ein OpenAI-kompatibles Gateway fuer kurze,
    lesbare Dateinamen genutzt werden. Falls das nicht klappt,
    faellt alles automatisch auf lokale Slugs zurueck.
    """

    def __init__(
        self,
        output_dir: Path,
        openai_api_key: str | None = None,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.openai_api_key = openai_api_key
        self.llm_base_url = llm_base_url
        self.llm_model = llm_model
        self.llm_call_count = 0
        self.max_llm_calls = 5

    def ensure_dir(self, *parts: str) -> Path:
        directory = self.output_dir.joinpath(*parts)
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def make_asset_path(
        self,
        format_name: str,
        pdf_stem: str,
        generated_name: str,
        suffix: str,
    ) -> Path:
        asset_dir = self.ensure_dir("assets", format_name, pdf_stem)
        return asset_dir / f"{generated_name}{suffix}"

    def generate_name(
        self,
        format_name: str,
        pdf_stem: str,
        page_number: int,
        seed_text: str,
        fallback_parts: Iterable[str],
    ) -> str:
        llm_name = self._generate_name_with_llm(format_name=format_name, seed_text=seed_text)
        if llm_name:
            return self._slugify(llm_name)

        fallback_tokens = [pdf_stem, f"page-{page_number}", format_name, *fallback_parts]
        fallback_text = "-".join(token for token in fallback_tokens if token)
        return self._slugify(fallback_text)

    def _generate_name_with_llm(self, format_name: str, seed_text: str) -> str | None:
        if (
            OpenAI is None
            or not self.openai_api_key
            or not self.llm_model
            or self.llm_call_count >= self.max_llm_calls
        ):
            return None

        try:
            self.llm_call_count += 1
            client = OpenAI(
                api_key=self.openai_api_key,
                base_url=self.llm_base_url,
                timeout=5.0,
                max_retries=0,
            )
            response = client.responses.create(
                model=self.llm_model,
                input=[
                    {
                        "role": "system",
                        "content": (
                            "Return only a short filesystem-safe asset name in kebab-case. "
                            "No explanation."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "format": format_name,
                                "content_hint": seed_text[:700],
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
            )
            candidate = (response.output_text or "").strip()
            return candidate or None
        except Exception:
            return None

    def _slugify(self, text: str) -> str:
        simplified = text.strip().lower()
        simplified = re.sub(r"[^a-z0-9]+", "-", simplified)
        simplified = re.sub(r"-{2,}", "-", simplified).strip("-")
        return simplified[:120] or "asset"
