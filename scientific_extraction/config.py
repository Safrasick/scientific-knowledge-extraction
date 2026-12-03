from __future__ import annotations

from pathlib import Path
import os

from pydantic import BaseModel, Field

try:
    # `python-dotenv` ist praktisch, soll aber nicht verhindern,
    # dass das Programm auch ohne installiertes Paket startet.
    from dotenv import load_dotenv
except ModuleNotFoundError:
    def load_dotenv(*_args: object, **_kwargs: object) -> bool:
        return False


class AppConfig(BaseModel):
    project_root: Path
    pdf_input_dirs: list[Path] = Field(default_factory=list)
    output_dir: Path
    openai_api_key: str | None = Field(default=None)
    llm_base_url: str | None = Field(default=None)
    llm_model: str | None = Field(default=None)
    enable_llm_enrichment: bool = Field(default=False)

    @classmethod
    def from_env(cls, project_root: Path) -> "AppConfig":
        """
        Laedt Konfiguration aus einer optionalen `.env`.

        Wichtige Idee:
        - Das Programm soll auch ohne API-Key und sogar ohne dotenv laufen.
        - Mehrere Paper-Ordner werden ueber eine kommagetrennte Liste erlaubt.
        """
        load_dotenv(project_root / ".env")

        configured_dirs = os.getenv("PDF_INPUT_DIRS", "../corrosion,Archiv")
        raw_dirs = [entry.strip() for entry in configured_dirs.split(",") if entry.strip()]
        resolved_dirs = [(project_root / entry).resolve() for entry in raw_dirs]

        output_dir = Path(os.getenv("OUTPUT_DIR", "outputs"))
        enable_llm_raw = os.getenv("ENABLE_LLM_ENRICHMENT")
        if enable_llm_raw is None:
            enable_llm = bool(os.getenv("OPENAI_API_KEY"))
        else:
            enable_llm = enable_llm_raw.lower() in {"1", "true", "yes"}

        return cls(
            project_root=project_root,
            pdf_input_dirs=resolved_dirs,
            output_dir=(project_root / output_dir).resolve(),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            llm_base_url=os.getenv("LLM_BASE_URL"),
            llm_model=os.getenv("LLM_MODEL", "gpt-4.1-mini"),
            enable_llm_enrichment=enable_llm,
        )
