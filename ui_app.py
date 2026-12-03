from __future__ import annotations

import csv
from pathlib import Path
import re
from typing import Any

import streamlit as st

from scientific_extraction.config import AppConfig
from scientific_extraction.knowledge_base import QueryEngine
from scientific_extraction.llm_client import LLMClient


def main() -> None:
    project_root = Path(__file__).resolve().parent
    config = AppConfig.from_env(project_root=project_root)
    knowledge_base_path = config.output_dir / "knowledge_base.json"
    llm_client = LLMClient(
        api_key=config.openai_api_key,
        base_url=config.llm_base_url,
        model=config.llm_model,
    )
    query_engine = QueryEngine(knowledge_base_path=knowledge_base_path, llm_client=llm_client)
    knowledge_base = query_engine.load()

    st.set_page_config(
        page_title="Scientific Extraction UI",
        page_icon="S",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()

    st.markdown("<div class='hero-kicker'>Scientific paper exploration</div>", unsafe_allow_html=True)
    st.title("Scientific Knowledge Extraction UI")
    st.caption(
        "Ask a question first, then inspect the relevant papers, evidence blocks, figures, charts, tables and equations."
    )

    if not knowledge_base.get("records"):
        st.warning(
            "No knowledge base was found yet. Run `python3 code/main.py` with the correct Python environment first."
        )
        return

    records = knowledge_base.get("records", [])
    documents = sorted({record["pdf_name"] for record in records})
    formats = sorted({record["detected_format"] for record in records})
    corpus_summary = knowledge_base.get("corpus_summary", {})
    page_visual_lookup = _build_page_visual_lookup(records)

    with st.sidebar:
        st.markdown("### Filters")
        selected_documents = st.multiselect("Documents", options=documents, default=documents)
        selected_formats = st.multiselect("Formats", options=formats, default=formats)
        top_k = st.slider("Max results", min_value=3, max_value=20, value=8)
        use_llm_answer = st.toggle(
            "Use LLM-generated answer",
            value=bool(llm_client.available),
            help="The system first retrieves matching records locally. Then the LLM writes a grounded answer from those records.",
        )
        with st.expander("What the LLM answer layer does"):
            st.write(
                "It does not search the papers blindly. The app first selects matching records from the extracted dataset. "
                "Then the LLM turns those records into a readable answer, prioritizes the most relevant papers and cites where the evidence comes from."
            )

        st.markdown("### Most Common Topics")
        st.write(f"Chemicals: {_format_formula_list(corpus_summary.get('top_chemicals', [])[:8]) or 'None'}")
        st.write(f"Materials: {', '.join(corpus_summary.get('top_materials', [])[:8]) or 'None'}")

    query = st.text_area(
        "Ask a question",
        placeholder="Example: Give me all data about ethanol in the papers",
        height=120,
    )

    _render_metrics(corpus_summary, knowledge_base)
    _render_dataset_browser(knowledge_base)

    if query.strip():
        answer_payload = query_engine.answer(
            query=query,
            top_k=top_k,
            formats=selected_formats,
            documents=selected_documents,
        )
        matches = answer_payload["matches"]

        st.markdown("### Prioritized Papers")
        document_priority = answer_payload.get("document_priority", [])
        if document_priority:
            priority_columns = st.columns(min(3, len(document_priority)))
            for index, item in enumerate(document_priority[:3]):
                with priority_columns[index]:
                    st.markdown(
                        f"<div class='priority-card'><strong>{item['pdf_name']}</strong><br>"
                        f"{item['match_count']} matching records<br>"
                        f"Pages: {', '.join(str(page) for page in item['pages'][:6]) or 'n/a'}</div>",
                        unsafe_allow_html=True,
                    )
        else:
            st.info("No paper priority ranking is available for the current query.")

        st.markdown("### Answer")
        if use_llm_answer and llm_client.available:
            st.write(answer_payload["answer"])
        else:
            st.write(query_engine._build_fallback_answer(query, matches))

        st.markdown("### Matching Evidence")
        if not matches:
            st.info("No matching records found.")
        for match in matches:
            _render_match(match, page_visual_lookup)
    else:
        st.markdown("### Document Summaries")
        for document in knowledge_base.get("documents", []):
            with st.container(border=True):
                summary_text = document.get("summary", "No summary available.")
                llm_summary = document.get("llm_summary")
                if isinstance(llm_summary, dict) and llm_summary.get("summary"):
                    summary_text = llm_summary["summary"]

                st.markdown(f"**{document['pdf_name']}**")
                st.write(summary_text)
                format_counts = document.get("format_counts", {})
                format_line = ", ".join(f"{name}: {count}" for name, count in format_counts.items())
                st.caption(f"{document.get('record_count', 0)} extracted regions. Formats: {format_line}.")


def _render_metrics(corpus_summary: dict[str, Any], knowledge_base: dict[str, Any]) -> None:
    top_row = st.columns(4)
    top_row[0].metric("Documents", corpus_summary.get("document_count", 0))
    top_row[1].metric("Records", knowledge_base.get("record_count", 0))
    top_row[2].metric("Charts", corpus_summary.get("format_counts", {}).get("chart", 0))
    top_row[3].metric("Reaction Equations", corpus_summary.get("format_counts", {}).get("reaction_equation", 0))


def _render_dataset_browser(knowledge_base: dict[str, Any]) -> None:
    documents_tab, records_tab, charts_tab, reactions_tab = st.tabs(
        ["Documents", "Records", "Charts", "Reaction Equations"]
    )

    with documents_tab:
        for document in knowledge_base.get("documents", [])[:12]:
            st.write(f"- {document['pdf_name']} ({document.get('record_count', 0)} records)")

    with records_tab:
        for record in knowledge_base.get("records", [])[:20]:
            st.write(
                f"- {record.get('pdf_name', 'Unknown')} | page {record.get('page_number', '?')} | "
                f"{record.get('detected_format', 'unknown')} | {record.get('title', '')}"
            )

    with charts_tab:
        charts = [record for record in knowledge_base.get("records", []) if record.get("detected_format") == "chart"]
        for chart in charts[:10]:
            st.write(f"- {chart.get('pdf_name', 'Unknown')} | page {chart.get('page_number', '?')} | {chart.get('title', '')}")

    with reactions_tab:
        reactions = [
            record for record in knowledge_base.get("records", []) if record.get("detected_format") == "reaction_equation"
        ]
        for reaction in reactions[:10]:
            st.write(f"- {reaction.get('pdf_name', 'Unknown')} | page {reaction.get('page_number', '?')}")
            if reaction.get("latex"):
                st.latex(reaction["latex"])


def _build_page_visual_lookup(records: list[dict[str, Any]]) -> dict[tuple[str, int], list[dict[str, Any]]]:
    visual_formats = {"image", "chart", "drawing"}
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for record in records:
        if record.get("detected_format") not in visual_formats:
            continue
        key = (str(record.get("pdf_name", "")), int(record.get("page_number", 0)))
        grouped.setdefault(key, []).append(record)
    return grouped


def _render_match(match: dict[str, Any], page_visual_lookup: dict[tuple[str, int], list[dict[str, Any]]]) -> None:
    format_label = str(match.get("detected_format", "unknown")).replace("_", " ")
    pdf_name = match.get("pdf_name", "Unknown document")
    page_number = match.get("page_number", "?")
    title = match.get("title") or format_label.title()
    summary = match.get("summary") or "No summary available."
    chemicals = _dedupe_casefold(match.get("chemicals", []))
    materials = _dedupe_casefold(match.get("materials", []))
    entities = _clean_keywords(_dedupe_casefold(match.get("normalized_entities", [])))
    measurements = match.get("measurements", [])
    asset_paths = [Path(asset_path) for asset_path in match.get("asset_paths", [])]
    references = match.get("references", {})
    pdf_path = Path(references.get("pdf_path", "")) if references.get("pdf_path") else None
    related_visuals = page_visual_lookup.get((pdf_name, int(page_number) if page_number != "?" else 0), [])

    with st.container(border=True):
        left, right = st.columns([1.45, 1.1], gap="large")

        with left:
            st.markdown(f"**{title}**")
            st.caption(f"{pdf_name} | page {page_number} | record type: {format_label}")
            st.write(summary)

            if chemicals:
                st.markdown(
                    f"**Chemicals**  {_format_formula_list(chemicals[:12])}",
                    unsafe_allow_html=True,
                )
            if materials:
                st.write(f"**Materials**  {', '.join(materials[:12])}")
            if entities:
                st.write(f"**Keywords**  {', '.join(entities[:12])}")

            if measurements:
                st.markdown("**Measurements**")
                for measurement in measurements[:6]:
                    st.write(f"- {measurement['value']} {measurement['unit']} | {measurement['context']}")

            latex = match.get("latex")
            if latex and format_label in {"equation", "reaction equation"}:
                st.markdown("**LaTeX preview**")
                st.latex(latex)

            if related_visuals:
                st.markdown("**Related visuals on the same page**")
                _render_related_visuals(match, related_visuals)

        with right:
            if asset_paths:
                _render_asset(asset_paths[0], latex=match.get("latex"))

            with st.expander("References and downloads"):
                st.write(f"Document: `{pdf_name}`")
                st.write(f"Page: `{page_number}`")
                st.write(f"Region ID: `{match.get('region_id', '')}`")
                st.write(f"Source kind: `{references.get('source_kind', '')}`")

                if pdf_path and pdf_path.exists():
                    st.download_button(
                        label=f"Download PDF: {pdf_path.name}",
                        data=pdf_path.read_bytes(),
                        file_name=pdf_path.name,
                        mime="application/pdf",
                        use_container_width=True,
                        key=f"pdf-{match.get('record_id', match.get('region_id', 'record'))}",
                    )

                for index, asset_path in enumerate(asset_paths[:4], start=1):
                    if not asset_path.exists():
                        continue
                    st.download_button(
                        label=f"Download asset {index}: {asset_path.name}",
                        data=asset_path.read_bytes(),
                        file_name=asset_path.name,
                        mime=_guess_mime_type(asset_path),
                        use_container_width=True,
                        key=f"asset-{match.get('record_id', match.get('region_id', 'record'))}-{index}",
                    )


def _render_related_visuals(match: dict[str, Any], related_visuals: list[dict[str, Any]]) -> None:
    current_region_id = str(match.get("region_id", ""))
    candidates = [record for record in related_visuals if str(record.get("region_id", "")) != current_region_id]
    candidates = candidates[:3]
    if not candidates:
        return

    columns = st.columns(len(candidates))
    for column, record in zip(columns, candidates):
        with column:
            asset_paths = [Path(asset_path) for asset_path in record.get("asset_paths", [])]
            if asset_paths:
                _render_asset(asset_paths[0], latex=record.get("latex"))
            st.caption(f"{record.get('detected_format', 'visual')} | {record.get('title', '')[:80]}")


def _render_asset(asset_path: Path, latex: str | None = None) -> None:
    if not asset_path.exists():
        st.info("The asset file could not be found.")
        return

    suffix = asset_path.suffix.lower()
    st.caption(asset_path.name)

    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        st.image(str(asset_path), use_container_width=True)
        return

    if suffix == ".csv":
        rows = _read_csv_rows(asset_path)
        st.markdown("**Table preview**")
        st.dataframe(rows, use_container_width=True, hide_index=True)
        return

    if suffix in {".tex", ".txt"}:
        content = asset_path.read_text(encoding="utf-8")
        if latex:
            st.latex(latex)
        st.code(content)
        return

    st.write(asset_path.name)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [row for row in reader][:15]


def _guess_mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "application/pdf"
    if suffix == ".csv":
        return "text/csv"
    if suffix == ".png":
        return "image/png"
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".tex":
        return "text/plain"
    if suffix == ".txt":
        return "text/plain"
    return "application/octet-stream"


def _dedupe_casefold(values: list[str]) -> list[str]:
    unique: dict[str, str] = {}
    for value in values:
        if not isinstance(value, str):
            continue
        key = value.casefold().translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-"))
        if key not in unique:
            unique[key] = value
    return list(unique.values())


def _format_formula_list(values: list[str]) -> str:
    formatted = [_format_formula(value) for value in values if value]
    return ", ".join(formatted)


def _format_formula(value: str) -> str:
    text = value.strip()
    if not text:
        return text

    text = text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-"))
    text = text.replace("_", "")
    text = re.sub(r"(\d+)([+-])$", lambda match: _to_subscript(match.group(1)) + _to_superscript(match.group(2)), text)
    text = re.sub(r"([A-Za-z\)])(\d+)", lambda match: match.group(1) + _to_subscript(match.group(2)), text)
    text = re.sub(r"([+-])$", lambda match: _to_superscript(match.group(1)), text)
    return text


def _to_subscript(value: str) -> str:
    translation = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    return value.translate(translation)


def _to_superscript(value: str) -> str:
    translation = str.maketrans({"+": "⁺", "-": "⁻"})
    return value.translate(translation)


def _clean_keywords(values: list[str]) -> list[str]:
    filtered: list[str] = []
    for value in values:
        lowered = value.lower().strip()
        if lowered in {"cm", "cm2", "cm3", "mm", "mm2", "mm3", "nm", "um", "figure", "table", "https", "corros", "mater"}:
            continue
        filtered.append(value)
    return filtered


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
        }
        .stApp {
            color: #f5f7fb;
            background:
                radial-gradient(circle at top left, rgba(68, 140, 255, 0.22), transparent 32%),
                radial-gradient(circle at bottom right, rgba(255, 115, 86, 0.18), transparent 28%),
                linear-gradient(180deg, #0b1220 0%, #121a2b 50%, #0d1524 100%);
        }
        .stApp, .stApp p, .stApp span, .stApp label, .stApp li, .stApp div, .stApp small {
            color: #f5f7fb;
        }
        h1, h2, h3 {
            color: #ffffff;
            font-family: Georgia, "Times New Roman", serif;
            letter-spacing: 0.01em;
        }
        .hero-kicker {
            display: inline-block;
            padding: 0.35rem 0.7rem;
            border: 1px solid rgba(132, 163, 214, 0.45);
            border-radius: 999px;
            background: rgba(35, 51, 82, 0.72);
            color: #d7e5ff;
            font-size: 0.8rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .priority-card {
            min-height: 96px;
            padding: 1rem;
            border-radius: 18px;
            border: 1px solid rgba(124, 152, 201, 0.18);
            background: rgba(17, 25, 41, 0.82);
            box-shadow: 0 14px 32px rgba(2, 6, 15, 0.18);
        }
        [data-testid="stSidebar"] {
            background:
                linear-gradient(180deg, rgba(14, 22, 37, 0.96) 0%, rgba(17, 28, 45, 0.98) 100%);
            border-right: 1px solid rgba(124, 152, 201, 0.18);
        }
        [data-testid="stMetric"] {
            background: rgba(16, 24, 40, 0.78);
            border: 1px solid rgba(124, 152, 201, 0.16);
            border-radius: 18px;
            padding: 0.8rem 1rem;
            box-shadow: 0 12px 30px rgba(3, 8, 18, 0.22);
        }
        [data-testid="stTextArea"] textarea,
        [data-testid="stTextInputRootElement"] input,
        [data-baseweb="select"] > div {
            background: rgba(10, 18, 30, 0.92) !important;
            color: #f5f7fb !important;
            border-radius: 16px !important;
        }
        [data-testid="stExpander"] details,
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(15, 23, 38, 0.72);
            border: 1px solid rgba(124, 152, 201, 0.14);
            border-radius: 18px;
            box-shadow: 0 16px 40px rgba(2, 6, 15, 0.18);
        }
        [data-testid="stDownloadButton"] button,
        [data-testid="baseButton-secondary"] {
            border-radius: 999px;
            background: linear-gradient(135deg, #2256b2 0%, #2e7ae6 100%);
            color: white;
            border: none;
        }
        [data-testid="stTabs"] button {
            color: #dfe8fb;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
