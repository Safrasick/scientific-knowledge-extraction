# Scientific Knowledge Extraction

Team project from the **KIT CDS Hackathon (SS 2026) in cooperation with IBM**, April 2026, team of four.

The system reads scientific PDF papers, splits each page into regions, decides what kind of content a region holds and sends it to a specialised extraction agent. The results go into a JSON knowledge base that can be searched through a small Streamlit interface. We tested it on open-access papers about corrosion, because they mix many formats: text, tables, photos, line charts, schematics and equations.

## How it works

```
PDF -> PDFLoader -> regions -> FormatRouterAgent -> extraction agent -> JSON results -> knowledge base -> Streamlit UI
```

1. **PDFLoader** (`parsers/pdf_loader.py`) uses pdfplumber and PyMuPDF to get page text, table candidates and image regions.
2. **FormatRouterAgent** (`agents/router.py`) classifies each region as text, table, image, chart, drawing, equation or reaction equation. It combines several signals (source of the region, caption words, symbols) instead of single keywords.
3. One **extraction agent** per format turns the region into a structured record (`agents/*.py`).
4. **KnowledgeBaseBuilder** (`knowledge_base.py`) merges all records and builds a query index.
5. **ui_app.py** lets you ask a question and then inspect the matching papers, tables, figures and equations.

An LLM (OpenAI-compatible API) is optional. Without an API key the pipeline still runs with rule-based extraction. With a key, the user can steer the extraction with a prompt to prioritise certain parameters.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env          # optionally add OPENAI_API_KEY
mkdir papers                  # put your PDF files here
python main.py
streamlit run ui_app.py
```

Paper PDFs and generated outputs are not part of this repository.

## My contribution

I worked on most parts of the system: the agent-based pipeline that extracts structured data from scientific PDFs, the multimodal handling of text, tables and figures with different PDF layouts, and the prompt-based steering that lets a user prioritise the parameters relevant for their domain. I also contributed to the final presentation.

## Team

Built by a team of four students during the hackathon.

## Presentation

The slides from the final pitch: [docs/Praesentation_Hackathon_IBM.pptx](docs/Praesentation_Hackathon_IBM.pptx)

## Tech stack

Python, pdfplumber, PyMuPDF, OpenCV, Pillow, pydantic, OpenAI API, Streamlit
