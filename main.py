from pathlib import Path

from scientific_extraction.config import AppConfig
from scientific_extraction.pipeline import ScientificExtractionPipeline


def main() -> None:
    """Startet Extraktion, Wissensbasis-Aufbau und Query-Grundlage fuer alle PDFs."""
    project_root = Path(__file__).resolve().parent
    config = AppConfig.from_env(project_root=project_root)
    pipeline = ScientificExtractionPipeline(config=config)
    results = pipeline.run()

    print(f"Verarbeitung abgeschlossen. {len(results)} Regionen wurden extrahiert.")
    print(f"Ergebnisse liegen unter: {config.output_dir}")
    print(f"Wissensbasis: {config.output_dir / 'knowledge_base.json'}")
    print("UI starten mit: streamlit run code/ui_app.py")


if __name__ == "__main__":
    main()

