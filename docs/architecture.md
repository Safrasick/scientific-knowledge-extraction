# Architekturvorschlag

## Zielbild

Aus dem Kickoff lassen sich drei Kernideen ableiten:

1. Daten aus experimentgetriebener Forschung liegen in verschiedenen Formaten vor.
2. Ein erstes Agentensystem soll erkennen, welches Format vorliegt.
3. Ein zweites Agentensystem soll formatabhaengig strukturierte Informationen extrahieren.

Die Korrosions-Paper sind dafuer gute Testdokumente, weil sie inhaltlich bereits mehrere Formate kombinieren:

- Text
- Tabelle
- Bild
- Liniendiagramm
- Flussdiagramm
- Gleichungen

## Empfohlene Schritte

### Schritt 0: PDF in bearbeitbare Einheiten zerlegen

Bevor Agenten arbeiten, wird jedes PDF in Seiten und potentielle Regionen zerlegt.

Eingaben:
- PDF-Datei

Zwischenergebnisse:
- Seitenbild
- Roher Text
- Tabellenkandidaten
- Bildregionen
- Metadaten pro Seite

### Schritt 1: Format-Erkennung

Der `FormatRouterAgent` entscheidet fuer jede Region oder Seite:

- `text`
- `table`
- `image`
- `line_chart`
- `flowchart`
- `equation`

Moegliche spaetere Heuristiken:
- Tabellengitter oder viele gleichmaessige Bounding-Boxes
- Achsen, Legenden und Kurven fuer Liniendiagramme
- Pfeile und Boxen fuer Flussdiagramme
- Mathe-Symbole, Brueche, Indizes fuer Gleichungen
- Freistehende Rastergrafiken fuer Bilder
- Fliesstext und Absatze fuer Text

### Schritt 2: Extraktion pro Format

Je Format gibt es einen spezialisierten Agenten:

- `TextExtractionAgent`
- `TableExtractionAgent`
- `ImageExtractionAgent`
- `LineChartExtractionAgent`
- `FlowchartExtractionAgent`
- `EquationExtractionAgent`

Jeder Agent liefert ein einheitliches `ExtractionResult`-Objekt mit:

- Quelle: Dateiname, Seite, Bounding-Box
- Format
- Rohdaten
- Strukturierte Schluesselfelder
- Kurz-Zusammenfassung
- Offene Unsicherheit

### Schritt 3: Zusammenfuehren

Die Extraktionsergebnisse werden spaeter in eine gemeinsame Wissensstruktur ueberfuehrt:

- Paper
- Seite
- Abschnitt
- Format
- Inhalt
- Erkenntnisse
- Referenzen auf Abbildungen, Tabellen oder Gleichungen

### Schritt 4: Abfrage-Agent

Wenn die Extraktion stabil ist, kann ein spaeterer Query-Agent Fragen beantworten wie:

- "Welche Legierungen wurden untersucht?"
- "Welche Messmethoden kommen in den Papern vor?"
- "Welche Diagramme zeigen Korrosionsraten ueber die Zeit?"
- "Welche Gleichungen beschreiben die Auswertung?"

## Dateifluss im aktuellen Geruest

1. `main.py` startet die Pipeline.
2. `pdf_loader.py` laedt PDFs und erstellt Seiten-/Region-Kandidaten.
3. `router.py` klassifiziert die Region.
4. Ein spezialisierter Agent extrahiert Inhalte.
5. `pipeline.py` sammelt alles und schreibt spaeter Ergebnisse weg.

## Wo du selbst coden solltest

- In `pdf_loader.py`: echte Seitensegmentierung und Regionenerkennung
- In `router.py`: Regelwerk oder LLM-Entscheidung fuer Formatklassen
- In den sechs Agenten-Dateien: formatspezifische Extraktion
- In `pipeline.py`: Persistenz nach JSON, CSV oder Datenbank

## Sinnvolle naechste Ausbaustufe

1. Erst nur `text` und `table` stabil machen.
2. Dann `image` und `line_chart`.
3. Danach `flowchart` und `equation`.
4. Zum Schluss Query-Agent und UI oder API.
