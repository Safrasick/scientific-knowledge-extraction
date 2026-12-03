from __future__ import annotations

from pathlib import Path
import re

from scientific_extraction.agents.base import BaseExtractionAgent
from scientific_extraction.schemas import ContentFormat, ExtractionResult, PDFRegion


class EquationExtractionAgent(BaseExtractionAgent):
    agent_name = "equation_extraction_agent"

    def extract(self, region: PDFRegion) -> ExtractionResult:
        """
        Speichert mathematische Formeln moeglichst isoliert und als LaTeX-Hinweis.
        """
        lines = self._find_equation_lines(region.raw_text or "")
        latex = self._to_math_latex(lines)
        title = self._build_title(lines, prefix="equation")
        asset_path = self._write_equation_asset(region, title, latex or "\n".join(lines), "equations")

        return ExtractionResult(
            **self._common_result_kwargs(region),
            detected_format=ContentFormat.EQUATION,
            title=title,
            summary=f"{len(lines)} mathematische Gleichungszeilen erkannt.",
            raw_content=lines,
            structured_data={
                "equation_candidates": lines,
                "variable_candidates": self._extract_variable_candidates(lines),
                "equation_type": "mathematical",
            },
            latex=latex,
            asset_paths=[str(asset_path)] if asset_path else [],
            confidence=0.86 if lines else 0.2,
            notes=[
                "Normale Saetze mit Messwerten sollen hier bewusst nicht landen.",
                "Die LaTeX-Rekonstruktion ist heuristisch und fuer die UI wiederverwendbar.",
            ],
        )

    def _find_equation_lines(self, text: str) -> list[str]:
        lines: list[str] = []
        for line in text.splitlines():
            normalized = " ".join(line.split()).strip()
            if not normalized or normalized.lower().startswith(("figure", "fig.", "table")):
                continue
            if self._looks_like_equation(normalized):
                lines.append(normalized)
        return lines

    def _looks_like_equation(self, line: str) -> bool:
        lowered = line.lower().strip()
        if re.fullmatch(r"\(\d+\)", line.strip()):
            return False
        if lowered.startswith(("when ", "where ", "with ", "for ", "thus ", "and ", "or ", "if ")):
            return False
        words = re.findall(r"[A-Za-z]+", line)
        symbol_count = sum(1 for character in line if character in "=+-*/^()[]{}<>|")
        formula_pattern = bool(
            re.search(r"[A-Za-z]\s*=\s*|[A-Za-z0-9]\([A-Za-z0-9]\)|\(\d+\)\s*$", line)
        )
        long_sentence = len(words) > 8 and (line.endswith(".") or "," in line)
        if long_sentence:
            return False
        return formula_pattern and symbol_count >= 2 and (len(words) > 0 or "=" in line)

    def _extract_variable_candidates(self, lines: list[str]) -> list[str]:
        matches: set[str] = set()
        for line in lines:
            for token in re.findall(r"\b[A-Za-z][A-Za-z0-9_]{0,10}\b", line):
                if token.lower() not in {"and", "for", "with", "figure", "table"}:
                    matches.add(token)
        return sorted(matches)

    def _to_math_latex(self, lines: list[str]) -> str | None:
        if not lines:
            return None
        converted: list[str] = []
        for line in lines:
            latex_line = line
            latex_line = latex_line.replace("≤", r"\leq ")
            latex_line = latex_line.replace("≥", r"\geq ")
            latex_line = re.sub(r"\((\d+)\)\s*$", "", latex_line).strip()
            latex_line = re.sub(r"([A-Za-z])_([A-Za-z0-9]+)", r"\1_{\2}", latex_line)
            converted.append(latex_line)
        return r" \\ ".join(converted)

    def _build_title(self, lines: list[str], prefix: str) -> str:
        if not lines:
            return prefix
        compact = re.sub(r"[^A-Za-z0-9]+", "-", lines[0]).strip("-").lower()
        return compact[:80] or prefix

    def _write_equation_asset(
        self,
        region: PDFRegion,
        title: str,
        content: str,
        folder_name: str,
    ) -> Path | None:
        if not content.strip():
            return None

        generated_name = self.asset_manager.generate_name(
            format_name=folder_name,
            pdf_stem=region.pdf_path.stem,
            page_number=region.page_number,
            seed_text=content[:500],
            fallback_parts=[region.region_id],
        )
        asset_path = self.asset_manager.make_asset_path(
            format_name=folder_name,
            pdf_stem=region.pdf_path.stem,
            generated_name=generated_name,
            suffix=".tex",
        )
        asset_path.write_text(content, encoding="utf-8")
        return asset_path


class ReactionEquationExtractionAgent(BaseExtractionAgent):
    agent_name = "reaction_equation_extraction_agent"

    def extract(self, region: PDFRegion) -> ExtractionResult:
        """
        Speichert chemische Reaktionsgleichungen separat und als LaTeX.
        """
        lines = self._find_reaction_lines(region.raw_text or "")
        latex = self._to_reaction_latex(lines)
        title = self._build_title(lines)
        asset_path = self._write_equation_asset(region, latex or "\n".join(lines))

        return ExtractionResult(
            **self._common_result_kwargs(region),
            detected_format=ContentFormat.REACTION_EQUATION,
            title=title,
            summary=f"{len(lines)} Reaktionsgleichungen erkannt.",
            raw_content=lines,
            structured_data={
                "reaction_lines": lines,
                "species": self._extract_species(lines),
                "arrow_types": self._extract_arrow_types(lines),
                "equation_type": "chemical_reaction",
            },
            latex=latex,
            asset_paths=[str(asset_path)] if asset_path else [],
            confidence=0.9 if lines else 0.2,
            notes=[
                "Reaktionsgleichungen werden bewusst getrennt von mathematischen Formeln gespeichert.",
                "Die LaTeX-Ausgabe kann direkt in der UI gerendert werden.",
            ],
        )

    def _find_reaction_lines(self, text: str) -> list[str]:
        results: list[str] = []
        for line in text.splitlines():
            normalized = " ".join(line.split()).strip()
            if not normalized or normalized.lower().startswith(("figure", "fig.", "table")):
                continue
            if re.search(r"(<->|⇌|->|→|←|=>)", normalized):
                results.append(normalized)
        return results

    def _extract_species(self, lines: list[str]) -> list[str]:
        species: set[str] = set()
        for line in lines:
            for token in re.findall(r"(?:[A-Z][a-z]?\d*(?:\([a-z]+\))?(?:\d*[+-]|[+-]\d*)?)", line):
                if token:
                    species.add(token)
        return sorted(species)

    def _extract_arrow_types(self, lines: list[str]) -> list[str]:
        arrow_map = {
            "<->": "equilibrium",
            "⇌": "equilibrium",
            "->": "forward",
            "→": "forward",
            "←": "reverse",
            "=>": "forward",
        }
        detected: set[str] = set()
        for line in lines:
            for symbol, label in arrow_map.items():
                if symbol in line:
                    detected.add(label)
        return sorted(detected)

    def _to_reaction_latex(self, lines: list[str]) -> str | None:
        if not lines:
            return None

        converted_lines: list[str] = []
        for line in lines:
            line = line.replace("<->", r"\leftrightarrow ")
            line = line.replace("⇌", r"\rightleftharpoons ")
            line = line.replace("->", r"\rightarrow ")
            line = line.replace("=>", r"\rightarrow ")
            line = line.replace("→", r"\rightarrow ")
            line = line.replace("←", r"\leftarrow ")

            converted_tokens: list[str] = []
            for token in line.split():
                if token.startswith("\\"):
                    converted_tokens.append(token)
                    continue
                converted_tokens.append(self._latexify_species(token))
            converted_lines.append(" ".join(converted_tokens))

        return r" \\ ".join(converted_lines)

    def _latexify_species(self, token: str) -> str:
        prefix = ""
        suffix = ""
        core = token

        while core and core[0] in "([,":
            prefix += core[0]
            core = core[1:]
        while core and core[-1] in ").,;":
            suffix = core[-1] + suffix
            core = core[:-1]

        phase_match = re.search(r"(\([a-z]+\))$", core)
        phase = ""
        if phase_match:
            phase = phase_match.group(1)
            core = core[: -len(phase)]

        charge_match = re.search(r"(\d*[+-])$", core)
        charge = ""
        if charge_match:
            charge = charge_match.group(1)
            core = core[: -len(charge)]

        core = re.sub(r"([A-Za-z\)])(\d+)", r"\1_{\2}", core)

        if charge:
            core += f"^{{{charge}}}"
        if phase:
            core += rf"\,\mathrm{{{phase}}}"

        return f"{prefix}{core}{suffix}"

    def _build_title(self, lines: list[str]) -> str:
        if not lines:
            return "reaction-equation"
        compact = re.sub(r"[^A-Za-z0-9]+", "-", lines[0]).strip("-").lower()
        return compact[:80] or "reaction-equation"

    def _write_equation_asset(self, region: PDFRegion, content: str) -> Path | None:
        if not content.strip():
            return None

        generated_name = self.asset_manager.generate_name(
            format_name="reaction_equations",
            pdf_stem=region.pdf_path.stem,
            page_number=region.page_number,
            seed_text=content[:500],
            fallback_parts=[region.region_id],
        )
        asset_path = self.asset_manager.make_asset_path(
            format_name="reaction_equations",
            pdf_stem=region.pdf_path.stem,
            generated_name=generated_name,
            suffix=".tex",
        )
        asset_path.write_text(content, encoding="utf-8")
        return asset_path
