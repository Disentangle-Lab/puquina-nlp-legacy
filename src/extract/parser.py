"""Modular PDF & parallel-text parser for 4-language Puquina colonial sources.

Extracts aligned clauses in Puquina (`puq`), Spanish (`es`), Quechua (`qu`),
and Aimara (`ay`) from PDF editions (*The Puquina Corpus*, Oré 1607 *Rituale*)
using `pymupdf` (fitz) or `pdfplumber` + structured regex patterns, and also
ingests curated JSON seed corpora so the pipeline runs immediately.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from src.morphology.igt_schema import IGTCorpus
from src.normalize.orthography import PuquinaOrthographyNormalizer

# Regex patterns for detecting liturgical section headings and language-tagged parallel lines.
SECTION_HEADER_RE = re.compile(
    r"^(?:#+\s*)?(Pater Noster|Ave Maria|Credo|Salve Regina|Confiteor|"
    r"Mandamientos|Art[ií]culos de la Fe|Bautismo|Matrimonio|Extremaunci[oó]n)\b.*$",
    re.IGNORECASE,
)

LANG_TAG_RE = re.compile(
    r"^\s*(?:\[(?P<bracket>puq|es|qu|ay|en)\]\s*[:\-]?|"
    r"(?P<label>Puquina|Espa[ñn]ol|Castellano|Quechua|Quichua|Aimara|Aymara|PUQ|ES|QU|AY)\s*[:\-])\s+(?P<text>.+?)\s*$",
    re.IGNORECASE,
)

_LABEL_TO_CODE: dict[str, str] = {
    "puq": "puq",
    "puquina": "puq",
    "es": "es",
    "español": "es",
    "espanol": "es",
    "castellano": "es",
    "qu": "qu",
    "quechua": "qu",
    "quichua": "qu",
    "ay": "ay",
    "aimara": "ay",
    "aymara": "ay",
    "en": "en",
}


def _slugify_unit(section: str, prefix: str = "ore_1607") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", section.casefold()).strip("_")
    return f"{prefix}_{slug}" if slug else f"{prefix}_unknown"


@dataclass(slots=True)
class ParallelSegment:
    """Intermediate extracted 4-language parallel segment before full IGT glossing."""

    source_id: str
    work: str
    edition_year: int
    page: str
    liturgical_section: str
    textual_unit_id: str
    line_number: int
    text_diplomatic: str
    text_normalized: str
    es: str
    qu: str | None = None
    ay: str | None = None
    en: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def parse_labeled_parallel_text(
    raw_text: str,
    *,
    work: str = "Rituale seu Manuale Peruanum (Oré, 1607)",
    edition_year: int = 1607,
    page: str = "p. 1",
    default_section: str = "Uncategorized",
    source_prefix: str = "ORE1607",
    normalizer: PuquinaOrthographyNormalizer | None = None,
) -> list[ParallelSegment]:
    """Parse structured text blocks containing language-labeled parallel lines.

    Recognizes headers such as `Pater Noster` and labeled blocks:
        [puq] Se ñi yqui ...
        [es] Padre nuestro ...
        [qu] Yayaycu ...
        [ay] Auquisa ...
    or `Puquina:`, `Español:`, `Quechua:`, `Aimara:`.
    """
    norm = normalizer or PuquinaOrthographyNormalizer()
    current_section = default_section
    section_line_counts: dict[str, int] = {}
    current_block: dict[str, str] = {}
    segments: list[ParallelSegment] = []

    def _flush_block() -> None:
        nonlocal current_block
        if "puq" in current_block and "es" in current_block:
            line_no = section_line_counts.get(current_section, 0) + 1
            section_line_counts[current_section] = line_no
            unit_id = _slugify_unit(current_section)
            sec_abbrev = "".join(w[0].upper() for w in current_section.split() if w)[:3] or "SEC"
            source_id = f"{source_prefix}-{sec_abbrev}-{line_no:03d}"
            norm_res = norm.normalize_text(current_block["puq"])
            segments.append(
                ParallelSegment(
                    source_id=source_id,
                    work=work,
                    edition_year=edition_year,
                    page=page,
                    liturgical_section=current_section,
                    textual_unit_id=unit_id,
                    line_number=line_no,
                    text_diplomatic=norm_res.text_diplomatic,
                    text_normalized=norm_res.text_normalized,
                    es=norm.clean_diplomatic(current_block["es"]),
                    qu=norm.clean_diplomatic(current_block["qu"]) if "qu" in current_block else None,
                    ay=norm.clean_diplomatic(current_block["ay"]) if "ay" in current_block else None,
                    en=norm.clean_diplomatic(current_block["en"]) if "en" in current_block else None,
                )
            )
        current_block = {}

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            _flush_block()
            continue

        sec_match = SECTION_HEADER_RE.match(line)
        if sec_match and not LANG_TAG_RE.match(line):
            _flush_block()
            current_section = sec_match.group(1).strip()
            continue

        lang_match = LANG_TAG_RE.match(line)
        if lang_match:
            raw_label = (lang_match.group("bracket") or lang_match.group("label") or "").casefold()
            lang_code = _LABEL_TO_CODE.get(raw_label)
            if lang_code:
                # Start a new block if the same language repeats before an empty line.
                if lang_code in current_block:
                    _flush_block()
                current_block[lang_code] = lang_match.group("text").strip()

    _flush_block()
    return segments


def extract_text_from_pdf(
    pdf_path: Path,
    *,
    backend: Literal["pymupdf", "pdfplumber"] = "pymupdf",
) -> list[tuple[int, str]]:
    """Extract per-page text from a PDF using PyMuPDF (fitz) or pdfplumber."""
    pages: list[tuple[int, str]] = []
    if backend == "pymupdf":
        import pymupdf

        with pymupdf.open(pdf_path) as doc:
            for idx, page in enumerate(doc, start=1):
                pages.append((idx, page.get_text("text")))
    else:
        import pdfplumber

        with pdfplumber.open(pdf_path) as pdf:
            for idx, page in enumerate(pdf.pages, start=1):
                pages.append((idx, page.extract_text() or ""))
    return pages


def extract_from_pdf(
    pdf_path: Path,
    *,
    work: str | None = None,
    edition_year: int = 1607,
    backend: Literal["pymupdf", "pdfplumber"] = "pymupdf",
) -> list[ParallelSegment]:
    """Run full PDF extraction and 4-language parallel parsing on a source PDF."""
    normalizer = PuquinaOrthographyNormalizer()
    doc_work = work or pdf_path.stem
    all_segments: list[ParallelSegment] = []

    for page_num, page_text in extract_text_from_pdf(pdf_path, backend=backend):
        page_segments = parse_labeled_parallel_text(
            page_text,
            work=doc_work,
            edition_year=edition_year,
            page=f"p. {page_num}",
            normalizer=normalizer,
        )
        all_segments.extend(page_segments)
    return all_segments


def extract_directory_to_jsonl(
    input_dir: Path,
    output_jsonl: Path,
    *,
    backend: Literal["pymupdf", "pdfplumber"] = "pymupdf",
) -> int:
    """Extract all PDFs and validated JSON seed corpora in `input_dir` to JSONL."""
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    records_out: list[dict[str, object]] = []

    # 1. Ingest validated JSON IGT seed corpora (e.g., sample_ore_1607.json)
    for json_file in sorted(input_dir.glob("*.json")):
        corpus = IGTCorpus.from_json_file(json_file)
        for rec in corpus.records:
            records_out.append(rec.model_dump())

    # 2. Ingest any raw PDFs placed in data/raw/
    for pdf_file in sorted(input_dir.glob("*.pdf")):
        for seg in extract_from_pdf(pdf_file, backend=backend):
            records_out.append(seg.to_dict())

    with output_jsonl.open("w", encoding="utf-8") as fh:
        for row in records_out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return len(records_out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract 4-language parallel Puquina records from data/raw into interim JSONL."
    )
    parser.add_argument("--input", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output", type=Path, default=Path("data/interim/extracted_parallel.jsonl")
    )
    parser.add_argument(
        "--backend", choices=("pymupdf", "pdfplumber"), default="pymupdf"
    )
    args = parser.parse_args()
    count = extract_directory_to_jsonl(args.input, args.output, backend=args.backend)
    print(f"Extracted {count} record(s) -> {args.output}")


if __name__ == "__main__":
    main()
