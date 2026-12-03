"""Structured extractor for Emlen, Mossel, van de Kerke & Adelaar (2023) *Puquina*.

Parses `data/interim/modern_grammar_raw.jsonl` (produced by `ingest_raw.py extract-modern`)
into three clean, machine-readable linguistic resources:
1. `data/interim/modern_lexicon.json`: Full Puquina root lexicon from Table 12.13
   (normalized headword, English gloss, 1607 diplomatic orthographic variants + counts,
   Kallawaya and Quechua/Aymara correspondences).
2. `data/interim/modern_igt_examples.jsonl`: Numbered Leipzig Interlinear Glossed Text
   examples (`<diplomatic>`, `{morphemes}`, English gloss, `'translation'`).
3. `data/interim/modern_grammar_sketch.md`: Compact structured grammatical sketch
   for persistent KV-caching prompts in `PuquinaKVGrammarEngine`.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import typer

app = typer.Typer(
    name="parse-modern-grammar",
    help="Parse modern_grammar_raw.jsonl into lexicon, IGT examples, and grammar sketch.",
    add_completion=False,
)

HEADER_LINE_RE = re.compile(
    r"^Emlen,\s+Nicholas Q\..*Oxford University Press\.?\s*$",
    re.DOTALL,
)
VARIANT_RE = re.compile(r"<([^>]+)>\s*\((\d+)\)")
HEADWORD_GLOSS_RE = re.compile(
    r"^(?P<headword>[^‘']+?)\s*[‘'](?P<gloss>[^’']+)[’'](?P<rest>.*)$",
    re.DOTALL,
)

# Numbered IGT examples: (N) <diplomatic> {morphemes} gloss ‘translation’
# Closing quote must precede whitespace/end-of-string so contractions like "don’t" stay intact.
IGT_BLOCK_RE = re.compile(
    r"\((?P<num>\d{1,3})\)\s*<(?P<dipl>[^>]+)>\s*\{(?P<morf>[^}]+)\}\s*"
    r"(?P<gloss>[^‘']+?)\s*[‘'](?P<trans>.+?)[’'](?=\s|$)",
    re.DOTALL,
)

SECTION_RE = re.compile(
    r"^(?P<sec>12\.\d+(?:\.\d+)*\.?)\s+(?P<title>[A-Z][^\n]{2,80})$",
    re.MULTILINE,
)


@dataclass(slots=True)
class DiplomaticVariant:
    form: str
    count: int


@dataclass(slots=True)
class LexiconEntry:
    headword: str
    gloss_en: str
    diplomatic_variants: list[DiplomaticVariant]
    total_attestations: int
    kallawaya: str
    other_languages: str
    page: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "headword": self.headword,
            "gloss_en": self.gloss_en,
            "diplomatic_variants": [asdict(v) for v in self.diplomatic_variants],
            "total_attestations": self.total_attestations,
            "kallawaya": self.kallawaya,
            "other_languages": self.other_languages,
            "page": self.page,
        }


@dataclass(slots=True)
class ExtractedIGTExample:
    example_number: int
    page: int
    text_diplomatic: str
    morpheme_segmentation: str
    gloss_en: str
    translation_en: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _strip_running_header(text: str) -> str:
    lines = text.splitlines()
    cleaned: list[str] = []
    skip_next = False
    for line in lines:
        s = line.strip()
        if s.startswith("Emlen, Nicholas Q."):
            skip_next = True
            continue
        if skip_next and ("Oxford University Press" in s or "Central Andes" in s):
            skip_next = False
            continue
        skip_next = False
        cleaned.append(line)
    return "\n".join(cleaned)


def parse_table_12_13_lexicon(
    pages: list[dict[str, Any]],
    *,
    start_page: int = 70,
    end_page: int = 89,
) -> list[LexiconEntry]:
    """Extract the Puquina lexical roots from Table 12.13 using column bbox coordinates."""
    entries: list[LexiconEntry] = []

    for page_obj in pages:
        page_num = int(page_obj["page"])
        if not (start_page <= page_num <= end_page):
            continue

        blocks = [
            b
            for b in page_obj.get("blocks", [])
            if b["bbox"][1] > 45.0  # skip running page header
            and not b["text"].strip().startswith("Table 12.13")
            and b["text"].strip()
            not in {
                "Puquina",
                "(normalized)",
                "Puquina \n(normalized)",
                "Orthographic variants",
                "Kallawaya",
                "Other languages",
            }
        ]

        # Identify row anchors in Column 1 (x0 < 170) that contain a headword + ‘gloss’.
        col1_rows: list[tuple[float, dict[str, Any], re.Match[str]]] = []
        for blk in blocks:
            x0, y0 = blk["bbox"][0], blk["bbox"][1]
            if x0 < 170.0:
                text_flat = _collapse_ws(blk["text"])
                m = HEADWORD_GLOSS_RE.match(text_flat)
                if m and not text_flat.startswith("<"):
                    col1_rows.append((y0, blk, m))

        col1_rows.sort(key=lambda item: item[0])

        for idx, (row_y0, row_blk, match) in enumerate(col1_rows):
            next_y0 = (
                col1_rows[idx + 1][0] - 4.0 if idx + 1 < len(col1_rows) else 10_000.0
            )
            min_y0 = row_y0 - 6.0

            headword = _collapse_ws(match.group("headword"))
            gloss_en = _collapse_ws(match.group("gloss"))
            variant_chunks: list[str] = []
            if match.group("rest").strip():
                variant_chunks.append(match.group("rest").strip())

            kallawaya_chunks: list[str] = []
            other_chunks: list[str] = []

            for blk in blocks:
                if blk is row_blk:
                    continue
                bx0, by0 = blk["bbox"][0], blk["bbox"][1]
                if not (min_y0 <= by0 < next_y0):
                    continue
                txt = _collapse_ws(blk["text"])
                if not txt:
                    continue
                if bx0 < 170.0:
                    # Continuation of variants or headword notes inside col1 band
                    if "<" in txt:
                        variant_chunks.append(txt)
                elif bx0 < 320.0:
                    variant_chunks.append(txt)
                elif bx0 < 435.0:
                    kallawaya_chunks.append(txt)
                else:
                    other_chunks.append(txt)

            variant_blob = " ".join(variant_chunks)
            variants = [
                DiplomaticVariant(form=m.group(1).strip(), count=int(m.group(2)))
                for m in VARIANT_RE.finditer(variant_blob)
            ]
            entries.append(
                LexiconEntry(
                    headword=headword,
                    gloss_en=gloss_en,
                    diplomatic_variants=variants,
                    total_attestations=sum(v.count for v in variants),
                    kallawaya=" ".join(kallawaya_chunks).strip(),
                    other_languages=" ".join(other_chunks).strip(),
                    page=page_num,
                )
            )

    return entries


def parse_igt_examples(pages: list[dict[str, Any]]) -> list[ExtractedIGTExample]:
    """Extract numbered 4-line Leipzig IGT examples (`<...>`, `{...}`, gloss, `‘...’`)."""
    examples: list[ExtractedIGTExample] = []
    seen_keys: set[tuple[int, str]] = set()

    # Stitch adjacent pages slightly so examples spanning a page break are captured cleanly.
    for idx, page_obj in enumerate(pages):
        page_num = int(page_obj["page"])
        text_here = _strip_running_header(page_obj["full_text"])
        if idx + 1 < len(pages):
            next_text = _strip_running_header(pages[idx + 1]["full_text"])[:600]
            window = text_here + "\n" + next_text
        else:
            window = text_here

        for m in IGT_BLOCK_RE.finditer(window):
            # Only attribute to current page if the match starts inside `text_here`.
            if m.start() >= len(text_here):
                continue
            ex_num = int(m.group("num"))
            dipl = _collapse_ws(m.group("dipl"))
            morf = _collapse_ws(m.group("morf"))
            gloss = _collapse_ws(m.group("gloss"))
            trans = _collapse_ws(m.group("trans"))

            # Guard against false positives (e.g., gloss swallowing multiple paragraphs)
            if len(gloss) > 400 or len(trans) > 400:
                continue

            key = (ex_num, dipl)
            if key in seen_keys:
                continue
            seen_keys.add(key)

            examples.append(
                ExtractedIGTExample(
                    example_number=ex_num,
                    page=page_num,
                    text_diplomatic=dipl,
                    morpheme_segmentation=morf,
                    gloss_en=gloss,
                    translation_en=trans,
                )
            )

    examples.sort(key=lambda e: (e.example_number, e.page))
    return examples


def build_grammar_sketch_markdown(
    pages: list[dict[str, Any]],
    lexicon: list[LexiconEntry],
    igt_examples: list[ExtractedIGTExample],
) -> str:
    """Build a compact, structured grammatical sketch from Emlen et al. (2023)."""
    section_index: list[str] = []
    for page_obj in pages:
        p = int(page_obj["page"])
        cleaned = _strip_running_header(page_obj["full_text"])
        for m in SECTION_RE.finditer(cleaned):
            sec = m.group("sec").rstrip(".")
            title = _collapse_ws(m.group("title"))
            section_index.append(f"- **{sec} {title}** (p. {p})")

    top_lexicon = sorted(lexicon, key=lambda e: (-e.total_attestations, e.headword))[:30]
    top_lex_lines = [
        f"- `{e.headword}` ‘{e.gloss_en}’ ({e.total_attestations}x; e.g. "
        + ", ".join(f"`<{v.form}>` ({v.count})" for v in e.diplomatic_variants[:3])
        + ")"
        for e in top_lexicon
    ]

    return (
        "# Puquina Grammatical Sketch (Distilled from Emlen, Mossel, van de Kerke & Adelaar 2023)\n\n"
        "> Source: *Puquina*, in *Oxford Guide to the Languages of the Central Andes* "
        "(Matthias Urban, ed., Oxford University Press, 2023), based on Luis Jerónimo de Oré's "
        "*Rituale seu Manuale Peruanum* (1607).\n\n"
        f"- **Extracted Lexicon Roots (Table 12.13):** {len(lexicon)}\n"
        f"- **Extracted Leipzig IGT Examples:** {len(igt_examples)}\n\n"
        "## Core Morphological Paradigms\n\n"
        "### Personal & Possessive Pronouns (Table 12.5, p. 27)\n"
        "| Category | Personal | Possessive |\n"
        "| :--- | :--- | :--- |\n"
        "| 1SG | `ni` | `no` |\n"
        "| 2SG | `pi` | `po` |\n"
        "| 3SG | `chu` | `chu` |\n"
        "| 1PL | `señ ~ sin` | `señ ~ sin` |\n\n"
        "### Verbal Subject Person Marking (Table 12.11, p. 47)\n"
        "| Subject | Verb Suffix | Fused Future |\n"
        "| :--- | :--- | :--- |\n"
        "| 1SG.SBJ | `-ke ~ -ki` | `-kina` (`1SBJ.FUT`) |\n"
        "| 2SG.SBJ | `-pi` | — |\n"
        "| 3SG.SBJ | `-Ø` | — |\n"
        "| 1PL.SBJ | `-n-ke ~ -n-ki` | `-n-kina` (`1PL.SBJ.FUT`) |\n"
        "| 2PL.SBJ | `-n-pi` | — |\n"
        "| 3PL.SBJ | `-n-Ø` | — |\n\n"
        "### Key Morphosyntactic Properties\n"
        "- **Pro-drop & SOV:** Subject pronouns are optional; basic constituent order is SOV with modifier–noun order.\n"
        "- **Morphophonology (12.3.4):** Phonotactic vowel deletion, sandhi, and voiced/voiceless allomorphy conditioning Puquina verb classes.\n"
        "- **Inverse Construction (12.6.3.1):** Verbal person marking interacts with an inverse alignment mechanism for transitive speech-act participants.\n"
        "- **Andean Contact:** Substantial lexical correspondences with Kallawaya (~38% of non-shared Puquina roots) alongside Quechua and Aymara borrowings (`-kuna`, `qapaq`, `hucha`).\n\n"
        "## Most Frequent Attested Puquina Roots (Top 30 from Table 12.13)\n"
        + "\n".join(top_lex_lines)
        + "\n\n## Section Map of Emlen et al. (2023)\n"
        + "\n".join(section_index)
        + "\n"
    )


@app.command("run")
def run(
    input_jsonl: Path = typer.Option(
        Path("data/interim/modern_grammar_raw.jsonl"),
        "--input",
        "-i",
        help="Input JSONL produced by `ingest_raw.py extract-modern`.",
    ),
    out_lexicon: Path = typer.Option(
        Path("data/interim/modern_lexicon.json"),
        "--out-lexicon",
        help="Destination JSON for Table 12.13 Puquina root lexicon.",
    ),
    out_igt: Path = typer.Option(
        Path("data/interim/modern_igt_examples.jsonl"),
        "--out-igt",
        help="Destination JSONL for extracted Leipzig IGT examples.",
    ),
    out_sketch: Path = typer.Option(
        Path("data/interim/modern_grammar_sketch.md"),
        "--out-sketch",
        help="Destination Markdown for the distilled grammatical sketch.",
    ),
) -> None:
    """Parse modern_grammar_raw.jsonl into lexicon JSON, IGT JSONL, and grammar sketch MD."""
    if not input_jsonl.exists():
        raise typer.BadParameter(f"Input file not found: {input_jsonl}")

    pages = [
        json.loads(line)
        for line in input_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    lexicon = parse_table_12_13_lexicon(pages)
    igt_examples = parse_igt_examples(pages)
    sketch_md = build_grammar_sketch_markdown(pages, lexicon, igt_examples)

    out_lexicon.parent.mkdir(parents=True, exist_ok=True)
    out_lexicon.write_text(
        json.dumps(
            {
                "source": "Emlen, Mossel, van de Kerke & Adelaar (2023), Table 12.13",
                "entry_count": len(lexicon),
                "entries": [e.to_dict() for e in lexicon],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    out_igt.parent.mkdir(parents=True, exist_ok=True)
    with out_igt.open("w", encoding="utf-8") as fh:
        for ex in igt_examples:
            fh.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")

    out_sketch.parent.mkdir(parents=True, exist_ok=True)
    out_sketch.write_text(sketch_md, encoding="utf-8")

    typer.echo(
        f"Parsed {len(lexicon)} lexicon root(s) -> {out_lexicon}\n"
        f"Parsed {len(igt_examples)} IGT example(s) -> {out_igt}\n"
        f"Generated grammar sketch -> {out_sketch}"
    )


if __name__ == "__main__":
    app()
