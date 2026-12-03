"""CLI for ingesting modern academic PDFs and 1607 BNP colonial scans.

Commands:
1. `extract-modern`: Extracts reading-order text blocks (PyMuPDF) and tables
   (pdfplumber) from the modern Puquina paper into `data/interim/modern_grammar_raw.jsonl`.
2. `scan-bnp`: Two-phase VLM pipeline supporting both **Gemini** (`GEMINI_API_KEY`)
   and **Claude / Anthropic** (`ANTHROPIC_API_KEY`, with Prompt Caching & structured
   tool-use JSON outputs):
   - `--mode index`: Scans 120 DPI page batches to locate pages containing Puquina
     text or parallel catechism/sacrament headings (`data/interim/bnp_puquina_pages.json`).
   - `--mode transcribe`: Transcribes only detected pages at 300 DPI into strict
     diplomatic JSONL blocks (`data/interim/bnp_1607_raw.jsonl`) without modernizing
     1607 colonial orthography.
"""

from __future__ import annotations

import base64
import io
import json
import os
import random
import time
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, TypeVar

import pdfplumber
import pymupdf
import typer
from PIL import Image
from pydantic import BaseModel, Field
from tqdm import tqdm

app = typer.Typer(
    name="ingest-raw",
    help="Ingest modern Puquina linguistics PDFs and 1607 BNP colonial scans.",
    add_completion=False,
)

T = TypeVar("T")
SchemaT = TypeVar("SchemaT", bound=BaseModel)

LanguageTag = Literal["puq", "es", "qu", "ay", "la"]


class ScanMode(StrEnum):
    INDEX = "index"
    TRANSCRIBE = "transcribe"


class VLMProvider(StrEnum):
    GEMINI = "gemini"
    ANTHROPIC = "anthropic"


# ---------------------------------------------------------------------------
# Pydantic Structured Output Schemas
# ---------------------------------------------------------------------------


class PageIndexResult(BaseModel):
    """Per-page Puquina detection result produced in Phase 1 (`--mode index`)."""

    page: int = Field(..., ge=1, description="1-based page number in the source PDF.")
    has_puquina: bool = Field(
        ...,
        description=(
            "True if the page contains Puquina text, Puquina glosses/phrases, or "
            "headings for multilingual parallel catechism/sacrament sections."
        ),
    )
    confidence: Literal["high", "medium", "low"] = Field(
        default="medium",
        description="Confidence in the Puquina detection.",
    )
    section_hint: str = Field(
        default="",
        description="Detected liturgical/catechism heading or section name, if visible.",
    )
    reason: str = Field(
        default="",
        description="Brief paleographic rationale (e.g., 'Puquina column visible').",
    )


class IndexBatchResponse(BaseModel):
    """Batch response schema for Phase 1 page indexing."""

    pages: list[PageIndexResult]


class DiplomaticBlock(BaseModel):
    """Single diplomatic text block extracted in Phase 2 (`--mode transcribe`)."""

    page: int = Field(..., ge=1, description="1-based page number in the source PDF.")
    language_tag: LanguageTag = Field(
        ...,
        description="Language tag strictly within [puq, es, qu, ay, la].",
    )
    diplomatic_text: str = Field(
        ...,
        min_length=1,
        description="Exact 1607 colonial diplomatic transcription without modernization.",
    )
    notes: str = Field(
        default="",
        description="Paleographic notes (damaged ink, marginalia, ligatures, uncertainty).",
    )


class PageTranscriptionResponse(BaseModel):
    """Structured transcription response for a single 300 DPI colonial page."""

    page: int = Field(..., ge=1)
    blocks: list[DiplomaticBlock]


# ---------------------------------------------------------------------------
# Strict Paleographic Prompts
# ---------------------------------------------------------------------------

INDEX_SYSTEM_PROMPT = """\
You are a paleographer and Andean historical linguist inspecting scanned pages of
Fray Luis Jerónimo de Oré's *Rituale seu Manuale Peruanum* (Naples, 1607).

Your task is ONLY to identify which pages in the batch contain:
1. Text in the **Puquina** language (often labeled "En lengua Puquina", "Puquina",
   or appearing alongside Latin, Spanish, Quechua, and Aymara in parallel liturgical
   prayers, catechism, creed, commandments, confession, or sacraments).
2. Title/section headings introducing parallel multilingual catechism or sacramental
   sections that include Puquina.

Pages that contain ONLY Latin rubrics, Spanish-only commentary, front matter, or
blank/decorative plates MUST be marked `has_puquina: false`.
Return exact page numbers matching the page labels provided with each image.
"""

TRANSCRIBE_SYSTEM_PROMPT = """\
You are an expert 17th-century colonial paleographer transcribing high-resolution
300 DPI scans of Luis Jerónimo de Oré's *Rituale seu Manuale Peruanum* (Naples, 1607).

STRICT DIPLOMATIC TRANSCRIPTION RULES:
1. DO NOT modernize, normalize, or "correct" 1607 colonial orthography.
   - Preserve original `u`/`v` distribution (e.g., `vpalleno`, `vn`, `vuestra`).
   - Preserve original `c`/`z`/`ç`, `y`/`i`, `h`, `hu`, `qu`, `x`, double consonants,
     and original capitalization and punctuation.
   - Expand nothing silently; if a character is illegible or damaged, mark `[...]`
     and explain in `notes`.
2. Segment the page into logical reading-order blocks and assign each block an exact
   `language_tag` from `["puq", "es", "qu", "ay", "la"]`:
   - `puq`: Puquina
   - `es`: Colonial Spanish (Castellano)
   - `qu`: Colonial Quechua
   - `ay`: Colonial Aimara
   - `la`: Latin (liturgical rubrics/prayers)
3. Preserve exact `page` number and record paleographic observations (catchwords,
   marginal labels, ink bleed, ligatures) in `notes`.
"""


# ---------------------------------------------------------------------------
# Environment & Rate-Limit Helpers
# ---------------------------------------------------------------------------


def load_local_dotenv(dotenv_path: Path = Path(".env")) -> None:
    """Load key=value pairs from local `.env` without overwriting existing env vars."""
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def is_rate_limit_or_transient_error(exc: Exception) -> bool:
    """Return True if an exception looks like an HTTP 429/503/529 or quota/transient error."""
    msg = str(exc).casefold()
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code in {429, 500, 502, 503, 504, 529}:
        return True
    transient_markers = (
        "429",
        "529",
        "resource_exhausted",
        "rate_limit",
        "rate limit",
        "quota",
        "too many requests",
        "503",
        "unavailable",
        "overloaded",
        "timeout",
        "deadline exceeded",
    )
    return any(marker in msg for marker in transient_markers)


def call_with_backoff(
    fn: Callable[[], T],
    *,
    max_retries: int = 6,
    base_delay: float = 2.0,
    max_delay: float = 90.0,
) -> T:
    """Execute `fn` with exponential backoff + jitter on rate-limit or transient errors."""
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            attempt += 1
            if attempt > max_retries or not is_rate_limit_or_transient_error(exc):
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            jitter = random.uniform(0.0, delay * 0.25)
            sleep_s = delay + jitter
            tqdm.write(
                f"[rate-limit/transient] Attempt {attempt}/{max_retries} failed ({exc}); "
                f"retrying in {sleep_s:.1f}s..."
            )
            time.sleep(sleep_s)


def render_pdf_page_png(
    doc: pymupdf.Document,
    page_number_1based: int,
    dpi: int,
    *,
    max_long_edge: int | None = None,
) -> bytes:
    """Render a 1-based PDF page to PNG bytes, optionally capped at `max_long_edge` px."""
    page = doc.load_page(page_number_1based - 1)
    pixmap = page.get_pixmap(dpi=dpi, alpha=False)
    png_bytes = bytes(pixmap.tobytes("png"))

    if max_long_edge is not None and max(pixmap.width, pixmap.height) > max_long_edge:
        with Image.open(io.BytesIO(png_bytes)) as img:
            img.thumbnail((max_long_edge, max_long_edge), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            return buf.getvalue()
    return png_bytes


def load_completed_jsonl_keys(
    jsonl_path: Path, key_fields: tuple[str, ...]
) -> set[tuple[Any, ...]]:
    """Read an existing JSONL file and return the set of already-saved composite keys."""
    completed: set[tuple[Any, ...]] = set()
    if not jsonl_path.exists():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                completed.add(tuple(obj.get(k) for k in key_fields))
            except json.JSONDecodeError:
                continue
    return completed


def load_index_state(index_path: Path) -> dict[str, Any]:
    """Load or initialize the Phase 1 BNP Puquina page index JSON."""
    if index_path.exists():
        return json.loads(index_path.read_text(encoding="utf-8"))
    return {
        "schema_version": "1.0",
        "scanned_pages": {},
        "puquina_pages": [],
    }


def save_index_state(index_path: Path, state: dict[str, Any]) -> None:
    """Atomically write the Phase 1 index state so interruption never corrupts JSON."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = index_path.with_suffix(index_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(index_path)


# ---------------------------------------------------------------------------
# VLM Provider Adapters (Gemini & Anthropic Claude)
# ---------------------------------------------------------------------------


class StructuredVLMBackend(Protocol):
    """Unified interface for multimodal structured-output VLM calls."""

    max_image_long_edge: int | None

    def generate_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        prompt_text: str,
        labeled_images: list[tuple[str, bytes]],
        response_schema: type[SchemaT],
    ) -> SchemaT: ...


class GeminiVLMBackend:
    """Google GenAI (`google-genai`) structured multimodal backend."""

    max_image_long_edge: int | None = None

    def __init__(self, client: Any) -> None:
        self._client = client

    def generate_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        prompt_text: str,
        labeled_images: list[tuple[str, bytes]],
        response_schema: type[SchemaT],
    ) -> SchemaT:
        from google.genai import types

        contents: list[Any] = [prompt_text]
        for label, png_bytes in labeled_images:
            contents.append(label)
            contents.append(types.Part.from_bytes(data=png_bytes, mime_type="image/png"))

        response = self._client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=response_schema,
                temperature=0.0,
            ),
        )
        return response_schema.model_validate_json(response.text)


class AnthropicVLMBackend:
    """Anthropic Claude (`anthropic`) structured multimodal backend with Prompt Caching."""

    # Anthropic's native vision ceiling is 1568px on the long edge (~1,600 tokens/image).
    max_image_long_edge: int | None = 1568

    def __init__(self, client: Any, *, max_tokens: int = 8192) -> None:
        self._client = client
        self._max_tokens = max_tokens

    def generate_structured(
        self,
        *,
        model: str,
        system_prompt: str,
        prompt_text: str,
        labeled_images: list[tuple[str, bytes]],
        response_schema: type[SchemaT],
    ) -> SchemaT:
        content_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        for label, png_bytes in labeled_images:
            content_blocks.append({"type": "text", "text": label})
            content_blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(png_bytes).decode("ascii"),
                    },
                }
            )

        tool_name = "emit_structured_result"
        response = self._client.messages.create(
            model=model,
            max_tokens=self._max_tokens,
            system=[
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            tools=[
                {
                    "name": tool_name,
                    "description": f"Emit structured output matching {response_schema.__name__}.",
                    "input_schema": response_schema.model_json_schema(),
                }
            ],
            tool_choice={"type": "tool", "name": tool_name},
            messages=[{"role": "user", "content": content_blocks}],
        )

        for block in response.content:
            if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == tool_name:
                raw_input = block.input
                if isinstance(raw_input, dict):
                    cleaned: dict[str, Any] = {}
                    for k, v in raw_input.items():
                        if isinstance(v, str) and v.lstrip().startswith(("[", "{")):
                            try:
                                cleaned[k] = json.loads(v)
                                continue
                            except json.JSONDecodeError:
                                pass
                        cleaned[k] = v
                    raw_input = cleaned
                return response_schema.model_validate(raw_input)
        raise RuntimeError(
            f"Anthropic response did not include expected tool_use '{tool_name}'."
        )


def _create_vlm_backend(provider: VLMProvider) -> StructuredVLMBackend:
    load_local_dotenv()
    if provider == VLMProvider.GEMINI:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise typer.BadParameter(
                "GEMINI_API_KEY is not set (neither in environment nor in .env)."
            )
        from google import genai

        return GeminiVLMBackend(genai.Client(api_key=api_key))

    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise typer.BadParameter(
            "ANTHROPIC_API_KEY is not set (neither in environment nor in .env)."
        )
    import anthropic

    return AnthropicVLMBackend(anthropic.Anthropic(api_key=api_key))


def _default_model_for(provider: VLMProvider, mode: ScanMode) -> str:
    if provider == VLMProvider.GEMINI:
        return "gemini-2.5-flash"
    if mode == ScanMode.INDEX:
        return "claude-haiku-4-5"
    return "claude-sonnet-4-6"


def _discover_bnp_pdfs(input_dir: Path, pattern: str) -> list[Path]:
    pdfs = sorted(input_dir.glob(pattern))
    if not pdfs:
        raise typer.BadParameter(f"No PDFs matching '{pattern}' found in {input_dir}.")
    return pdfs


# ---------------------------------------------------------------------------
# Command 1: extract-modern
# ---------------------------------------------------------------------------


@app.command("extract-modern")
def extract_modern(
    input_pdf: Path = typer.Option(
        Path("data/raw/pdfs/emlen-mossel-van-de-kerke-adelaar-puquina.pdf"),
        "--input",
        "-i",
        help="Path to the modern Puquina PDF (ResearchGate / Language Science Press).",
    ),
    output: Path = typer.Option(
        Path("data/interim/modern_grammar_raw.jsonl"),
        "--output",
        "-o",
        help="Destination JSONL file preserving per-page text blocks and tables.",
    ),
    resume: bool = typer.Option(
        True,
        "--resume/--no-resume",
        help="Skip pages already written to the output JSONL.",
    ),
) -> None:
    """Extract structured text blocks (PyMuPDF) and tables (pdfplumber) from the modern PDF."""
    if not input_pdf.exists():
        raise typer.BadParameter(f"Input PDF not found: {input_pdf}")

    output.parent.mkdir(parents=True, exist_ok=True)
    if not resume and output.exists():
        output.unlink()

    completed = (
        load_completed_jsonl_keys(output, ("source_pdf", "page")) if resume else set()
    )

    with pymupdf.open(input_pdf) as fitz_doc, pdfplumber.open(input_pdf) as plumber_doc:
        total_pages = len(fitz_doc)
        pending_pages = [
            p for p in range(1, total_pages + 1) if (input_pdf.name, p) not in completed
        ]

        if not pending_pages:
            typer.echo(f"All {total_pages} pages already extracted in {output}.")
            return

        with output.open("a", encoding="utf-8") as fh:
            for page_num in tqdm(
                pending_pages,
                desc=f"extract-modern ({input_pdf.name})",
                unit="page",
            ):
                fitz_page = fitz_doc.load_page(page_num - 1)
                raw_blocks = fitz_page.get_text("blocks", sort=True)
                blocks = [
                    {
                        "block_index": idx,
                        "bbox": [round(float(c), 2) for c in blk[:4]],
                        "text": str(blk[4]).strip(),
                    }
                    for idx, blk in enumerate(raw_blocks)
                    if str(blk[4]).strip()
                ]

                plumber_page = plumber_doc.pages[page_num - 1]
                raw_tables = plumber_page.extract_tables() or []
                tables = [
                    {
                        "table_index": t_idx,
                        "rows": [
                            [cell.strip() if isinstance(cell, str) else "" for cell in row]
                            for row in tbl
                            if any(cell for cell in row)
                        ],
                    }
                    for t_idx, tbl in enumerate(raw_tables)
                    if tbl
                ]

                record = {
                    "source_pdf": input_pdf.name,
                    "page": page_num,
                    "full_text": "\n".join(b["text"] for b in blocks),
                    "blocks": blocks,
                    "tables": tables,
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()

    typer.echo(f"Extracted {len(pending_pages)} page(s) -> {output}")


# ---------------------------------------------------------------------------
# Command 2: scan-bnp (Phase 1: index | Phase 2: transcribe)
# ---------------------------------------------------------------------------


def _run_bnp_index(
    *,
    backend: StructuredVLMBackend,
    pdfs: list[Path],
    index_file: Path,
    model: str,
    batch_size: int,
    dpi: int,
    max_retries: int,
    base_delay: float,
    min_interval: float,
    resume: bool,
    max_pages: int | None = None,
) -> None:
    if not resume and index_file.exists():
        index_file.unlink()
    state = load_index_state(index_file)
    scanned_map: dict[str, list[int]] = state.setdefault("scanned_pages", {})
    puquina_entries: list[dict[str, Any]] = state.setdefault("puquina_pages", [])
    existing_puq_keys = {(e["source_pdf"], e["page"]) for e in puquina_entries}

    remaining_budget = max_pages

    for pdf_path in pdfs:
        if remaining_budget is not None and remaining_budget <= 0:
            break
        with pymupdf.open(pdf_path) as doc:
            total_pages = len(doc)
            already_scanned = set(scanned_map.get(pdf_path.name, []))
            pending = [p for p in range(1, total_pages + 1) if p not in already_scanned]

            if remaining_budget is not None:
                pending = pending[:remaining_budget]

            if not pending:
                typer.echo(f"[index] {pdf_path.name}: no pending pages to scan.")
                continue

            batches = [
                pending[i : i + batch_size] for i in range(0, len(pending), batch_size)
            ]
            with tqdm(
                total=len(pending),
                desc=f"index {pdf_path.name} ({dpi} DPI)",
                unit="page",
            ) as pbar:
                for batch in batches:
                    prompt_text = (
                        f"Source PDF: {pdf_path.name}. Inspect the following {len(batch)} page(s) "
                        f"and return a JSON list entry for EVERY page number: {batch}."
                    )
                    labeled_images = [
                        (
                            f"--- PAGE {page_num} ---",
                            render_pdf_page_png(
                                doc,
                                page_num,
                                dpi=dpi,
                                max_long_edge=backend.max_image_long_edge,
                            ),
                        )
                        for page_num in batch
                    ]

                    parsed = call_with_backoff(
                        lambda: backend.generate_structured(
                            model=model,
                            system_prompt=INDEX_SYSTEM_PROMPT,
                            prompt_text=prompt_text,
                            labeled_images=labeled_images,
                            response_schema=IndexBatchResponse,
                        ),
                        max_retries=max_retries,
                        base_delay=base_delay,
                    )

                    for item in parsed.pages:
                        if item.has_puquina and (pdf_path.name, item.page) not in existing_puq_keys:
                            puquina_entries.append(
                                {
                                    "source_pdf": pdf_path.name,
                                    "page": item.page,
                                    "confidence": item.confidence,
                                    "section_hint": item.section_hint,
                                    "reason": item.reason,
                                }
                            )
                            existing_puq_keys.add((pdf_path.name, item.page))

                    already_scanned.update(batch)
                    scanned_map[pdf_path.name] = sorted(already_scanned)
                    state["puquina_pages"] = sorted(
                        puquina_entries, key=lambda x: (x["source_pdf"], x["page"])
                    )
                    save_index_state(index_file, state)
                    pbar.update(len(batch))
                    if remaining_budget is not None:
                        remaining_budget -= len(batch)

                    if min_interval > 0:
                        time.sleep(min_interval)

    typer.echo(
        f"[index] Saved {len(state['puquina_pages'])} Puquina candidate page(s) -> {index_file}"
    )


def _run_bnp_transcribe(
    *,
    backend: StructuredVLMBackend,
    input_dir: Path,
    index_file: Path,
    output: Path,
    model: str,
    dpi: int,
    max_retries: int,
    base_delay: float,
    min_interval: float,
    resume: bool,
    max_pages: int | None = None,
) -> None:
    if not index_file.exists():
        raise typer.BadParameter(
            f"Index file not found: {index_file}. Run `scan-bnp --mode index` first."
        )

    state = load_index_state(index_file)
    targets: list[dict[str, Any]] = state.get("puquina_pages", [])
    if not targets:
        typer.echo(f"[transcribe] No Puquina pages listed in {index_file}.")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    if not resume and output.exists():
        output.unlink()

    completed = (
        load_completed_jsonl_keys(output, ("source_pdf", "page")) if resume else set()
    )
    pending_targets = [
        t for t in targets if (t["source_pdf"], t["page"]) not in completed
    ]
    if max_pages is not None:
        pending_targets = pending_targets[:max_pages]

    if not pending_targets:
        typer.echo(f"[transcribe] All {len(targets)} indexed pages already transcribed in {output}.")
        return

    by_pdf: dict[str, list[dict[str, Any]]] = {}
    for entry in pending_targets:
        by_pdf.setdefault(entry["source_pdf"], []).append(entry)

    written_blocks = 0
    with output.open("a", encoding="utf-8") as fh:
        with tqdm(
            total=len(pending_targets),
            desc=f"transcribe BNP ({dpi} DPI)",
            unit="page",
        ) as pbar:
            for pdf_name, entries in by_pdf.items():
                pdf_path = input_dir / pdf_name
                if not pdf_path.exists():
                    tqdm.write(f"[warn] Missing PDF referenced in index: {pdf_path}")
                    pbar.update(len(entries))
                    continue

                with pymupdf.open(pdf_path) as doc:
                    for entry in entries:
                        page_num = int(entry["page"])
                        png_bytes = render_pdf_page_png(
                            doc,
                            page_num,
                            dpi=dpi,
                            max_long_edge=backend.max_image_long_edge,
                        )
                        hint = entry.get("section_hint", "")
                        prompt_text = (
                            f"Transcribe page {page_num} of {pdf_name} diplomatically. "
                            f"Section hint: '{hint}'. "
                            "Do NOT modernize 1607 orthography."
                        )

                        parsed = call_with_backoff(
                            lambda: backend.generate_structured(
                                model=model,
                                system_prompt=TRANSCRIBE_SYSTEM_PROMPT,
                                prompt_text=prompt_text,
                                labeled_images=[(f"--- PAGE {page_num} ---", png_bytes)],
                                response_schema=PageTranscriptionResponse,
                            ),
                            max_retries=max_retries,
                            base_delay=base_delay,
                        )

                        for block_idx, blk in enumerate(parsed.blocks, start=1):
                            row = {
                                "source_pdf": pdf_name,
                                "page": page_num,
                                "block_index": block_idx,
                                "language_tag": blk.language_tag,
                                "diplomatic_text": blk.diplomatic_text,
                                "notes": blk.notes,
                            }
                            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                            written_blocks += 1
                        fh.flush()
                        pbar.update(1)

                        if min_interval > 0:
                            time.sleep(min_interval)

    typer.echo(
        f"[transcribe] Wrote {written_blocks} diplomatic block(s) across "
        f"{len(pending_targets)} page(s) -> {output}"
    )


@app.command("scan-bnp")
def scan_bnp(
    mode: ScanMode = typer.Option(
        ...,
        "--mode",
        "-m",
        case_sensitive=False,
        help="Phase 1 (`index` at 120 DPI) or Phase 2 (`transcribe` at 300 DPI).",
    ),
    provider: VLMProvider = typer.Option(
        VLMProvider.ANTHROPIC,
        "--provider",
        "-p",
        case_sensitive=False,
        help="VLM provider: `anthropic` (ANTHROPIC_API_KEY) or `gemini` (GEMINI_API_KEY).",
    ),
    input_dir: Path = typer.Option(
        Path("data/raw/pdfs"),
        "--input-dir",
        "-i",
        help="Directory containing the 3 BNP 1607 Rituale PDF parts.",
    ),
    pattern: str = typer.Option(
        "*Parte*.pdf",
        "--pattern",
        help="Glob pattern matching the BNP Rituale PDFs inside --input-dir.",
    ),
    index_file: Path = typer.Option(
        Path("data/interim/bnp_puquina_pages.json"),
        "--index-file",
        help="JSON map of Puquina-bearing pages (output of Phase 1, input to Phase 2).",
    ),
    output: Path = typer.Option(
        Path("data/interim/bnp_1607_raw.jsonl"),
        "--output",
        "-o",
        help="Destination JSONL for Phase 2 diplomatic transcription blocks.",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        help=(
            "Override VLM model ID. Defaults: claude-haiku-4-5 (anthropic index), "
            "claude-sonnet-4-5 (anthropic transcribe), gemini-2.5-flash (gemini)."
        ),
    ),
    batch_size: int = typer.Option(
        4,
        "--batch-size",
        min=1,
        max=16,
        help="Number of 120 DPI pages per VLM request in `index` mode.",
    ),
    dpi: int | None = typer.Option(
        None,
        "--dpi",
        help="Override render DPI (defaults to 120 for `index`, 300 for `transcribe`).",
    ),
    max_pages: int | None = typer.Option(
        None,
        "--max-pages",
        min=1,
        help="Optional cap on pages processed in this run (great for calibration runs).",
    ),
    max_retries: int = typer.Option(
        6,
        "--max-retries",
        min=0,
        help="Maximum exponential-backoff retries on 429/503/529 rate limits.",
    ),
    base_delay: float = typer.Option(
        2.0,
        "--base-delay",
        min=0.5,
        help="Initial backoff delay in seconds.",
    ),
    min_interval: float = typer.Option(
        0.5,
        "--min-interval",
        min=0.0,
        help="Minimum pause (seconds) between VLM requests to respect rate limits.",
    ),
    resume: bool = typer.Option(
        True,
        "--resume/--no-resume",
        help="Resume incrementally from previously saved pages.",
    ),
) -> None:
    """Scan BNP 1607 Rituale PDFs with Claude or Gemini (`index` @ 120 DPI -> `transcribe` @ 300 DPI)."""
    backend = _create_vlm_backend(provider)
    resolved_model = model or _default_model_for(provider, mode)
    typer.echo(f"[scan-bnp] provider={provider.value} model={resolved_model} mode={mode.value}")

    if mode == ScanMode.INDEX:
        pdfs = _discover_bnp_pdfs(input_dir, pattern)
        _run_bnp_index(
            backend=backend,
            pdfs=pdfs,
            index_file=index_file,
            model=resolved_model,
            batch_size=batch_size,
            dpi=dpi or 120,
            max_retries=max_retries,
            base_delay=base_delay,
            min_interval=min_interval,
            resume=resume,
            max_pages=max_pages,
        )
    else:
        _run_bnp_transcribe(
            backend=backend,
            input_dir=input_dir,
            index_file=index_file,
            output=output,
            model=resolved_model,
            dpi=dpi or 300,
            max_retries=max_retries,
            base_delay=base_delay,
            min_interval=min_interval,
            resume=resume,
            max_pages=max_pages,
        )


if __name__ == "__main__":
    app()
