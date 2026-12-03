"""Unit tests for src/extract/ingest_raw.py (extract-modern and scan-bnp)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pymupdf
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from src.extract.ingest_raw import (
    AnthropicVLMBackend,
    DiplomaticBlock,
    GeminiVLMBackend,
    IndexBatchResponse,
    PageIndexResult,
    PageTranscriptionResponse,
    _run_bnp_index,
    _run_bnp_transcribe,
    app,
    call_with_backoff,
    load_index_state,
    load_local_dotenv,
)

runner = CliRunner()


def _create_sample_pdf(path: Path, page_texts: list[str]) -> Path:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


def test_diplomatic_block_language_tags() -> None:
    """DiplomaticBlock must accept puq/es/qu/ay/la and reject invalid tags."""
    for tag in ("puq", "es", "qu", "ay", "la"):
        blk = DiplomaticBlock(
            page=49,
            language_tag=tag,
            diplomatic_text="po mana vpalleno",
            notes="1607 colonial spelling",
        )
        assert blk.language_tag == tag

    with pytest.raises(ValidationError):
        DiplomaticBlock(
            page=49,
            language_tag="fr",  # type: ignore[arg-type]
            diplomatic_text="invalid",
        )


def test_load_local_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """load_local_dotenv should load keys from .env without clobbering existing env vars."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nTEST_PUQ_KEY_A='secret_a'\nTEST_PUQ_KEY_B=secret_b\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("TEST_PUQ_KEY_A", raising=False)
    monkeypatch.setenv("TEST_PUQ_KEY_B", "already_set")

    load_local_dotenv(env_file)
    assert os.environ["TEST_PUQ_KEY_A"] == "secret_a"
    assert os.environ["TEST_PUQ_KEY_B"] == "already_set"


def test_call_with_backoff_retries_on_429_and_fails_fast_on_value_error() -> None:
    """Rate-limit errors should retry; non-transient errors should propagate immediately."""
    attempts = {"count": 0}

    def flaky_call() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
        return "ok"

    assert call_with_backoff(flaky_call, max_retries=4, base_delay=0.01) == "ok"
    assert attempts["count"] == 3

    non_transient_calls = {"count": 0}

    def bad_input() -> str:
        non_transient_calls["count"] += 1
        raise ValueError("malformed request")

    with pytest.raises(ValueError, match="malformed request"):
        call_with_backoff(bad_input, max_retries=3, base_delay=0.01)
    assert non_transient_calls["count"] == 1


def test_extract_modern_cli_and_resume(tmp_path: Path) -> None:
    """extract-modern must write per-page JSONL blocks/tables and resume cleanly."""
    pdf_path = _create_sample_pdf(
        tmp_path / "modern_test.pdf",
        ["Page one Puquina grammar overview.", "Page two morphological paradigms."],
    )
    out_jsonl = tmp_path / "modern_grammar_raw.jsonl"

    res1 = runner.invoke(
        app,
        ["extract-modern", "--input", str(pdf_path), "--output", str(out_jsonl)],
    )
    assert res1.exit_code == 0, res1.output
    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["page"] == 1
    assert "Puquina grammar overview" in lines[0]["full_text"]
    assert isinstance(lines[0]["blocks"], list)
    assert isinstance(lines[0]["tables"], list)

    res2 = runner.invoke(
        app,
        ["extract-modern", "--input", str(pdf_path), "--output", str(out_jsonl)],
    )
    assert res2.exit_code == 0, res2.output
    assert len(out_jsonl.read_text(encoding="utf-8").splitlines()) == 2


def test_bnp_two_phase_gemini_backend_with_resume(tmp_path: Path) -> None:
    """Phase 1 indexes Puquina pages; Phase 2 transcribes only detected pages incrementally."""
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    pdf_path = _create_sample_pdf(
        pdf_dir / "4000003618-Parte1.pdf",
        ["Latin front matter", "Pater Noster en lengua Puquina: Se ñi yqui", "Latin rubric"],
    )
    index_file = tmp_path / "bnp_puquina_pages.json"
    out_jsonl = tmp_path / "bnp_1607_raw.jsonl"

    call_log: list[str] = []

    class FakeGeminiModels:
        def generate_content(
            self, *, model: str, contents: Any, config: Any
        ) -> SimpleNamespace:
            schema = config.response_schema
            if schema is IndexBatchResponse:
                call_log.append("index")
                payload = IndexBatchResponse(
                    pages=[
                        PageIndexResult(page=1, has_puquina=False, reason="Latin only"),
                        PageIndexResult(
                            page=2,
                            has_puquina=True,
                            confidence="high",
                            section_hint="Pater Noster",
                            reason="Puquina prayer visible",
                        ),
                        PageIndexResult(page=3, has_puquina=False, reason="Latin rubric"),
                    ]
                )
                return SimpleNamespace(text=payload.model_dump_json())

            assert schema is PageTranscriptionResponse
            call_log.append("transcribe")
            payload = PageTranscriptionResponse(
                page=2,
                blocks=[
                    DiplomaticBlock(
                        page=2,
                        language_tag="puq",
                        diplomatic_text="Se ñi yqui hanigo pacas cunana ascheno",
                        notes="Preserved 1607 yqui",
                    ),
                    DiplomaticBlock(
                        page=2,
                        language_tag="es",
                        diplomatic_text="Padre nuestro que estas en los cielos",
                        notes="",
                    ),
                ],
            )
            return SimpleNamespace(text=payload.model_dump_json())

    backend = GeminiVLMBackend(SimpleNamespace(models=FakeGeminiModels()))

    _run_bnp_index(
        backend=backend,
        pdfs=[pdf_path],
        index_file=index_file,
        model="gemini-2.5-flash",
        batch_size=3,
        dpi=120,
        max_retries=2,
        base_delay=0.01,
        min_interval=0.0,
        resume=True,
    )
    state = load_index_state(index_file)
    assert state["scanned_pages"]["4000003618-Parte1.pdf"] == [1, 2, 3]
    assert len(state["puquina_pages"]) == 1
    assert state["puquina_pages"][0]["page"] == 2

    _run_bnp_transcribe(
        backend=backend,
        input_dir=pdf_dir,
        index_file=index_file,
        output=out_jsonl,
        model="gemini-2.5-flash",
        dpi=300,
        max_retries=2,
        base_delay=0.01,
        min_interval=0.0,
        resume=True,
    )
    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["language_tag"] == "puq"
    assert rows[0]["diplomatic_text"] == "Se ñi yqui hanigo pacas cunana ascheno"
    assert call_log == ["index", "transcribe"]

    # Re-running Phase 2 with resume=True must make zero additional VLM calls.
    _run_bnp_transcribe(
        backend=backend,
        input_dir=pdf_dir,
        index_file=index_file,
        output=out_jsonl,
        model="gemini-2.5-flash",
        dpi=300,
        max_retries=2,
        base_delay=0.01,
        min_interval=0.0,
        resume=True,
    )
    assert call_log == ["index", "transcribe"]


def test_anthropic_vlm_backend_prompt_caching_and_tool_use() -> None:
    """AnthropicVLMBackend must send ephemeral cache_control and parse tool_use JSON."""
    captured: dict[str, Any] = {}

    class FakeMessages:
        def create(self, **kwargs: Any) -> SimpleNamespace:
            captured.update(kwargs)
            return SimpleNamespace(
                content=[
                    SimpleNamespace(
                        type="tool_use",
                        name="emit_structured_result",
                        input={
                            "page": 49,
                            "blocks": [
                                {
                                    "page": 49,
                                    "language_tag": "puq",
                                    "diplomatic_text": "po mana vpalleno",
                                    "notes": "1607 v-",
                                }
                            ],
                        },
                    )
                ]
            )

    backend = AnthropicVLMBackend(SimpleNamespace(messages=FakeMessages()))
    result = backend.generate_structured(
        model="claude-sonnet-4-5",
        system_prompt="Strict 1607 paleography.",
        prompt_text="Transcribe page 49.",
        labeled_images=[("--- PAGE 49 ---", b"\x89PNG\r\n\x1a\nfake")],
        response_schema=PageTranscriptionResponse,
    )
    assert result.page == 49
    assert result.blocks[0].diplomatic_text == "po mana vpalleno"
    assert captured["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert captured["tool_choice"] == {"type": "tool", "name": "emit_structured_result"}
