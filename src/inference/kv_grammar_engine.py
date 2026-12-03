"""Persistent KV-Caching Grammar Engine for Puquina (ISO 639-3: puq).

Serializes the entire surviving Puquina corpus (~3,750 tokens when complete),
reconstructed morpheme lexicon, and grammatical sketch into a **deterministic,
byte-identical static system prefix** optimized for KV Cache reuse across
vLLM (Automatic Prefix Caching), llama.cpp (prompt cache), and OpenAI-compatible
prefix-caching endpoints.

Because the static prefix never mutates between requests, the inference server
computes its KV tensors once and reuses them for every morphological analysis
and few-shot IGT glossing query without fine-tuning.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.morphology.igt_schema import IGTCorpus, IGTRecord

DEFAULT_GRAMMAR_SKETCH = """\
## PUQUINA GRAMMATICAL SKETCH (ISO 639-3: puq)
1. Typology & Word Order:
   - Predominantly SOV (Subject–Object–Verb) with modifier–noun order (possessor + possessed, adjective + noun) and postpositions/case suffixes.
   - Agglutinative morphology with documented Andean contact influence from Quechua (`qu`) and Aimara (`ay`).
2. Colonial Orthography (Oré 1607) -> Phonological Normalization:
   - Initial `v` before consonant -> `/u/` (e.g., `vpalleno` -> `upalleno`).
   - `hu` before vowel -> `/w/` (e.g., `huachunta` -> `wachunta`).
   - `qu` before `e/i`, `c` before `a/o/u` or coda -> `/k/` (`yqui` -> `iki`, `pacas` -> `pakas`).
   - `c` before `e/i`, `ç`, `z` -> `/s/`.
   - Vocalic `y` -> `/i/` (`yqui` -> `iki`).
3. Key Attested Morphemes & Pronominals:
   - `se` / `se-ñi`: 1PL possessive/oblique ('our / us').
   - `po`: 2SG possessive ('thy / your').
   - `-na`: Locative (`LOC`, 'in/on').
   - `guta`: Allative postposition (`ALL`, 'to/toward').
   - `-kuna` (`-cuna`): Plural suffix (`PL`, Quechua contact borrowing).
   - `-ka` (`-ca`): Nominalizer (`NMLZ`, e.g., `ass-ka` 'being/kingdom').
   - `-eno`: Participial / optative-passive verbal suffix (`PTCP.SUBJ` / `OPT.PASS`).
   - `-unta`: 3SG optative/imperative verbal suffix (`OPT.3SG`).
4. Leipzig Glossing Rules (Strict 1:1 Requirement):
   - Every hyphen-separated morpheme in `MORF` MUST align 1:1 with a hyphen-separated gloss in `GLOS`.
   - Never hallucinate unattested morphemes; mark uncertain analyses with `[?]`.
"""


@dataclass(frozen=True, slots=True)
class CachedPrefixArtifact:
    """Immutable static prefix payload with deterministic SHA-256 cache key."""

    prefix_text: str
    prefix_sha256: str
    estimated_tokens: int
    record_count: int
    lexicon_entries: int


def estimate_token_count(text: str) -> int:
    """Conservative BPE token estimator (~1.35 tokens per whitespace word, min len/4)."""
    words = len(text.split())
    return max(int(words * 1.35), len(text) // 4)


def extract_morpheme_lexicon(records: list[IGTRecord]) -> list[tuple[str, str, str]]:
    """Derive a deterministic, sorted (morpheme, gloss_en, gloss_es) lexicon from IGT records."""
    entries: set[tuple[str, str, str]] = set()
    for rec in records:
        for tok in rec.tokens:
            for morph, g_en, g_es in zip(
                tok.morphemes, tok.gloss_en, tok.gloss_es, strict=True
            ):
                entries.add((morph, g_en, g_es))
    return sorted(entries, key=lambda item: (item[0].casefold(), item[1], item[2]))


class PuquinaKVGrammarEngine:
    """Builds and serves KV-cache-friendly prompts loaded with the full Puquina corpus."""

    def __init__(
        self,
        corpus: IGTCorpus,
        *,
        grammar_sketch: str = DEFAULT_GRAMMAR_SKETCH,
        extra_lexicon_lines: list[str] | None = None,
        extra_igt_blocks: list[str] | None = None,
        gloss_lang: Literal["en", "es"] = "en",
        max_prefix_tokens: int = 32_000,
    ) -> None:
        self._corpus = corpus
        self._grammar_sketch = grammar_sketch.strip()
        self._extra_lexicon_lines = extra_lexicon_lines or []
        self._extra_igt_blocks = extra_igt_blocks or []
        self._gloss_lang: Literal["en", "es"] = gloss_lang
        self._max_prefix_tokens = max_prefix_tokens
        self._cached_prefix: CachedPrefixArtifact | None = None

    @classmethod
    def from_modern_resources(
        cls,
        corpus: IGTCorpus,
        *,
        sketch_path: Path = Path("data/interim/modern_grammar_sketch.md"),
        lexicon_path: Path = Path("data/interim/modern_lexicon.json"),
        igt_examples_path: Path = Path("data/interim/modern_igt_examples.jsonl"),
        gloss_lang: Literal["en", "es"] = "en",
        max_prefix_tokens: int = 32_000,
    ) -> PuquinaKVGrammarEngine:
        """Instantiate engine pre-loaded with Emlen et al. (2023) sketch, lexicon, and IGT."""
        grammar_sketch = (
            sketch_path.read_text(encoding="utf-8")
            if sketch_path.exists()
            else DEFAULT_GRAMMAR_SKETCH
        )
        extra_lexicon: list[str] = []
        if lexicon_path.exists():
            lex_data = json.loads(lexicon_path.read_text(encoding="utf-8"))
            for entry in lex_data.get("entries", []):
                variants = ", ".join(
                    f"<{v['form']}>({v['count']})"
                    for v in entry.get("diplomatic_variants", [])[:5]
                )
                extra_lexicon.append(
                    f"- `{entry['headword']}` ‘{entry['gloss_en']}’ | 1607: {variants}"
                )

        extra_igts: list[str] = []
        if igt_examples_path.exists():
            for raw_line in igt_examples_path.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                ex = json.loads(raw_line)
                extra_igts.append(
                    f"[EMLEN2023-EX-{ex['example_number']:03d} | p.{ex['page']}]\n"
                    f"DIPL: {ex['text_diplomatic']}\n"
                    f"MORF: {ex['morpheme_segmentation']}\n"
                    f"GLOS: {ex['gloss_en']}\n"
                    f"TRAD: '{ex['translation_en']}'"
                )

        return cls(
            corpus=corpus,
            grammar_sketch=grammar_sketch,
            extra_lexicon_lines=extra_lexicon,
            extra_igt_blocks=extra_igts,
            gloss_lang=gloss_lang,
            max_prefix_tokens=max_prefix_tokens,
        )

    def build_static_prefix(self) -> CachedPrefixArtifact:
        """Serialize grammar sketch, lexicon, and full IGT corpus into a static prefix.

        The output is strictly deterministic (sorted by `source_id` and lexicon key)
        to maximize KV-cache prefix hit rates across repeated inference calls.
        """
        if self._cached_prefix is not None:
            return self._cached_prefix

        ordered_records = sorted(
            self._corpus.records, key=lambda r: r.provenance.source_id
        )
        lexicon = extract_morpheme_lexicon(ordered_records)

        lexicon_lines = [
            f"- `{morph}` => EN: `{g_en}` | ES: `{g_es}`"
            for morph, g_en, g_es in lexicon
        ] + self._extra_lexicon_lines
        corpus_blocks = [
            rec.to_leipzig_block(gloss_lang=self._gloss_lang)
            for rec in ordered_records
        ] + self._extra_igt_blocks

        sections = [
            "# SYSTEM ROLE: PUQUINA COMPUTATIONAL LINGUIST & MORPHOLOGICAL ANALYZER",
            "You are an expert philologist and computational linguist specializing in Puquina (ISO 639-3: puq). "
            "Use ONLY the attested grammar sketch, morpheme lexicon, and Interlinear Glossed Text (IGT) corpus below "
            "to perform conservative morphological segmentation, Leipzig glossing, and comparative Andean analysis.",
            self._grammar_sketch,
            "## ATTESTED MORPHEME LEXICON",
            "\n".join(lexicon_lines),
            f"## FULL ATTESTED PUQUINA IGT CORPUS ({len(ordered_records)} RECORDS)",
            "\n\n".join(corpus_blocks),
            "## OUTPUT CONTRACT",
            "Always preserve exact 1:1 correspondence between hyphen-delimited morphemes and glosses. "
            "Cite relevant attested `source_id` parallels from the corpus above when justifying an analysis.",
        ]
        prefix_text = "\n\n".join(sections).strip() + "\n"
        est_tokens = estimate_token_count(prefix_text)
        if est_tokens > self._max_prefix_tokens:
            raise ValueError(
                f"Static KV prefix ({est_tokens} est. tokens) exceeds "
                f"max_prefix_tokens={self._max_prefix_tokens}."
            )

        prefix_sha256 = hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()
        self._cached_prefix = CachedPrefixArtifact(
            prefix_text=prefix_text,
            prefix_sha256=prefix_sha256,
            estimated_tokens=est_tokens,
            record_count=len(corpus_blocks),
            lexicon_entries=len(lexicon_lines),
        )
        return self._cached_prefix

    def build_morphological_analysis_messages(
        self,
        diplomatic_text: str,
        *,
        parallel_es: str | None = None,
        parallel_qu: str | None = None,
        parallel_ay: str | None = None,
        response_format: Literal["leipzig", "json"] = "json",
    ) -> list[dict[str, str]]:
        """Construct OpenAI/vLLM/llama.cpp chat messages with a static KV-cached system prefix."""
        prefix = self.build_static_prefix()

        query_lines = [
            "Analyze the following Puquina clause using the attested corpus and grammar above.",
            f"DIPLOMATIC (puq): {diplomatic_text.strip()}",
        ]
        if parallel_es:
            query_lines.append(f"PARALLEL (es): {parallel_es.strip()}")
        if parallel_qu:
            query_lines.append(f"PARALLEL (qu): {parallel_qu.strip()}")
        if parallel_ay:
            query_lines.append(f"PARALLEL (ay): {parallel_ay.strip()}")

        if response_format == "json":
            query_lines.append(
                "Return valid JSON with keys: `text_normalized`, `tokens` "
                "(each having `surface_diplomatic`, `surface_normalized`, `morphemes`, "
                "`gloss_en`, `gloss_es`, `pos`), and `cited_source_ids`."
            )
        else:
            query_lines.append(
                "Return a 4-line Leipzig IGT block (`DIPL`, `NORM`, `MORF`, `GLOS`) "
                "followed by brief philological notes citing attested `source_id`s."
            )

        return [
            {"role": "system", "content": prefix.prefix_text},
            {"role": "user", "content": "\n".join(query_lines)},
        ]

    def build_openai_request_payload(
        self,
        diplomatic_text: str,
        *,
        model: str,
        parallel_es: str | None = None,
        parallel_qu: str | None = None,
        parallel_ay: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: Literal["leipzig", "json"] = "json",
    ) -> dict[str, Any]:
        """Return a complete JSON-serializable payload for vLLM / llama.cpp / OpenAI servers."""
        prefix = self.build_static_prefix()
        messages = self.build_morphological_analysis_messages(
            diplomatic_text,
            parallel_es=parallel_es,
            parallel_qu=parallel_qu,
            parallel_ay=parallel_ay,
            response_format=response_format,
        )
        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": messages,
            # Cache key hint supported by OpenAI prompt-caching / custom vLLM routers
            "extra_body": {"cache_salt": prefix.prefix_sha256[:16]},
        }
        if response_format == "json":
            payload["response_format"] = {"type": "json_object"}
        return payload

    def export_prefix_file(self, output_path: str) -> CachedPrefixArtifact:
        """Write the static KV-cache prefix to disk (e.g., for llama.cpp `--prompt-cache`)."""
        artifact = self.build_static_prefix()
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(artifact.prefix_text)
        return artifact

    def query_openai_compatible(
        self,
        diplomatic_text: str,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        parallel_es: str | None = None,
        parallel_qu: str | None = None,
        parallel_ay: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: Literal["leipzig", "json"] = "json",
    ) -> str:
        """Execute a few-shot morphological analysis against a vLLM / llama.cpp / OpenAI endpoint."""
        from openai import OpenAI

        client = OpenAI(base_url=base_url, api_key=api_key)
        payload = self.build_openai_request_payload(
            diplomatic_text,
            model=model,
            parallel_es=parallel_es,
            parallel_qu=parallel_qu,
            parallel_ay=parallel_ay,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        completion = client.chat.completions.create(
            model=payload["model"],
            messages=payload["messages"],
            temperature=payload["temperature"],
            max_tokens=payload["max_tokens"],
            extra_body=payload.get("extra_body"),
            **({"response_format": payload["response_format"]} if "response_format" in payload else {}),
        )
        content = completion.choices[0].message.content
        return content if content is not None else json.dumps({})

    def query_anthropic_cached(
        self,
        diplomatic_text: str,
        *,
        model: str = "claude-sonnet-4-6",
        api_key: str | None = None,
        parallel_es: str | None = None,
        parallel_qu: str | None = None,
        parallel_ay: str | None = None,
        max_tokens: int = 2048,
        response_format: Literal["leipzig", "json"] = "leipzig",
    ) -> dict[str, Any]:
        """Execute a few-shot Puquina analysis with Anthropic persistent Prompt Caching.

        Returns a dict with `text`, `usage` (including `cache_creation_input_tokens`
        and `cache_read_input_tokens`), and `prefix_sha256`.
        """
        import os

        import anthropic

        prefix = self.build_static_prefix()
        messages = self.build_morphological_analysis_messages(
            diplomatic_text,
            parallel_es=parallel_es,
            parallel_qu=parallel_qu,
            parallel_ay=parallel_ay,
            response_format=response_format,
        )
        client = anthropic.Anthropic(api_key=api_key or os.environ["ANTHROPIC_API_KEY"])
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=[
                {
                    "type": "text",
                    "text": prefix.prefix_text,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": messages[1]["content"]}],
        )
        text_parts = [
            getattr(blk, "text", "") for blk in response.content if getattr(blk, "type", None) == "text"
        ]
        usage = response.usage
        return {
            "text": "\n".join(text_parts).strip(),
            "prefix_sha256": prefix.prefix_sha256,
            "usage": {
                "input_tokens": getattr(usage, "input_tokens", 0),
                "output_tokens": getattr(usage, "output_tokens", 0),
                "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
                "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
            },
        }
