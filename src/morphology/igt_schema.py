"""Pydantic v2 data models for Puquina Interlinear Glossed Text (IGT) validation.

Enforces philological provenance, strict 1:1 morpheme-to-gloss correspondence
(Leipzig Glossing Rules), four-language parallel alignment (puq/es/qu/ay), and
leakage-free textual-unit split integrity.
"""

from __future__ import annotations

import json
import re
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_PUNCT_STRIP_RE = re.compile(r"^[\s.,;:!?()\[\]\"'«»—–-]+|[\s.,;:!?()\[\]\"'«»—–-]+$")


class LanguageCode(StrEnum):
    """ISO 639-3 / ISO 639-1 codes for the four Oré (1607) parallel languages."""

    PUQ = "puq"  # Puquina
    ES = "es"    # Español
    QU = "qu"    # Quechua
    AY = "ay"    # Aimara


SplitName = Literal["train", "validation", "test"]
CertaintyLevel = Literal["high", "medium", "low", "reconstructed"]
LoanwordSource = Literal["qu", "ay", "es", "la"]


def _clean_token_for_comparison(token: str) -> str:
    """Strip surrounding punctuation and lowercase a word token for alignment checks."""
    return _PUNCT_STRIP_RE.sub("", token).casefold()


class SourceProvenance(BaseModel):
    """Philological provenance metadata ensuring exact traceability to primary sources."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    source_id: str = Field(
        ...,
        min_length=3,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$",
        description="Unique philological identifier (e.g., 'ORE1607-PN-001').",
    )
    work: str = Field(
        ...,
        min_length=3,
        description="Primary source work and bibliographic edition.",
    )
    edition_year: int = Field(
        ...,
        ge=1500,
        le=2100,
        description="Publication year of the primary source edition (e.g., 1607).",
    )
    page: str = Field(
        ...,
        min_length=1,
        description="Exact page or folio reference (e.g., 'p. 49', 'f. 49r').",
    )
    liturgical_section: str = Field(
        ...,
        min_length=1,
        description="Liturgical or textual section name (e.g., 'Pater Noster').",
    )
    textual_unit_id: str = Field(
        ...,
        min_length=2,
        pattern=r"^[a-z0-9][a-z0-9_-]*$",
        description="Canonical textual unit ID used for leave-one-text-out dataset splits.",
    )
    line_number: int = Field(
        ...,
        ge=1,
        description="1-based line or verse number within the liturgical section.",
    )
    philological_notes: str | None = Field(
        default=None,
        description="Optional scholarly commentary on orthography, loans, or paleography.",
    )
    editorial_certainty: CertaintyLevel = Field(
        default="high",
        description="Philological confidence level of the reading and analysis.",
    )


class MorphemeToken(BaseModel):
    """Word-level IGT token enforcing strict 1:1 morpheme-to-gloss alignment."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    surface_diplomatic: str = Field(
        ...,
        min_length=1,
        description="Word form preserving original colonial orthography (e.g., 'vpalleno').",
    )
    surface_normalized: str = Field(
        ...,
        min_length=1,
        description="Phonologically normalized word form (e.g., 'upalleno').",
    )
    morphemes: list[str] = Field(
        ...,
        min_length=1,
        description="Ordered list of segmented morphemes for this word.",
    )
    gloss_en: list[str] = Field(
        ...,
        min_length=1,
        description="Leipzig-style morpheme glosses in English (1:1 with morphemes).",
    )
    gloss_es: list[str] = Field(
        ...,
        min_length=1,
        description="Leipzig-style morpheme glosses in Spanish (1:1 with morphemes).",
    )
    pos: str | None = Field(
        default=None,
        description="Universal Dependencies or linguistic part-of-speech tag.",
    )
    loanword_source: LoanwordSource | None = Field(
        default=None,
        description="Donor language if the stem or affix is an attested borrowing.",
    )

    @field_validator("morphemes", "gloss_en", "gloss_es")
    @classmethod
    def _validate_non_empty_items(cls, items: list[str]) -> list[str]:
        cleaned: list[str] = []
        for idx, item in enumerate(items):
            stripped = item.strip()
            if not stripped:
                raise ValueError(f"Element at index {idx} must be a non-empty string.")
            cleaned.append(stripped)
        return cleaned

    @model_validator(mode="after")
    def _validate_morpheme_gloss_alignment(self) -> MorphemeToken:
        n_morph = len(self.morphemes)
        n_en = len(self.gloss_en)
        n_es = len(self.gloss_es)
        if not (n_morph == n_en == n_es):
            raise ValueError(
                f"1:1 morpheme-to-gloss mismatch in token '{self.surface_diplomatic}': "
                f"morphemes={n_morph}, gloss_en={n_en}, gloss_es={n_es}."
            )
        return self

    @staticmethod
    def _join_leipzig(parts: list[str]) -> str:
        """Join morphemes or glosses with '-' while preserving clitic '=' boundaries."""
        if not parts:
            return ""
        out = parts[0]
        for part in parts[1:]:
            if part.startswith(("=", "-")):
                out += part
            else:
                out += f"-{part}"
        return out

    @property
    def morpheme_str(self) -> str:
        """Return hyphen-segmented morpheme representation."""
        return self._join_leipzig(self.morphemes)

    @property
    def gloss_en_str(self) -> str:
        """Return hyphen-aligned English Leipzig gloss representation."""
        return self._join_leipzig(self.gloss_en)

    @property
    def gloss_es_str(self) -> str:
        """Return hyphen-aligned Spanish Leipzig gloss representation."""
        return self._join_leipzig(self.gloss_es)


class ParallelTranslations(BaseModel):
    """Parallel translations aligned to the Puquina clause/verse."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    es: str = Field(
        ...,
        min_length=1,
        description="Aligned Spanish text (e.g., colonial Spanish from Oré 1607).",
    )
    qu: str | None = Field(
        default=None,
        description="Aligned Quechua text from Oré 1607.",
    )
    ay: str | None = Field(
        default=None,
        description="Aligned Aimara text from Oré 1607.",
    )
    en: str | None = Field(
        default=None,
        description="Modern English free translation for benchmark interoperability.",
    )

    @field_validator("qu", "ay", "en")
    @classmethod
    def _reject_blank_optional(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Optional translation field cannot be blank whitespace.")
        return value

    @property
    def has_four_way_andean_alignment(self) -> bool:
        """Return True if es, qu, and ay are all populated (4-way with puq)."""
        return bool(self.es and self.qu and self.ay)


class IGTRecord(BaseModel):
    """Single validated Interlinear Glossed Text (IGT) sentence or verse record."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    provenance: SourceProvenance
    text_diplomatic: str = Field(
        ...,
        min_length=1,
        description="Exact colonial diplomatic transcription in Puquina.",
    )
    text_normalized: str = Field(
        ...,
        min_length=1,
        description="Phonologically normalized Puquina transcription.",
    )
    tokens: list[MorphemeToken] = Field(
        ...,
        min_length=1,
        description="Word-level tokens with morphemic segmentation and bilingual glosses.",
    )
    translations: ParallelTranslations
    split: SplitName | None = Field(
        default=None,
        description="Optional dataset split assigned by textual unit.",
    )

    @model_validator(mode="after")
    def _validate_surface_token_alignment(self) -> IGTRecord:
        diplomatic_words = [
            w for w in (_clean_token_for_comparison(t) for t in self.text_diplomatic.split()) if w
        ]
        token_words = [
            _clean_token_for_comparison(tok.surface_diplomatic) for tok in self.tokens
        ]
        if diplomatic_words != token_words:
            raise ValueError(
                f"Token sequence mismatch for '{self.provenance.source_id}': "
                f"text_diplomatic words {diplomatic_words} != "
                f"token surface_diplomatic {token_words}."
            )
        return self

    @property
    def available_languages(self) -> list[LanguageCode]:
        """List the canonical four-language codes present in this record."""
        langs: list[LanguageCode] = [LanguageCode.PUQ, LanguageCode.ES]
        if self.translations.qu:
            langs.append(LanguageCode.QU)
        if self.translations.ay:
            langs.append(LanguageCode.AY)
        return langs

    def to_leipzig_block(self, gloss_lang: Literal["en", "es"] = "en") -> str:
        """Render a standard 4-line Leipzig IGT block suitable for KV-cache prompts."""
        segmented = " ".join(tok.morpheme_str for tok in self.tokens)
        glossed = " ".join(
            tok.gloss_en_str if gloss_lang == "en" else tok.gloss_es_str
            for tok in self.tokens
        )
        translation = (
            self.translations.en
            if gloss_lang == "en" and self.translations.en
            else self.translations.es
        )
        header = (
            f"[{self.provenance.source_id} | {self.provenance.liturgical_section} "
            f"{self.provenance.page}, l.{self.provenance.line_number}]"
        )
        return (
            f"{header}\n"
            f"DIPL: {self.text_diplomatic}\n"
            f"NORM: {self.text_normalized}\n"
            f"MORF: {segmented}\n"
            f"GLOS: {glossed}\n"
            f"TRAD: '{translation}'"
        )

    def to_hf_dict(self) -> dict[str, Any]:
        """Serialize record to a flat, Hugging Face / Arrow-friendly dictionary."""
        return {
            "source_id": self.provenance.source_id,
            "work": self.provenance.work,
            "edition_year": self.provenance.edition_year,
            "page": self.provenance.page,
            "liturgical_section": self.provenance.liturgical_section,
            "textual_unit_id": self.provenance.textual_unit_id,
            "line_number": self.provenance.line_number,
            "editorial_certainty": self.provenance.editorial_certainty,
            "philological_notes": self.provenance.philological_notes or "",
            "text_diplomatic": self.text_diplomatic,
            "text_normalized": self.text_normalized,
            "morpheme_segmentation": " ".join(tok.morpheme_str for tok in self.tokens),
            "gloss_en": " ".join(tok.gloss_en_str for tok in self.tokens),
            "gloss_es": " ".join(tok.gloss_es_str for tok in self.tokens),
            "tokens": [tok.model_dump() for tok in self.tokens],
            "translation_es": self.translations.es,
            "translation_qu": self.translations.qu or "",
            "translation_ay": self.translations.ay or "",
            "translation_en": self.translations.en or "",
            "split": self.split or "",
        }


class IGTCorpus(BaseModel):
    """Validated collection of Puquina IGT records with split-leakage protection."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    corpus_name: str = Field(..., min_length=1)
    version: str = Field(..., min_length=1)
    language_iso: Literal["puq"] = "puq"
    records: list[IGTRecord] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_corpus_integrity(self) -> IGTCorpus:
        seen_ids: set[str] = set()
        unit_to_splits: dict[str, set[SplitName]] = {}

        for record in self.records:
            sid = record.provenance.source_id
            if sid in seen_ids:
                raise ValueError(f"Duplicate source_id detected in corpus: '{sid}'.")
            seen_ids.add(sid)

            if record.split is not None:
                unit_id = record.provenance.textual_unit_id
                unit_to_splits.setdefault(unit_id, set()).add(record.split)

        leaking_units = {
            unit_id: sorted(splits)
            for unit_id, splits in unit_to_splits.items()
            if len(splits) > 1
        }
        if leaking_units:
            raise ValueError(
                "Data leakage detected across splits for textual_unit_id(s): "
                f"{leaking_units}. Each textual unit must belong to exactly one split."
            )
        return self

    @classmethod
    def from_json_file(cls, path: Path | str) -> IGTCorpus:
        """Load and validate an IGTCorpus from a UTF-8 JSON file."""
        file_path = Path(path)
        raw_data = json.loads(file_path.read_text(encoding="utf-8"))
        return cls.model_validate(raw_data)

    def textual_units(self) -> list[str]:
        """Return sorted unique textual_unit_id values in the corpus."""
        return sorted({rec.provenance.textual_unit_id for rec in self.records})
