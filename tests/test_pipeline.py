"""Unit tests for the full puquina-nlp-legacy pipeline.

Validates:
- Loading and schema validation of the Oré (1607) seed corpus.
- Four-language parallel alignment (puq, es, qu, ay).
- Strict 1:1 morpheme-to-gloss correspondence (Leipzig Glossing Rules).
- Diplomatic text vs. token sequence alignment.
- Colonial-to-phonological orthographic normalization.
- 4-language parallel text parsing & interim JSONL extraction.
- Textual-unit split integrity (leave-one-text-out, zero leakage) + HF Parquet/JSONL export.
- Deterministic KV-caching grammar prefix generation.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.dataset.build_hf_dataset import (
    assign_textual_unit_splits,
    build_and_export_dataset,
    generate_leave_one_text_out_folds,
)
from src.extract.parser import extract_directory_to_jsonl, parse_labeled_parallel_text
from src.inference.kv_grammar_engine import PuquinaKVGrammarEngine
from src.morphology.igt_schema import (
    IGTCorpus,
    IGTRecord,
    LanguageCode,
    MorphemeToken,
    ParallelTranslations,
    SourceProvenance,
)
from src.normalize.orthography import PuquinaOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parent.parent
SEED_CORPUS_PATH = REPO_ROOT / "data" / "raw" / "sample_ore_1607.json"


@pytest.fixture()
def seed_corpus() -> IGTCorpus:
    """Load and validate the Oré (1607) Pater Noster seed corpus."""
    return IGTCorpus.from_json_file(SEED_CORPUS_PATH)


def _make_multi_unit_records(seed_corpus: IGTCorpus) -> list[IGTRecord]:
    """Create 3 records belonging to 3 distinct textual units for split/LOTO tests."""
    unit_specs = [
        ("ORE1607-PN-001", "Pater Noster", "ore_1607_pater_noster", "p. 49"),
        ("ORE1607-AM-001", "Ave Maria", "ore_1607_ave_maria", "p. 50"),
        ("ORE1607-CR-001", "Credo", "ore_1607_credo", "p. 51"),
    ]
    out: list[IGTRecord] = []
    for rec, (sid, section, unit_id, page) in zip(seed_corpus.records, unit_specs, strict=True):
        out.append(
            rec.model_copy(
                deep=True,
                update={
                    "provenance": SourceProvenance(
                        source_id=sid,
                        work=rec.provenance.work,
                        edition_year=1607,
                        page=page,
                        liturgical_section=section,
                        textual_unit_id=unit_id,
                        line_number=1,
                    )
                },
            )
        )
    return out


# ---------------------------------------------------------------------------
# 1. IGT Schema & Philological Provenance
# ---------------------------------------------------------------------------


def test_seed_corpus_loads_three_ore_1607_records(seed_corpus: IGTCorpus) -> None:
    """Seed corpus must load cleanly with 3 philologically traced Oré 1607 records."""
    assert seed_corpus.language_iso == "puq"
    assert len(seed_corpus.records) == 3

    source_ids = [rec.provenance.source_id for rec in seed_corpus.records]
    assert source_ids == ["ORE1607-PN-001", "ORE1607-PN-002", "ORE1607-PN-003"]

    for idx, rec in enumerate(seed_corpus.records, start=1):
        assert rec.provenance.edition_year == 1607
        assert rec.provenance.liturgical_section == "Pater Noster"
        assert rec.provenance.line_number == idx
        assert rec.provenance.page == "p. 49"


def test_four_language_parallel_alignment(seed_corpus: IGTCorpus) -> None:
    """All seed records must preserve 4-way parallel alignment: puq, es, qu, ay."""
    expected_langs = [LanguageCode.PUQ, LanguageCode.ES, LanguageCode.QU, LanguageCode.AY]
    for record in seed_corpus.records:
        assert record.translations.has_four_way_andean_alignment is True
        assert record.available_languages == expected_langs
        assert record.translations.es
        assert record.translations.qu
        assert record.translations.ay


def test_morpheme_to_gloss_one_to_one_correspondence(seed_corpus: IGTCorpus) -> None:
    """Every token in the seed corpus must have exact 1:1 morpheme-to-gloss alignment."""
    for record in seed_corpus.records:
        for token in record.tokens:
            assert len(token.morphemes) == len(token.gloss_en) == len(token.gloss_es)
            assert token.morpheme_str
            assert token.gloss_en_str
            assert token.gloss_es_str


def test_morpheme_gloss_mismatch_raises_validation_error() -> None:
    """Pydantic must reject tokens whose morpheme count differs from gloss count."""
    with pytest.raises(ValidationError, match="1:1 morpheme-to-gloss mismatch"):
        MorphemeToken(
            surface_diplomatic="cunana",
            surface_normalized="kunana",
            morphemes=["kuna", "na"],
            gloss_en=["PL"],  # Missing LOC gloss
            gloss_es=["PL", "LOC"],
        )


def test_surface_text_token_mismatch_raises_validation_error(
    seed_corpus: IGTCorpus,
) -> None:
    """IGTRecord must reject drift between text_diplomatic and token surfaces."""
    sample = seed_corpus.records[1]
    with pytest.raises(ValidationError, match="Token sequence mismatch"):
        IGTRecord(
            provenance=sample.provenance,
            text_diplomatic="po mana vpalleno extra",
            text_normalized=sample.text_normalized,
            tokens=sample.tokens,
            translations=sample.translations,
        )


def test_duplicate_source_id_raises_validation_error(seed_corpus: IGTCorpus) -> None:
    """IGTCorpus must enforce globally unique source_id values."""
    duplicated_record = seed_corpus.records[0].model_copy(deep=True)
    with pytest.raises(ValidationError, match="Duplicate source_id"):
        IGTCorpus(
            corpus_name="duplicate-test",
            version="0.1.0",
            records=[seed_corpus.records[0], duplicated_record],
        )


def test_split_integrity_rejects_textual_unit_leakage(seed_corpus: IGTCorpus) -> None:
    """A textual_unit_id must never appear in more than one split (no data leakage)."""
    rec_train = seed_corpus.records[0].model_copy(update={"split": "train"})
    rec_test = seed_corpus.records[1].model_copy(update={"split": "test"})

    with pytest.raises(ValidationError, match="Data leakage detected across splits"):
        IGTCorpus(
            corpus_name="leakage-test",
            version="0.1.0",
            records=[rec_train, rec_test],
        )


def test_split_integrity_accepts_disjoint_textual_units(seed_corpus: IGTCorpus) -> None:
    """Leave-one-text-out splits across disjoint textual units must validate cleanly."""
    multi_unit = _make_multi_unit_records(seed_corpus)
    rec_train = multi_unit[0].model_copy(update={"split": "train"})
    rec_test = multi_unit[1].model_copy(update={"split": "test"})

    corpus = IGTCorpus(
        corpus_name="loto-valid-test",
        version="0.1.0",
        records=[rec_train, rec_test],
    )
    assert corpus.textual_units() == ["ore_1607_ave_maria", "ore_1607_pater_noster"]


def test_leipzig_and_hf_serialization(seed_corpus: IGTCorpus) -> None:
    """Records must render valid Leipzig blocks and flat Hugging Face dicts."""
    first = seed_corpus.records[0]

    leipzig_en = first.to_leipzig_block(gloss_lang="en")
    assert "ORE1607-PN-001" in leipzig_en
    assert "kuna-na" in leipzig_en
    assert "PL-LOC" in leipzig_en

    hf_row = first.to_hf_dict()
    assert hf_row["source_id"] == "ORE1607-PN-001"
    assert hf_row["text_diplomatic"] == "Se ñi yqui hanigo pacas cunana ascheno"
    assert hf_row["text_normalized"] == "se ñi iki hanigo pakas kunana ascheno"
    assert hf_row["translation_qu"] == "Yayaycu hanac pachacunapi cac"
    assert isinstance(hf_row["tokens"], list)
    assert len(hf_row["tokens"]) == 7


def test_blank_optional_translation_rejected() -> None:
    """Optional translation fields cannot be whitespace-only strings."""
    with pytest.raises(ValidationError, match="cannot be blank whitespace"):
        ParallelTranslations(es="Padre nuestro", qu="   ")


# ---------------------------------------------------------------------------
# 2. Orthography Normalizer (Diplomatic vs. Phonological)
# ---------------------------------------------------------------------------


def test_orthography_normalizer_matches_seed_corpus(seed_corpus: IGTCorpus) -> None:
    """Normalizer must preserve diplomatic forms and reproduce seed phonological forms."""
    normalizer = PuquinaOrthographyNormalizer()
    for record in seed_corpus.records:
        res = normalizer.normalize_text(record.text_diplomatic)
        assert res.text_diplomatic == record.text_diplomatic
        assert res.text_normalized == record.text_normalized


def test_orthography_normalizer_colonial_variants() -> None:
    """Verify colonial 1607 rules: u/v, c/z/ç, qu, hu, y/i, while preserving ch and h."""
    normalizer = PuquinaOrthographyNormalizer()

    res_v = normalizer.normalize_word("vpalleno")
    assert res_v.text_diplomatic == "vpalleno"
    assert res_v.text_normalized == "upalleno"
    assert "initial_v_consonant_to_u" in res_v.applied_rules

    res_hu = normalizer.normalize_word("huachunta")
    assert res_hu.text_normalized == "wachunta"
    assert "hu_to_w" in res_hu.applied_rules

    res_cedilla = normalizer.normalize_word("çapaz")
    assert res_cedilla.text_diplomatic == "çapaz"
    assert res_cedilla.text_normalized == "sapas"
    assert "cedilla_z_to_s" in res_cedilla.applied_rules


# ---------------------------------------------------------------------------
# 3. 4-Language Parallel Parser
# ---------------------------------------------------------------------------


def test_parse_labeled_parallel_text_four_languages() -> None:
    """Parser must extract aligned puq/es/qu/ay blocks with section & line provenance."""
    sample_doc = """
    Pater Noster
    [puq] Se ñi yqui hanigo pacas cunana ascheno
    [es] Padre nuestro que estas en los cielos
    [qu] Yayaycu hanac pachacunapi cac
    [ay] Auquisa alakh pachana cancta

    Puquina: po mana vpalleno
    Español: sanctificado sea el tu nombre
    Quechua: sutiyqui muchhasca cachun
    Aimara: sutima yupaychata cancpa
    """
    segments = parse_labeled_parallel_text(sample_doc, page="p. 49")
    assert len(segments) == 2
    assert segments[0].source_id == "ORE1607-PN-001"
    assert segments[0].textual_unit_id == "ore_1607_pater_noster"
    assert segments[0].text_normalized == "se ñi iki hanigo pakas kunana ascheno"
    assert segments[0].qu == "Yayaycu hanac pachacunapi cac"
    assert segments[1].source_id == "ORE1607-PN-002"
    assert segments[1].text_diplomatic == "po mana vpalleno"
    assert segments[1].text_normalized == "po mana upalleno"


def test_extract_directory_to_jsonl(tmp_path: Path) -> None:
    """Extracting data/raw must emit valid JSONL rows from the seed JSON corpus."""
    out_jsonl = tmp_path / "extracted_parallel.jsonl"
    count = extract_directory_to_jsonl(REPO_ROOT / "data" / "raw", out_jsonl)
    assert count == 3
    assert out_jsonl.exists()


# ---------------------------------------------------------------------------
# 4. Hugging Face Dataset Builder & Leave-One-Text-Out Splits
# ---------------------------------------------------------------------------


def test_leave_one_text_out_folds_and_splits(seed_corpus: IGTCorpus) -> None:
    """LOTO folds and stratified textual-unit splits must have zero unit overlap."""
    multi_unit = _make_multi_unit_records(seed_corpus)

    assigned = assign_textual_unit_splits(multi_unit)
    split_map = {rec.provenance.textual_unit_id: rec.split for rec in assigned}
    assert set(split_map.values()) == {"train", "validation", "test"}

    folds = generate_leave_one_text_out_folds(multi_unit)
    assert len(folds) == 3
    for fold in folds:
        train_units = {r.provenance.textual_unit_id for r in fold.train_records}
        test_units = {r.provenance.textual_unit_id for r in fold.test_records}
        assert test_units == {fold.held_out_unit}
        assert train_units.isdisjoint(test_units)


def test_build_and_export_hf_dataset(tmp_path: Path) -> None:
    """Builder must export Parquet, JSONL, and DATASET_CARD.md cleanly."""
    ds_dict = build_and_export_dataset(SEED_CORPUS_PATH, tmp_path)
    assert "train" in ds_dict
    assert len(ds_dict["train"]) == 3
    assert (tmp_path / "train.parquet").exists()
    assert (tmp_path / "train.jsonl").exists()

    card_path = tmp_path / "DATASET_CARD.md"
    assert card_path.exists()
    card_text = card_path.read_text(encoding="utf-8")
    assert "language:\n  - puq" in card_text
    assert "Leave-One-Text-Out" in card_text


# ---------------------------------------------------------------------------
# 5. Persistent KV-Caching Grammar Engine
# ---------------------------------------------------------------------------


def test_kv_grammar_engine_deterministic_prefix(seed_corpus: IGTCorpus) -> None:
    """Static KV prefix must be byte-identical and deterministic across engine instances."""
    engine_a = PuquinaKVGrammarEngine(seed_corpus, gloss_lang="en")
    engine_b = PuquinaKVGrammarEngine(seed_corpus, gloss_lang="en")

    prefix_a = engine_a.build_static_prefix()
    prefix_b = engine_b.build_static_prefix()

    assert prefix_a.prefix_sha256 == prefix_b.prefix_sha256
    assert prefix_a.prefix_text == prefix_b.prefix_text
    assert prefix_a.record_count == 3
    assert prefix_a.lexicon_entries >= 10
    assert "ORE1607-PN-001" in prefix_a.prefix_text
    assert "PUQUINA GRAMMATICAL SKETCH" in prefix_a.prefix_text

    payload = engine_a.build_openai_request_payload(
        "po mana vpalleno",
        model="Qwen/Qwen2.5-32B-Instruct",
        parallel_es="sanctificado sea el tu nombre",
    )
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][0]["content"] == prefix_a.prefix_text
    assert payload["extra_body"]["cache_salt"] == prefix_a.prefix_sha256[:16]
    assert payload["response_format"] == {"type": "json_object"}
