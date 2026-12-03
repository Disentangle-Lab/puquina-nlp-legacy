# Puquina NLP Legacy (`puq`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24769368.svg)](https://doi.org/10.5281/zenodo.24769368)
[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-makitty%2Fpuquina--nlp--legacy-yellow)](https://huggingface.co/datasets/makitty/puquina-nlp-legacy)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: CC BY-SA 4.0](https://img.shields.io/badge/License-CC%20BY--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-sa/4.0/)

Reproducible computational linguistics pipeline, open **Hugging Face** dataset, and **persistent KV-Caching grammar engine** for **Puquina** (ISO 639-3: `puq`), an extinct, extremely low-resource Andean language preserved primarily in Fray Luis Jerónimo de Oré's *Rituale seu Manuale Peruanum* (Naples, 1607).

---

## Published Dataset on Hugging Face

**Dataset Hub:** https://huggingface.co/datasets/makitty/puquina-nlp-legacy

```python
from datasets import load_dataset

# 1. Audited 1607 diplomatic blocks from BNP Oré (1607) 300 DPI scans (train/val/test, zero unit leakage)
dipl = load_dataset("makitty/puquina-nlp-legacy", "diplomatic_1607")

# 2. Interlinear Glossed Text (Leipzig IGT, 90 records)
igt = load_dataset("makitty/puquina-nlp-legacy", "igt_glossed")

# 3. 334-root Puquina lexicon with 1607 spelling variants & Kallawaya/Quechua/Aymara correspondences
lex = load_dataset("makitty/puquina-nlp-legacy", "lexicon")
```

### Resource Highlights
- **`diplomatic_1607` (318 blocks across 57 indexed pages of 426 scanned BNP pages):** Preserves 1607 colonial orthography (`u/v`, `c/z/ç`, `ſ`, `y/i`, `hu`) alongside lexicon-audited language tags (`puq`, `es`, `qu`, `ay`, `la`), phonological normalization, and leakage-free splits strictly grouped by `textual_unit_id` (*train*: 224, *validation*: 36, *test / Doctrina Christiana*: 58).
- **`igt_glossed` (90 Leipzig IGT records):** Validated 1:1 morpheme-to-gloss alignment combining 4-language aligned seed verses (*Pater Noster*) and numbered IGT examples extracted from Emlen, Mossel, van de Kerke & Adelaar (2023).
- **`lexicon` (334 Puquina lexical roots):** Complete Table 12.13 root lexicon with exact 1607 diplomatic variant frequencies and comparative Kallawaya, Quechua, and Aymara correspondences.
- **Persistent KV-Caching Grammar Engine (`src/inference/kv_grammar_engine.py`):** Serializes the full grammatical sketch, 355 lexicon entries, and 90 Leipzig IGT records into a deterministic static prefix (`~26K` tokens, SHA-256 cache key) compatible with **Anthropic Prompt Caching**, **vLLM Automatic Prefix Caching**, **llama.cpp**, and OpenAI-compatible servers — achieving **100% KV cache hits** and **2× speedup** on few-shot Puquina glossing without fine-tuning.

---

## Repository Architecture

```text
puquina-nlp-legacy/
├── data/
│   ├── raw/
│   │   ├── README.md                 # Primary source acquisition guide
│   │   └── sample_ore_1607.json      # Gold 4-language Oré (1607) Pater Noster seed
│   ├── interim/                      # Extracted JSONL, lexicon, IGT & BNP page index
│   └── processed/                    # Hugging Face Parquet/JSONL & DATASET_CARD.md
├── src/
│   ├── extract/
│   │   ├── parser.py                 # 4-language parallel PDF/text parser
│   │   ├── ingest_raw.py             # CLI: extract-modern & 2-phase scan-bnp (120→300 DPI VLM)
│   │   └── parse_modern_grammar.py   # Extractor for Emlen et al. (2023) lexicon, IGT & sketch
│   ├── normalize/
│   │   └── orthography.py            # Colonial 1607 diplomatic → phonological normalizer
│   ├── morphology/
│   │   └── igt_schema.py             # Pydantic v2 IGT schema (1:1 gloss & zero-leakage validation)
│   ├── dataset/
│   │   ├── build_hf_dataset.py       # Leave-one-text-out splits & Parquet/JSONL export
│   │   └── assemble_puquina_corpus.py# Lexicon-guided audit & 3-config HF Hub publisher
│   └── inference/
│       └── kv_grammar_engine.py      # Persistent KV-Caching engine for few-shot glossing
├── tests/                            # 23 pytest unit tests
├── CITATION.cff
├── .zenodo.json
├── Makefile
└── pyproject.toml
```

---

## Quickstart

```bash
# 1. Create virtual environment & install dependencies
make setup

# 2. Run unit test suite (23 tests)
make test

# 3. Extract modern grammar PDF (PyMuPDF + pdfplumber)
python -m src.extract.ingest_raw extract-modern
python -m src.extract.parse_modern_grammar

# 4. Scan 1607 BNP colonial PDFs (Phase 1: 120 DPI index -> Phase 2: 300 DPI diplomatic OCR)
python -m src.extract.ingest_raw scan-bnp --provider anthropic --mode index
python -m src.extract.ingest_raw scan-bnp --provider anthropic --mode transcribe

# 5. Build 3-config Hugging Face dataset (Parquet + JSONL + README.md)
python -m src.dataset.assemble_puquina_corpus build --repo-id makitty/puquina-nlp-legacy
```

---

## Sources & Citation

- **Primary colonial source:** Fray Luis Jerónimo de Oré (1607), *Rituale seu Manuale Peruanum*, Naples (digitized by Biblioteca Nacional del Perú).
- **Modern linguistic analysis & lexicon:** Emlen, Nicholas Q., Arjan Mossel, Simon van de Kerke, and Willem F. H. Adelaar (2023), *Puquina*, in *Oxford Guide to the Languages of the Central Andes* (Matthias Urban, ed., Oxford University Press).

See [`CITATION.cff`](CITATION.cff) for BibTeX / Zenodo citation metadata.
