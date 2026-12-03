---
language:
  - puq
  - es
  - qu
  - ay
  - la
multilinguality:
  - multilingual
  - parallel
size_categories:
  - n<1K
task_categories:
  - translation
  - token-classification
  - text-generation
tags:
  - puquina
  - andean-languages
  - extinct-language
  - low-resource-nlp
  - igt
  - interlinear-glossed-text
  - historical-linguistics
  - kv-caching
license: cc-by-sa-4.0
pretty_name: Puquina NLP Legacy — Colonial 1607 Diplomatic, IGT & Lexicon Corpus
configs:
  - config_name: diplomatic_1607
    default: true
    data_files:
      - split: train
        path: diplomatic_1607/train.parquet
      - split: validation
        path: diplomatic_1607/validation.parquet
      - split: test
        path: diplomatic_1607/test.parquet
  - config_name: igt_glossed
    data_files:
      - split: train
        path: igt_glossed/train.parquet
  - config_name: lexicon
    data_files:
      - split: train
        path: lexicon/train.parquet
---

# Puquina NLP Legacy (`makitty/puquina-nlp-legacy`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24769368.svg)](https://doi.org/10.5281/zenodo.24769368)
[![GitHub](https://img.shields.io/badge/GitHub-Disentangle--Lab%2Fpuquina--nlp--legacy-black)](https://github.com/Disentangle-Lab/puquina-nlp-legacy)

Open, reproducible computational linguistics resources for **Puquina** (ISO 639-3: `puq`), an extinct, extremely low-resource Andean language documented primarily in Fray Luis Jerónimo de Oré's *Rituale seu Manuale Peruanum* (Naples, 1607).

## Dataset Configurations

```python
from datasets import load_dataset

# 1. Audited 1607 diplomatic blocks from BNP Oré (1607) scans (default)
dipl = load_dataset("makitty/puquina-nlp-legacy", "diplomatic_1607")

# 2. Interlinear Glossed Text (Leipzig IGT) examples
igt = load_dataset("makitty/puquina-nlp-legacy", "igt_glossed")

# 3. 334-root Puquina lexicon with 1607 spelling variants & Kallawaya/Quechua/Aymara correspondences
lex = load_dataset("makitty/puquina-nlp-legacy", "lexicon")
```

### 1. `diplomatic_1607` (318 blocks)
High-resolution (300 DPI) paleographic diplomatic transcriptions from the Biblioteca Nacional del Perú (BNP) digitization of Oré (1607), preserving 1607 colonial orthography (`u/v`, `c/z/ç`, `ſ`, `y/i`, `hu`) alongside lexicon-audited language tags and phonological normalizations for Puquina.

**Leakage-free splits (strictly grouped by `textual_unit_id`):**
- `train`: *Bautismo*, *Confirmación*, *Eucaristía*, *Penitencia / Confesionario*, *Index*
- `validation`: *Matrimonio*, *Extremaunción / Morientes*
- `test`: *Doctrina Christiana* (*Pater Noster*, *Credo*, *Mandamientos*, *Sacramentos*)

| Split | Blocks |
| :--- | ---: |
| `test` | 58 |
| `train` | 224 |
| `validation` | 36 |

| Audited Language Tag | Blocks |
| :--- | ---: |
| `ay` | 26 |
| `es` | 79 |
| `la` | 47 |
| `other` | 2 |
| `puq` | 128 |
| `qu` | 36 |

### 2. `igt_glossed` (90 records)
Interlinear Glossed Text (IGT) following the Leipzig Glossing Rules, combining 4-language aligned seed verses (*Pater Noster*) and numbered IGT examples extracted from Emlen, Mossel, van de Kerke & Adelaar (2023).

### 3. `lexicon` (334 entries)
Normalized Puquina lexical roots from Table 12.13 of Emlen et al. (2023), with exact 1607 orthographic variant frequencies and comparative Kallawaya, Quechua, and Aymara correspondences.

### 4. `grammar_sketch/modern_grammar_sketch.md`
Distilled grammatical sketch designed for persistent **KV Caching** (`PuquinaKVGrammarEngine`) so LLMs can perform few-shot Puquina morphological analysis without fine-tuning.

## Sources & Attribution
- **Primary colonial source:** Fray Luis Jerónimo de Oré (1607), *Rituale seu Manuale Peruanum*, Naples (digitized by Biblioteca Nacional del Perú).
- **Modern linguistic analysis & lexicon:** Emlen, Nicholas Q., Arjan Mossel, Simon van de Kerke, and Willem F. H. Adelaar (2023), *Puquina*, in *Oxford Guide to the Languages of the Central Andes* (Matthias Urban, ed., Oxford University Press).
