---
language:
  - puq
  - es
  - qu
  - ay
multilinguality:
  - parallel
  - multilingual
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
  - low-resource
  - igt
  - interlinear-glossed-text
  - historical-linguistics
license: cc-by-sa-4.0
pretty_name: Puquina NLP Legacy — Parallel & IGT Corpus (Oré 1607)
---

# puquina-nlp-legacy

## Dataset Summary

**Puquina NLP Legacy** is an open, reproducible computational linguistics resource for **Puquina** (ISO 639-3: `puq`), an extinct, extremely low-resource Andean language documented primarily in Fray Luis Jerónimo de Oré's *Rituale seu Manuale Peruanum* (Naples, 1607).

Each record pairs:
1. **Colonial diplomatic transcription** (`text_diplomatic`) preserving 1607 graphemic variants (`u/v`, `c/z/ç`, `h`, `y/i`, `hu`).
2. **Phonologically normalized Puquina** (`text_normalized`).
3. **Interlinear Glossed Text (IGT)** following the Leipzig Glossing Rules with strict 1:1 morpheme-to-gloss alignment in both English (`gloss_en`) and Spanish (`gloss_es`).
4. **Four-language parallel alignment** across Puquina (`puq`), Spanish (`es`), Quechua (`qu`), and Aimara (`ay`), plus modern English (`en`).
5. **Exact philological provenance** (`source_id`, `work`, `edition_year`, `page`, `liturgical_section`, `textual_unit_id`, `line_number`).

## Corpus Statistics

- **Total records (clauses/verses):** 3
- **Total word tokens:** 16
- **Total segmented morphemes:** 22
- **Textual units (`textual_unit_id`):** 1

| Split | Records |
| :--- | ---: |
| `train` | 3 |

### Included Textual Units
- `ore_1607_pater_noster`

## Evaluation Protocol (Leave-One-Text-Out)

Because the entire surviving Puquina corpus comprises roughly 3,750 tokens concentrated in liturgical texts, random sentence-level splitting causes severe lexical and formulaic data leakage. Splits in this dataset are assigned **strictly by `textual_unit_id`** and validated against leakage. For benchmarking morphological segmentation and glossing, we recommend **Leave-One-Text-Out (LOTO)** cross-validation using `generate_leave_one_text_out_folds`.

## Provenance & Ethical Considerations

- Primary colonial texts reflect Catholic liturgical translations produced in the early 17th-century Andes and therefore exhibit liturgical register bias as well as Quechua/Aimara lexical and morphological contact phenomena (e.g., `-kuna`, `kapak`).
- Diplomatic transcriptions are preserved verbatim alongside normalized forms so philologists and NLP researchers can audit every normalization decision.

## Citation

```bibtex
@dataset{puquina_nlp_legacy_2026,
  title     = {Puquina NLP Legacy: Open Parallel and Interlinear Glossed Text Corpus for Puquina (puq)},
  author    = {Puquina NLP Legacy Contributors},
  year      = {2026},
  note      = {Primary colonial source: Luis Jerónimo de Oré (1607), Rituale seu Manuale Peruanum.}
}
```
