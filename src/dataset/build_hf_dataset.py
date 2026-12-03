"""Hugging Face dataset builder with leakage-free textual-unit splits.

Generates stratified splits by `textual_unit_id` (plus leave-one-text-out folds),
exports Parquet and JSONL artifacts via Hugging Face `datasets` / PyArrow, and
renders a publication-ready `DATASET_CARD.md`.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict

from src.morphology.igt_schema import IGTCorpus, IGTRecord, SplitName


@dataclass(frozen=True, slots=True)
class LeaveOneTextOutFold:
    """Single leave-one-text-out evaluation fold grouped strictly by textual_unit_id."""

    held_out_unit: str
    train_records: list[IGTRecord]
    test_records: list[IGTRecord]


def load_igt_records(input_path: Path) -> list[IGTRecord]:
    """Load validated IGTRecord objects from a JSONL file or an IGTCorpus JSON file."""
    if input_path.suffix.casefold() == ".json":
        return IGTCorpus.from_json_file(input_path).records

    records: list[IGTRecord] = []
    with input_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            # Only full IGT records (with tokens & provenance) enter the IGT dataset.
            if "provenance" in payload and "tokens" in payload:
                records.append(IGTRecord.model_validate(payload))
            else:
                raise ValueError(
                    f"Line {line_no} in {input_path} is an unglossed intermediate segment; "
                    "add morphemic IGT annotations before building the HF IGT dataset."
                )
    return records


def assign_textual_unit_splits(
    records: list[IGTRecord],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> list[IGTRecord]:
    """Assign leakage-free splits strictly by `textual_unit_id`.

    Units are sorted deterministically by descending size (then ID) and greedily
    assigned to train/validation/test buckets so no `textual_unit_id` ever spans
    multiple splits. When only 1 textual unit exists (e.g., seed corpus), all
    records are assigned to `train`. When 2 units exist, they split into
    `train` and `test`.
    """
    if not records:
        return []

    by_unit: dict[str, list[IGTRecord]] = defaultdict(list)
    for rec in records:
        by_unit[rec.provenance.textual_unit_id].append(rec)

    sorted_units = sorted(
        by_unit.keys(),
        key=lambda u: (-len(by_unit[u]), u),
    )

    unit_split: dict[str, SplitName] = {}
    n_units = len(sorted_units)

    if n_units == 1:
        unit_split[sorted_units[0]] = "train"
    elif n_units == 2:
        unit_split[sorted_units[0]] = "train"
        unit_split[sorted_units[1]] = "test"
    else:
        total_records = len(records)
        target_train = total_records * train_ratio
        target_val = total_records * val_ratio

        counts: dict[SplitName, int] = {"train": 0, "validation": 0, "test": 0}
        # Reserve the two smallest units for test and validation if needed, then fill greedily.
        unit_split[sorted_units[-1]] = "test"
        counts["test"] += len(by_unit[sorted_units[-1]])
        unit_split[sorted_units[-2]] = "validation"
        counts["validation"] += len(by_unit[sorted_units[-2]])

        for unit_id in sorted_units[:-2]:
            unit_size = len(by_unit[unit_id])
            if counts["train"] < target_train:
                chosen: SplitName = "train"
            elif counts["validation"] < target_val:
                chosen = "validation"
            else:
                chosen = "test"
            unit_split[unit_id] = chosen
            counts[chosen] += unit_size

    assigned = [
        rec.model_copy(update={"split": unit_split[rec.provenance.textual_unit_id]})
        for rec in records
    ]

    # Re-validate through IGTCorpus to mathematically guarantee zero leakage.
    IGTCorpus(
        corpus_name="split-integrity-check",
        version="0.1.0",
        records=assigned,
    )
    return assigned


def generate_leave_one_text_out_folds(
    records: list[IGTRecord],
) -> list[LeaveOneTextOutFold]:
    """Generate all leave-one-text-out (LOTO) folds grouped by `textual_unit_id`."""
    units = sorted({rec.provenance.textual_unit_id for rec in records})
    folds: list[LeaveOneTextOutFold] = []
    for held_out in units:
        train = [
            rec.model_copy(update={"split": "train"})
            for rec in records
            if rec.provenance.textual_unit_id != held_out
        ]
        test = [
            rec.model_copy(update={"split": "test"})
            for rec in records
            if rec.provenance.textual_unit_id == held_out
        ]
        folds.append(
            LeaveOneTextOutFold(
                held_out_unit=held_out,
                train_records=train,
                test_records=test,
            )
        )
    return folds


def render_dataset_card(
    corpus_name: str,
    records: list[IGTRecord],
    split_counts: dict[str, int],
) -> str:
    """Generate a complete Hugging Face DATASET_CARD.md with YAML metadata."""
    units = sorted({rec.provenance.textual_unit_id for rec in records})
    total_tokens = sum(len(rec.tokens) for rec in records)
    total_morphemes = sum(len(tok.morphemes) for rec in records for tok in rec.tokens)

    split_table_rows = "\n".join(
        f"| `{split}` | {count} |" for split, count in split_counts.items()
    )
    unit_list = "\n".join(f"- `{u}`" for u in units)

    return f"""---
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

# {corpus_name}

## Dataset Summary

**Puquina NLP Legacy** is an open, reproducible computational linguistics resource for **Puquina** (ISO 639-3: `puq`), an extinct, extremely low-resource Andean language documented primarily in Fray Luis Jerónimo de Oré's *Rituale seu Manuale Peruanum* (Naples, 1607).

Each record pairs:
1. **Colonial diplomatic transcription** (`text_diplomatic`) preserving 1607 graphemic variants (`u/v`, `c/z/ç`, `h`, `y/i`, `hu`).
2. **Phonologically normalized Puquina** (`text_normalized`).
3. **Interlinear Glossed Text (IGT)** following the Leipzig Glossing Rules with strict 1:1 morpheme-to-gloss alignment in both English (`gloss_en`) and Spanish (`gloss_es`).
4. **Four-language parallel alignment** across Puquina (`puq`), Spanish (`es`), Quechua (`qu`), and Aimara (`ay`), plus modern English (`en`).
5. **Exact philological provenance** (`source_id`, `work`, `edition_year`, `page`, `liturgical_section`, `textual_unit_id`, `line_number`).

## Corpus Statistics

- **Total records (clauses/verses):** {len(records)}
- **Total word tokens:** {total_tokens}
- **Total segmented morphemes:** {total_morphemes}
- **Textual units (`textual_unit_id`):** {len(units)}

| Split | Records |
| :--- | ---: |
{split_table_rows}

### Included Textual Units
{unit_list}

## Evaluation Protocol (Leave-One-Text-Out)

Because the entire surviving Puquina corpus comprises roughly 3,750 tokens concentrated in liturgical texts, random sentence-level splitting causes severe lexical and formulaic data leakage. Splits in this dataset are assigned **strictly by `textual_unit_id`** and validated against leakage. For benchmarking morphological segmentation and glossing, we recommend **Leave-One-Text-Out (LOTO)** cross-validation using `generate_leave_one_text_out_folds`.

## Provenance & Ethical Considerations

- Primary colonial texts reflect Catholic liturgical translations produced in the early 17th-century Andes and therefore exhibit liturgical register bias as well as Quechua/Aimara lexical and morphological contact phenomena (e.g., `-kuna`, `kapak`).
- Diplomatic transcriptions are preserved verbatim alongside normalized forms so philologists and NLP researchers can audit every normalization decision.

## Citation

```bibtex
@dataset{{puquina_nlp_legacy_2026,
  title     = {{Puquina NLP Legacy: Open Parallel and Interlinear Glossed Text Corpus for Puquina (puq)}},
  author    = {{Puquina NLP Legacy Contributors}},
  year      = {{2026}},
  note      = {{Primary colonial source: Luis Jerónimo de Oré (1607), Rituale seu Manuale Peruanum.}}
}}
```
"""


def build_and_export_dataset(
    input_path: Path,
    output_dir: Path,
    *,
    corpus_name: str = "puquina-nlp-legacy",
) -> DatasetDict:
    """Build leakage-free HF DatasetDict and export Parquet, JSONL, and DATASET_CARD.md."""
    output_dir.mkdir(parents=True, exist_ok=True)
    records = load_igt_records(input_path)
    split_records = assign_textual_unit_splits(records)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in split_records:
        split_key = rec.split or "train"
        grouped[split_key].append(rec.to_hf_dict())

    ds_dict = DatasetDict(
        {split: Dataset.from_list(rows) for split, rows in grouped.items()}
    )

    split_counts: dict[str, int] = {}
    for split, ds in ds_dict.items():
        split_counts[split] = len(ds)
        parquet_path = output_dir / f"{split}.parquet"
        jsonl_path = output_dir / f"{split}.jsonl"
        ds.to_parquet(str(parquet_path))
        ds.to_json(str(jsonl_path), force_ascii=False)

    card_text = render_dataset_card(corpus_name, split_records, split_counts)
    (output_dir / "DATASET_CARD.md").write_text(card_text, encoding="utf-8")

    return ds_dict


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build leakage-free Hugging Face Parquet/JSONL dataset and DATASET_CARD.md."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/interim/extracted_parallel.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument(
        "--corpus-name",
        type=str,
        default="puquina-nlp-legacy",
    )
    args = parser.parse_args()
    ds_dict = build_and_export_dataset(
        args.input, args.output, corpus_name=args.corpus_name
    )
    summary = {k: len(v) for k, v in ds_dict.items()}
    print(f"Exported Hugging Face dataset splits {summary} -> {args.output}")


if __name__ == "__main__":
    main()
