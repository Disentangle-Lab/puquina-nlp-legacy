"""Assemble, audit, and package the complete multi-config Hugging Face dataset.

Combines:
1. `diplomatic_1607`: 300 DPI diplomatic blocks from BNP Oré (1607) with
   lexicon-guided language-ID auditing (against Emlen et al. 2023 Table 12.13),
   phonological normalization for Puquina blocks, and leakage-free textual-unit splits.
2. `igt_glossed`: Gold 4-language seed IGT records + all Leipzig IGT examples
   extracted from Emlen, Mossel, van de Kerke & Adelaar (2023).
3. `lexicon`: Complete 334-root Puquina lexicon with 1607 diplomatic variants,
   attestation frequencies, and Kallawaya / Quechua / Aymara correspondences.

Exports Parquet + JSONL + `README.md` (with HF YAML `configs:`) to `data/processed/hf_repo/`.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import typer
from datasets import Dataset
from huggingface_hub import HfApi

from src.morphology.igt_schema import IGTCorpus
from src.normalize.orthography import PuquinaOrthographyNormalizer

app = typer.Typer(
    name="assemble-puquina-corpus",
    help="Audit BNP 1607 transcriptions and build the 3-config Hugging Face dataset.",
    add_completion=False,
)

_TOKEN_RE = re.compile(r"[A-Za-zÁÉÍÓÚÑáéíóúñçſ]+")

# Diagnostic markers for colonial Andean language boundary auditing.
_PUQ_MARKERS = {
    "señ", "sen", "guta", "ascheno", "aschano", "hanta", "suma", "yqui", "iqui",
    "pacas", "menut", "chusc", "chuscu", "hamp", "quiguri", "quiguiri", "raago",
    "atago", "encha", "vpall", "upall", "huachunta", "wachunta", "pampache",
    "quespineñsuma", "apurey", "po", "no", "chu", "hanigo", "vppa",
}
_AY_MARKERS = {
    "taque", "haque", "naca", "nacana", "hua", "taqui", "chachana", "auquisa",
    "mancapacha", "sutima", "cancpa", "aymara", "satana", "pachana", "nanacaru",
    "canca", "churipa", "alakh", "alaxpacha", "yuspagara",
}
_QU_MARKERS = {
    "yayaycu", "ñocaycu", "cachun", "manta", "pachacunapi", "quichhua", "quichua",
    "churin", "runa", "yachachiy", "huchayoc", "cayniyqui", "sutiyqui", "muchhasca",
    "hamuchun", "ñoca", "paypa", "cunan", "allin", "munayniyqui",
}
_OTHER_LANG_MARKERS = {
    "guarani", "tupã", "ñande", "mochica", "yungas", "che", "ore", "ava",
}


def _norm_lookup_token(tok: str) -> str:
    return tok.replace("ſ", "s").casefold()


def load_puquina_lexicon_forms(lexicon_path: Path) -> set[str]:
    """Build a set of attested 1607 diplomatic & normalized Puquina stems from Table 12.13."""
    forms: set[str] = set(_PUQ_MARKERS)
    if not lexicon_path.exists():
        return forms
    data = json.loads(lexicon_path.read_text(encoding="utf-8"))
    for entry in data.get("entries", []):
        for part in re.split(r"[,;/~\s]+", entry.get("headword", "")):
            clean = part.strip("- ").casefold()
            if len(clean) >= 2:
                forms.add(clean)
        for var in entry.get("diplomatic_variants", []):
            clean = _norm_lookup_token(re.sub(r"[\[\]{}]", "", var.get("form", ""))).strip()
            if len(clean) >= 2:
                forms.add(clean)
    return forms


def map_bnp_textual_unit(source_pdf: str, page: int) -> tuple[str, str]:
    """Map a BNP 1607 (PDF, page) pair to (textual_unit_id, liturgical_section)."""
    if "Parte1" in source_pdf:
        if page <= 85:
            return ("ore_1607_bautismo", "De Sacramento Baptismi")
        if page <= 96:
            return ("ore_1607_confirmacion", "De Sacramento Confirmationis")
        if page <= 135:
            return ("ore_1607_eucaristia", "De Sacramento Eucharistiae & Protestatio Fidei")
        return ("ore_1607_penitencia", "De Sacramento Poenitentiae")
    if "Parte2" in source_pdf:
        if page <= 40:
            return ("ore_1607_penitencia", "De Sacramento Poenitentiae & Confesionario")
        if page <= 95:
            return ("ore_1607_matrimonio", "De Sacramento Matrimonii")
        return ("ore_1607_extremauncion_morientes", "Extremaunción y Oraciones para Moribundos")
    if "Parte3" in source_pdf:
        if page <= 135:
            return ("ore_1607_doctrina_christiana", "Doctrina Christiana (Oraciones y Catecismo)")
        return ("ore_1607_index", "Index Omnium Contentorum")
    return ("ore_1607_misc", "Uncategorized")


def audit_language_tag(
    text: str,
    vlm_tag: str,
    puq_lexicon: set[str],
) -> tuple[str, int, float, str]:
    """Audit a VLM language tag against the Puquina lexicon and Andean diagnostic markers.

    Returns:
        (audited_tag, puq_hits, puq_ratio, audit_note)
    """
    tokens = [_norm_lookup_token(t) for t in _TOKEN_RE.findall(text)]
    if not tokens:
        return (vlm_tag, 0, 0.0, "empty_tokens")

    puq_hits = sum(
        1
        for t in tokens
        if t in puq_lexicon or any(t.startswith(m) and len(m) >= 4 for m in _PUQ_MARKERS)
    )
    ay_hits = sum(
        1
        for t in tokens
        if t in _AY_MARKERS or t.endswith(("naca", "nacana", "pahua", "taqui"))
    )
    qu_hits = sum(
        1
        for t in tokens
        if t in _QU_MARKERS or t.endswith(("yqui", "manta", "cunapi", "cachun", "ycu"))
    )
    other_hits = sum(1 for t in tokens if t in _OTHER_LANG_MARKERS)

    puq_ratio = round(puq_hits / len(tokens), 3)

    # Check explicit language headings inside the block
    low = text.replace("ſ", "s").casefold()
    if "en la lengua mochica" in low or "en la guarani" in low or other_hits >= 3:
        if vlm_tag == "puq" and puq_ratio < 0.2:
            return ("other", puq_hits, puq_ratio, "reclassified_other_indigenous_heading")

    # If VLM tagged `puq`, verify it isn't a mislabeled Aimara or Quechua transition block.
    if vlm_tag == "puq":
        if ay_hits >= 3 and ay_hits > puq_hits and puq_ratio < 0.25:
            return ("ay", puq_hits, puq_ratio, f"reclassified_puq_to_ay(ay={ay_hits},puq={puq_hits})")
        if qu_hits >= 3 and qu_hits > puq_hits and puq_ratio < 0.25:
            return ("qu", puq_hits, puq_ratio, f"reclassified_puq_to_qu(qu={qu_hits},puq={puq_hits})")

    return (vlm_tag, puq_hits, puq_ratio, "confirmed")


def assign_unit_splits_for_diplomatic(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign leakage-free train/validation/test splits strictly by `textual_unit_id`."""
    # Deterministic liturgical unit split:
    # - test: Doctrina Christiana (Pater Noster, Credo, Mandamientos — canonical benchmark!)
    # - validation: Matrimonio & Extremaunción
    # - train: Bautismo, Confirmación, Eucaristía, Penitencia/Confesionario, Index
    unit_to_split = {
        "ore_1607_doctrina_christiana": "test",
        "ore_1607_matrimonio": "validation",
        "ore_1607_extremauncion_morientes": "validation",
    }
    for row in rows:
        row["split"] = unit_to_split.get(row["textual_unit_id"], "train")
    return rows


def build_hf_repo(
    *,
    bnp_raw_jsonl: Path = Path("data/interim/bnp_1607_raw.jsonl"),
    modern_lexicon_json: Path = Path("data/interim/modern_lexicon.json"),
    modern_igt_jsonl: Path = Path("data/interim/modern_igt_examples.jsonl"),
    modern_sketch_md: Path = Path("data/interim/modern_grammar_sketch.md"),
    seed_igt_json: Path = Path("data/raw/sample_ore_1607.json"),
    output_dir: Path = Path("data/processed/hf_repo"),
    repo_id: str = "makitty/puquina-nlp-legacy",
) -> dict[str, Any]:
    """Assemble and export the 3-config Hugging Face dataset repository."""
    output_dir.mkdir(parents=True, exist_ok=True)
    normalizer = PuquinaOrthographyNormalizer()
    puq_lexicon = load_puquina_lexicon_forms(modern_lexicon_json)

    # ------------------------------------------------------------------
    # Config 1: diplomatic_1607 (Audited BNP Oré 1607 blocks)
    # ------------------------------------------------------------------
    diplomatic_rows: list[dict[str, Any]] = []
    audit_changes = Counter()
    if bnp_raw_jsonl.exists():
        raw_blocks = [
            json.loads(line)
            for line in bnp_raw_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for idx, blk in enumerate(raw_blocks, start=1):
            src_pdf = blk["source_pdf"]
            page = int(blk["page"])
            block_idx = int(blk.get("block_index", idx))
            vlm_tag = blk["language_tag"]
            dipl_text = blk["diplomatic_text"]

            audited_tag, puq_hits, puq_ratio, audit_note = audit_language_tag(
                dipl_text, vlm_tag, puq_lexicon
            )
            if audited_tag != vlm_tag:
                audit_changes[f"{vlm_tag}->{audited_tag}"] += 1

            unit_id, section = map_bnp_textual_unit(src_pdf, page)
            text_norm = (
                normalizer.normalize_text(dipl_text.replace("ſ", "s")).text_normalized
                if audited_tag == "puq"
                else ""
            )
            part_num = "P1" if "Parte1" in src_pdf else ("P2" if "Parte2" in src_pdf else "P3")
            diplomatic_rows.append(
                {
                    "source_id": f"ORE1607-{part_num}-p{page:03d}-b{block_idx:02d}",
                    "source_pdf": src_pdf,
                    "page": page,
                    "block_index": block_idx,
                    "textual_unit_id": unit_id,
                    "liturgical_section": section,
                    "language_tag_vlm": vlm_tag,
                    "language_tag": audited_tag,
                    "puquina_lexicon_hits": puq_hits,
                    "puquina_lexical_ratio": puq_ratio,
                    "audit_note": audit_note,
                    "text_diplomatic": dipl_text,
                    "text_normalized": text_norm,
                    "paleographic_notes": blk.get("notes", ""),
                }
            )

    assign_unit_splits_for_diplomatic(diplomatic_rows)
    dipl_dir = output_dir / "diplomatic_1607"
    dipl_dir.mkdir(parents=True, exist_ok=True)
    dipl_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in diplomatic_rows:
        dipl_by_split[row["split"]].append(row)

    dipl_split_counts: dict[str, int] = {}
    for split_name, split_rows in sorted(dipl_by_split.items()):
        ds = Dataset.from_list(split_rows)
        ds.to_parquet(str(dipl_dir / f"{split_name}.parquet"))
        ds.to_json(str(dipl_dir / f"{split_name}.jsonl"), force_ascii=False)
        dipl_split_counts[split_name] = len(split_rows)

    # ------------------------------------------------------------------
    # Config 2: igt_glossed (Seed 4-lang gold + Emlen et al. 2023 IGT)
    # ------------------------------------------------------------------
    igt_rows: list[dict[str, Any]] = []
    if seed_igt_json.exists():
        seed_corpus = IGTCorpus.from_json_file(seed_igt_json)
        for rec in seed_corpus.records:
            hf_d = rec.to_hf_dict()
            igt_rows.append(
                {
                    "source_id": hf_d["source_id"],
                    "source_collection": "ore_1607_seed_4lang",
                    "page": hf_d["page"],
                    "textual_unit_id": hf_d["textual_unit_id"],
                    "text_diplomatic": hf_d["text_diplomatic"],
                    "text_normalized": hf_d["text_normalized"],
                    "morpheme_segmentation": hf_d["morpheme_segmentation"],
                    "gloss_en": hf_d["gloss_en"],
                    "gloss_es": hf_d["gloss_es"],
                    "translation_en": hf_d["translation_en"],
                    "translation_es": hf_d["translation_es"],
                    "translation_qu": hf_d["translation_qu"],
                    "translation_ay": hf_d["translation_ay"],
                }
            )

    if modern_igt_jsonl.exists():
        for line in modern_igt_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ex = json.loads(line)
            dipl = ex["text_diplomatic"]
            igt_rows.append(
                {
                    "source_id": f"EMLEN2023-EX-{int(ex['example_number']):03d}",
                    "source_collection": "emlen_et_al_2023_oxford",
                    "page": f"p. {ex['page']}",
                    "textual_unit_id": (
                        "ore_1607_pater_noster"
                        if int(ex["page"]) >= 90
                        else "emlen_2023_grammar_examples"
                    ),
                    "text_diplomatic": dipl,
                    "text_normalized": normalizer.normalize_text(
                        dipl.replace("ſ", "s")
                    ).text_normalized,
                    "morpheme_segmentation": ex["morpheme_segmentation"],
                    "gloss_en": ex["gloss_en"],
                    "gloss_es": "",
                    "translation_en": ex["translation_en"],
                    "translation_es": "",
                    "translation_qu": "",
                    "translation_ay": "",
                }
            )

    igt_dir = output_dir / "igt_glossed"
    igt_dir.mkdir(parents=True, exist_ok=True)
    if igt_rows:
        ds_igt = Dataset.from_list(igt_rows)
        ds_igt.to_parquet(str(igt_dir / "train.parquet"))
        ds_igt.to_json(str(igt_dir / "train.jsonl"), force_ascii=False)

    # ------------------------------------------------------------------
    # Config 3: lexicon (334 Puquina lexical roots from Table 12.13)
    # ------------------------------------------------------------------
    lexicon_rows: list[dict[str, Any]] = []
    if modern_lexicon_json.exists():
        lex_payload = json.loads(modern_lexicon_json.read_text(encoding="utf-8"))
        for idx, entry in enumerate(lex_payload.get("entries", []), start=1):
            lexicon_rows.append(
                {
                    "entry_id": f"PUQ-LEX-{idx:03d}",
                    "headword": entry["headword"],
                    "gloss_en": entry["gloss_en"],
                    "diplomatic_variants_json": json.dumps(
                        entry["diplomatic_variants"], ensure_ascii=False
                    ),
                    "total_attestations": int(entry["total_attestations"]),
                    "kallawaya": entry.get("kallawaya", ""),
                    "other_languages": entry.get("other_languages", ""),
                    "source_page": int(entry["page"]),
                }
            )

    lex_dir = output_dir / "lexicon"
    lex_dir.mkdir(parents=True, exist_ok=True)
    if lexicon_rows:
        ds_lex = Dataset.from_list(lexicon_rows)
        ds_lex.to_parquet(str(lex_dir / "train.parquet"))
        ds_lex.to_json(str(lex_dir / "train.jsonl"), force_ascii=False)

    # Copy distilled grammar sketch into repo for KV-caching users
    if modern_sketch_md.exists():
        sketch_dest = output_dir / "grammar_sketch" / "modern_grammar_sketch.md"
        sketch_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(modern_sketch_md, sketch_dest)

    # ------------------------------------------------------------------
    # Write Hugging Face README.md (DATASET_CARD with multi-config YAML)
    # ------------------------------------------------------------------
    audited_lang_counts = Counter(r["language_tag"] for r in diplomatic_rows)
    readme_text = _render_multi_config_card(
        repo_id=repo_id,
        dipl_total=len(diplomatic_rows),
        dipl_split_counts=dipl_split_counts,
        audited_lang_counts=dict(audited_lang_counts),
        igt_total=len(igt_rows),
        lex_total=len(lexicon_rows),
    )
    (output_dir / "README.md").write_text(readme_text, encoding="utf-8")

    return {
        "output_dir": str(output_dir),
        "diplomatic_1607": {"total": len(diplomatic_rows), "splits": dipl_split_counts, "langs": dict(audited_lang_counts), "audit_changes": dict(audit_changes)},
        "igt_glossed": {"total": len(igt_rows)},
        "lexicon": {"total": len(lexicon_rows)},
    }


def _render_multi_config_card(
    *,
    repo_id: str,
    dipl_total: int,
    dipl_split_counts: dict[str, int],
    audited_lang_counts: dict[str, int],
    igt_total: int,
    lex_total: int,
) -> str:
    split_rows = "\n".join(f"| `{k}` | {v} |" for k, v in dipl_split_counts.items())
    lang_rows = "\n".join(f"| `{k}` | {v} |" for k, v in sorted(audited_lang_counts.items()))
    return f"""---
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

# Puquina NLP Legacy (`{repo_id}`)

Open, reproducible computational linguistics resources for **Puquina** (ISO 639-3: `puq`), an extinct, extremely low-resource Andean language documented primarily in Fray Luis Jerónimo de Oré's *Rituale seu Manuale Peruanum* (Naples, 1607).

## Dataset Configurations

```python
from datasets import load_dataset

# 1. Audited 1607 diplomatic blocks from BNP Oré (1607) scans (default)
dipl = load_dataset("{repo_id}", "diplomatic_1607")

# 2. Interlinear Glossed Text (Leipzig IGT) examples
igt = load_dataset("{repo_id}", "igt_glossed")

# 3. 334-root Puquina lexicon with 1607 spelling variants & Kallawaya/Quechua/Aymara correspondences
lex = load_dataset("{repo_id}", "lexicon")
```

### 1. `diplomatic_1607` ({dipl_total} blocks)
High-resolution (300 DPI) paleographic diplomatic transcriptions from the Biblioteca Nacional del Perú (BNP) digitization of Oré (1607), preserving 1607 colonial orthography (`u/v`, `c/z/ç`, `ſ`, `y/i`, `hu`) alongside lexicon-audited language tags and phonological normalizations for Puquina.

**Leakage-free splits (strictly grouped by `textual_unit_id`):**
- `train`: *Bautismo*, *Confirmación*, *Eucaristía*, *Penitencia / Confesionario*, *Index*
- `validation`: *Matrimonio*, *Extremaunción / Morientes*
- `test`: *Doctrina Christiana* (*Pater Noster*, *Credo*, *Mandamientos*, *Sacramentos*)

| Split | Blocks |
| :--- | ---: |
{split_rows}

| Audited Language Tag | Blocks |
| :--- | ---: |
{lang_rows}

### 2. `igt_glossed` ({igt_total} records)
Interlinear Glossed Text (IGT) following the Leipzig Glossing Rules, combining 4-language aligned seed verses (*Pater Noster*) and numbered IGT examples extracted from Emlen, Mossel, van de Kerke & Adelaar (2023).

### 3. `lexicon` ({lex_total} entries)
Normalized Puquina lexical roots from Table 12.13 of Emlen et al. (2023), with exact 1607 orthographic variant frequencies and comparative Kallawaya, Quechua, and Aymara correspondences.

### 4. `grammar_sketch/modern_grammar_sketch.md`
Distilled grammatical sketch designed for persistent **KV Caching** (`PuquinaKVGrammarEngine`) so LLMs can perform few-shot Puquina morphological analysis without fine-tuning.

## Sources & Attribution
- **Primary colonial source:** Fray Luis Jerónimo de Oré (1607), *Rituale seu Manuale Peruanum*, Naples (digitized by Biblioteca Nacional del Perú).
- **Modern linguistic analysis & lexicon:** Emlen, Nicholas Q., Arjan Mossel, Simon van de Kerke, and Willem F. H. Adelaar (2023), *Puquina*, in *Oxford Guide to the Languages of the Central Andes* (Matthias Urban, ed., Oxford University Press).
"""


@app.command("build")
def build_cmd(
    output_dir: Path = typer.Option(
        Path("data/processed/hf_repo"), "--output-dir", "-o"
    ),
    repo_id: str = typer.Option("makitty/puquina-nlp-legacy", "--repo-id"),
) -> None:
    """Build the 3-config Hugging Face dataset locally in `data/processed/hf_repo/`."""
    stats = build_hf_repo(output_dir=output_dir, repo_id=repo_id)
    typer.echo(json.dumps(stats, ensure_ascii=False, indent=2))


@app.command("push")
def push_cmd(
    repo_id: str = typer.Option("makitty/puquina-nlp-legacy", "--repo-id"),
    folder: Path = typer.Option(Path("data/processed/hf_repo"), "--folder"),
    private: bool = typer.Option(
        False, "--private/--public", help="Create/push as a private or public HF dataset."
    ),
) -> None:
    """Upload the assembled `hf_repo` folder to the Hugging Face Hub."""
    if not folder.exists():
        raise typer.BadParameter(f"Dataset folder not found: {folder}. Run `build` first.")
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    url = api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload Puquina NLP Legacy 3-config dataset (diplomatic_1607, igt_glossed, lexicon)",
    )
    typer.echo(f"Uploaded successfully -> {url}")


if __name__ == "__main__":
    app()
