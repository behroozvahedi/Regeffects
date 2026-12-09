#!/usr/bin/env python
"""
consolidate_test_species_predictions.py

Data-management-only script (NOT part of the Regeffects/EMPRES GitHub repo).

Consolidates Camous's per-species per-EMPRES-model TSV files for the 10
held-out new test species into:

    1) Four unified per-EMPRES-model CSV files (one per EMPRES 1-4), each
       covering all 10 held-out test species, with the same per-fold column
       pattern that generate_predictions_new_test_species.py produces for
       EMPRES 0.

    2) One all-models CSV that adds the four new per-EMPRES-model columns
       to a copy of the existing EMPRES_0 + PhytoExpr B + PhytoExpr C
       "with_PhytoExpr" file. The output covers all 7 models
       (EMPRES 0-4 + PhytoExpr B + PhytoExpr C) in a single flat table.

Input file convention (Camous, generate_review_predictions_hd5.py, 2026)
-----------------------------------------------------------------------
    predictions_{species}_{model_suffix}.tsv, e.g.
        predictions_Actinidia chinensis_none.tsv     -> EMPRES 1
        predictions_Actinidia chinensis_pred.tsv     -> EMPRES 2
        predictions_Actinidia chinensis_emb.tsv      -> EMPRES 3
        predictions_Actinidia chinensis_a2z.tsv      -> EMPRES 4

    Per-file columns (long format, 5 rows per sequence, one per fold):
        gene-transcript, test_group,
        model_1_pred, model_2_pred2, model_3_pred, model_4_pred, model_5_pred

    'gene-transcript' is f"{gene}-{transcript}" from data.review.csv
    (prepare.sequences.review.py), stored in the review .h5 files as a 40-byte
    string (S40). Keys longer than 40 bytes (Vigna unguiculata) are therefore
    cut to their first 40 bytes. The files no longer carry gene, transcript or
    TPM.

How rows are linked
-------------------
    gene, transcript and median_TPM are taken from the EMPRES 0 standalone file
    (--empres0_file, written by generate_predictions_new_test_species.py from
    data.review.csv). For every EMPRES 0 row the key f"{gene}-{transcript}" is
    built; Camous's key is matched exactly, or, if it is exactly 40 bytes long
    and has no exact match, on the first 40 bytes of the full key. Prefixes
    shared by more than one EMPRES 0 row are not used (reported). Camous rows
    that cannot be linked are kept in the per-EMPRES file with empty
    gene/transcript and reported.

Column pattern of the output files
----------------------------------
    EMPRES_{X}_pred_new_test_species.csv:
        gene-transcript, gene, species, transcript, median_TPM,
        EMPRES_{X}_pred_median_TPM1, ..., EMPRES_{X}_pred_median_TPM5

    where EMPRES_{X}_pred_median_TPM{f} = mean(model_1_pred..model_5_pred)
    of Camous's file for that (key, test_group=f), i.e. the top-5 ensemble of
    fold f -- the same definition as EMPRES 0's per-fold ensemble columns.

    EMPRES_all_models_pred_new_test_species_with_PhytoExpr.csv:
        the --base_file rows and columns, plus EMPRES_{1..4}_pred_median_TPM{1..5},
        joined on (gene, species, transcript).

CLI
---
    --input_dir      Directory holding Camous's 40 predictions_*.tsv files.
    --output_dir     Directory in which to write the 5 output CSVs.
                     Default: same as --input_dir.
    --base_file      The existing EMPRES 0 + PhytoExpr B/C joined CSV to
                     extend into the all-models file.
    --empres0_file   The EMPRES 0 standalone CSV (gene, species, transcript,
                     median_TPM per sequence). Default:
                     {directory of --base_file}/EMPRES_0_pred_new_test_species.csv
    --key_bytes      Width of Camous's stored key (default 40, the S40 column).
"""

import os
import glob
import argparse

import numpy as np
import pandas as pd


# ------------------------------------------------------------
# Camous model-suffix -> EMPRES type
# ------------------------------------------------------------
MODEL_SUFFIX_TO_EMPRES_TYPE = [
    ("_none.tsv", 1),   # EMPRES 1 (PlantCad only)
    ("_pred.tsv", 2),   # EMPRES 2 (PlantCad + a2z predictions)
    ("_emb.tsv",  3),   # EMPRES 3 (PlantCad + a2z embeddings)
    ("_a2z.tsv",  4),   # EMPRES 4 (a2z embeddings only)
]

CAMOUS_KEY_COL = "gene-transcript"
CAMOUS_MODEL_PRED_COLS = [
    "model_1_pred",
    "model_2_pred2",   # typo preserved from Camous's generate_*predictions_hd5.py
    "model_3_pred",
    "model_4_pred",
    "model_5_pred",
]

# Default paths on GenomeDK
DEFAULT_INPUT_DIR  = "/faststorage/project/sieve/WP2/DATA/REVIEW/PRED/"
DEFAULT_OUTPUT_DIR = None  # None -> same as --input_dir
DEFAULT_BASE_FILE  = (
    "/faststorage/project/sieve/Behrooz/WP2/Datasets/REVIEW/"
    "EMPRES_0_pred_new_test_species_with_PhytoExpr.csv"
)


def parse_species_and_type(basename):
    """
    Split 'predictions_{species}_{suffix}.tsv' into (species, empres_type).

    Species names contain a single space (no underscores between genus and
    species), so we cannot naively split on '_'. Instead we identify the
    four known suffixes at the tail of the filename.
    """
    if not basename.startswith("predictions_"):
        return None, None
    for suffix, empres_type in MODEL_SUFFIX_TO_EMPRES_TYPE:
        if basename.endswith(suffix):
            species = basename[len("predictions_"):-len(suffix)]
            return species, empres_type
    return None, None


def truncate_bytes(s, n):
    """First n bytes of s (UTF-8), as Camous's S{n} h5 column stores it."""
    return s.encode("utf-8")[:n].decode("utf-8", errors="ignore")


def build_key_map(empres0, key_bytes):
    """
    Per species: {Camous key -> (gene, transcript, median_TPM)}.

    Returns (key_map, report) where key_map[species] maps both the full key
    f"{gene}-{transcript}" and, where unique, its first `key_bytes` bytes.
    """
    key_map, report = {}, {}
    for species, sub in empres0.groupby("species", sort=False):
        full = (sub["gene"].astype(str) + "-" + sub["transcript"].astype(str)).tolist()
        vals = list(zip(sub["gene"].astype(str), sub["transcript"].astype(str), sub["median_TPM"]))
        m = {}
        full_counts = pd.Series(full).value_counts()
        n_dup_full = int((full_counts > 1).sum())
        for k, v in zip(full, vals):
            if full_counts[k] == 1:          # a key used by several EMPRES 0 rows is not linked
                m[k] = v
        prefixes = pd.Series([truncate_bytes(k, key_bytes) for k in full])
        counts = prefixes.value_counts()
        n_long = sum(len(k.encode("utf-8")) > key_bytes for k in full)
        n_ambiguous = 0
        for k, p, v in zip(full, prefixes, vals):
            if p != k:
                if counts[p] == 1:
                    m.setdefault(p, v)
                else:
                    n_ambiguous += 1
        key_map[species] = m
        report[species] = dict(n_rows=len(full), n_long_keys=n_long,
                               n_ambiguous_prefix=n_ambiguous, n_duplicate_full_keys=n_dup_full)
    return key_map, report


def consolidate_one_empres_type(input_dir, empres_type, key_map, key_bytes):
    """
    Read every Camous file for `empres_type` in `input_dir`, compute the
    per-fold top-5 ensemble per sequence, pivot long -> wide, attach gene,
    transcript and median_TPM, and concatenate across species.
    """
    matching = []
    for path in sorted(glob.glob(os.path.join(input_dir, "predictions_*.tsv"))):
        basename = os.path.basename(path)
        species, etype = parse_species_and_type(basename)
        if species is None or etype != empres_type:
            continue
        matching.append((species, path))

    if not matching:
        raise FileNotFoundError(
            f"No Camous TSV files found for EMPRES type {empres_type} in {input_dir}"
        )

    print(f"\n[EMPRES {empres_type}] found {len(matching)} per-species TSV file(s)")
    per_species = []
    fold_cols = [f"EMPRES_{empres_type}_pred_median_TPM{f}" for f in range(1, 6)]

    for species, path in matching:
        raw = pd.read_csv(path, sep="\t", dtype={CAMOUS_KEY_COL: str}, keep_default_na=False,
                          na_values=["", "nan", "NaN"])

        # Basic sanity
        required = {CAMOUS_KEY_COL, "test_group", *CAMOUS_MODEL_PRED_COLS}
        missing = required - set(raw.columns)
        if missing:
            raise ValueError(
                f"{os.path.basename(path)} is missing required columns: {sorted(missing)} "
                f"(columns found: {list(raw.columns)})"
            )
        raw["test_group"] = raw["test_group"].astype(int)
        bad_groups = set(raw["test_group"].unique()) - {1, 2, 3, 4, 5}
        if bad_groups:
            raise ValueError(f"{os.path.basename(path)}: unexpected test_group values {sorted(bad_groups)}")
        if raw[CAMOUS_MODEL_PRED_COLS].isna().any().any():
            raise ValueError(f"{os.path.basename(path)}: missing prediction values")

        # Duplicated (key, test_group) rows: collapse only if their values are identical.
        n_before = len(raw)
        dup_mask = raw.duplicated(subset=[CAMOUS_KEY_COL, "test_group"], keep=False)
        n_dupes = int(raw.duplicated(subset=[CAMOUS_KEY_COL, "test_group"]).sum())
        conflicting_keys = set()
        if n_dupes > 0:
            spread = (raw[dup_mask].groupby([CAMOUS_KEY_COL, "test_group"])[CAMOUS_MODEL_PRED_COLS]
                      .agg(lambda x: x.max() - x.min()).max(axis=1))
            conflicting_keys = set(spread[spread > 0].index.get_level_values(0))
            raw = raw.groupby([CAMOUS_KEY_COL, "test_group"], as_index=False, sort=False)[
                CAMOUS_MODEL_PRED_COLS].mean()
            note = ("values identical" if not conflicting_keys
                    else f"WARNING: values differ for {len(conflicting_keys):,} keys (different sequences "
                         f"sharing one key); these keys are not linked")
            print(f"  {species:28s}: {n_before:>8,} rows -> {len(raw):>8,} after collapsing "
                  f"{n_dupes:,} duplicated (key, test_group) rows ({note})")
        else:
            print(f"  {species:28s}: {n_before:>8,} rows, no duplicates")

        # Per-fold top-5 ensemble: mean over the 5 top-K model predictions of that fold.
        raw["fold_ensemble"] = raw[CAMOUS_MODEL_PRED_COLS].mean(axis=1)

        # Pivot long -> wide keyed on the Camous key
        wide = raw.pivot(index=CAMOUS_KEY_COL, columns="test_group", values="fold_ensemble")
        wide = wide.rename(columns=lambda f: f"EMPRES_{empres_type}_pred_median_TPM{int(f)}")
        for col in fold_cols:
            if col not in wide.columns:
                print(f"    WARNING: column '{col}' missing for {species}; filled with NaN.")
                wide[col] = np.nan
        wide = wide[fold_cols].reset_index()
        n_incomplete = int(wide[fold_cols].isna().any(axis=1).sum())
        if n_incomplete:
            print(f"    WARNING: {n_incomplete:,} sequences of {species} lack a prediction for at least one fold.")

        # Link to gene / transcript / median_TPM from the EMPRES 0 standalone file
        m = key_map.get(species, {})
        if not m:
            print(f"    WARNING: species '{species}' is not in the EMPRES 0 file; no row can be linked.")
        linked = [None if k in conflicting_keys else m.get(k) for k in wide[CAMOUS_KEY_COL]]
        wide.insert(1, "gene", [v[0] if v else np.nan for v in linked])
        wide.insert(2, "species", species)
        wide.insert(3, "transcript", [v[1] if v else np.nan for v in linked])
        wide.insert(4, "median_TPM", [v[2] if v else np.nan for v in linked])
        n_unlinked = int(sum(v is None for v in linked))
        n_trunc = int(sum(len(k.encode("utf-8")) == key_bytes for k in wide[CAMOUS_KEY_COL]))
        n_dup_link = int(wide.dropna(subset=["gene"]).duplicated(subset=["gene", "transcript"]).sum())
        print(f"    {len(wide):,} sequences; {len(wide) - n_unlinked:,} linked to EMPRES 0 rows, "
              f"{n_unlinked:,} not linked; {n_trunc:,} keys are {key_bytes} bytes long (possibly cut)")
        if n_dup_link:
            raise ValueError(f"{species}: {n_dup_link:,} Camous keys link to the same (gene, transcript)")

        per_species.append(wide)

    combined = pd.concat(per_species, ignore_index=True)
    combined = combined[[CAMOUS_KEY_COL, "gene", "species", "transcript", "median_TPM"] + fold_cols]
    print(f"[EMPRES {empres_type}] combined shape: {combined.shape}; "
          f"not linked: {int(combined['gene'].isna().sum()):,}")
    return combined


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Consolidate Camous's per-species per-EMPRES-model TSV prediction "
            "files (EMPRES 1-4) into 4 unified per-EMPRES-model CSVs plus a "
            "single all-7-models CSV that includes EMPRES 0 and PhytoExpr B/C."
        )
    )
    parser.add_argument(
        "--input_dir", type=str, default=DEFAULT_INPUT_DIR,
        help=f"Directory holding Camous's 40 predictions_*.tsv files "
             f"(default: {DEFAULT_INPUT_DIR}).",
    )
    parser.add_argument(
        "--output_dir", type=str, default=DEFAULT_OUTPUT_DIR,
        help="Directory in which to write the output CSVs (default: same as --input_dir).",
    )
    parser.add_argument(
        "--base_file", type=str, default=DEFAULT_BASE_FILE,
        help=f"The EMPRES 0 + PhytoExpr B/C joined CSV to extend into the "
             f"all-models CSV (default: {DEFAULT_BASE_FILE}).",
    )
    parser.add_argument(
        "--empres0_file", type=str, default=None,
        help="EMPRES 0 standalone CSV with gene, species, transcript, median_TPM "
             "(default: EMPRES_0_pred_new_test_species.csv next to --base_file).",
    )
    parser.add_argument(
        "--key_bytes", type=int, default=40,
        help="Width in bytes of Camous's stored 'gene-transcript' key (default 40).",
    )
    args = parser.parse_args()

    input_dir  = args.input_dir
    output_dir = args.output_dir if args.output_dir is not None else input_dir
    base_file  = args.base_file
    empres0_file = (args.empres0_file if args.empres0_file is not None else
                    os.path.join(os.path.dirname(base_file), "EMPRES_0_pred_new_test_species.csv"))
    key_bytes = args.key_bytes

    os.makedirs(output_dir, exist_ok=True)

    print("Configuration:")
    print(f"  INPUT_DIR    = {input_dir}")
    print(f"  OUTPUT_DIR   = {output_dir}")
    print(f"  BASE_FILE    = {base_file}")
    print(f"  EMPRES0_FILE = {empres0_file}")
    print(f"  KEY_BYTES    = {key_bytes}")

    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    for p in (base_file, empres0_file):
        if not os.path.exists(p):
            raise FileNotFoundError(f"File not found: {p}")

    # ------------------------------------------------------------------
    # 0) Key map from the EMPRES 0 standalone file
    # ------------------------------------------------------------------
    empres0 = pd.read_csv(empres0_file, usecols=["gene", "species", "transcript", "median_TPM"],
                          dtype={"gene": str, "species": str, "transcript": str},
                          keep_default_na=False, na_values=["", "nan", "NaN"])
    key_map, key_report = build_key_map(empres0, key_bytes)
    print(f"\nEMPRES 0 file: {len(empres0):,} rows, {empres0['species'].nunique()} species")
    for sp, r in key_report.items():
        print(f"  {sp:28s}: {r['n_rows']:>8,} rows; keys > {key_bytes} bytes: {r['n_long_keys']:,}; "
              f"ambiguous {key_bytes}-byte prefixes: {r['n_ambiguous_prefix']:,}; "
              f"duplicate full keys: {r['n_duplicate_full_keys']:,}")

    # ------------------------------------------------------------------
    # 1) One unified file per EMPRES 1-4
    # ------------------------------------------------------------------
    unified = {}
    for empres_type in (1, 2, 3, 4):
        df = consolidate_one_empres_type(input_dir, empres_type, key_map, key_bytes)
        out_path = os.path.join(
            output_dir, f"EMPRES_{empres_type}_pred_new_test_species.csv"
        )
        df.to_csv(out_path, index=False)
        print(f"  Wrote {out_path}  (shape {df.shape})")
        unified[empres_type] = df

    # ------------------------------------------------------------------
    # 2) All-7-models file (EMPRES 0-4 + PhytoExpr B + PhytoExpr C)
    # ------------------------------------------------------------------
    print()
    print("=" * 79)
    print("Building all-models file")
    print("=" * 79)
    base = pd.read_csv(base_file, dtype={"gene": str, "species": str, "transcript": str})
    print(f"Loaded base file: shape {base.shape}")
    print(f"  columns: {list(base.columns)}")

    join_keys = ["gene", "species", "transcript"]
    for key in join_keys:
        if key not in base.columns:
            raise ValueError(f"Base file is missing required column '{key}'.")

    all_models = base.copy()

    for empres_type in (1, 2, 3, 4):
        empres_cols = [
            f"EMPRES_{empres_type}_pred_median_TPM{f}" for f in range(1, 6)
        ]
        df_add = unified[empres_type].dropna(subset=["gene"])[join_keys + empres_cols]

        n_before = len(all_models)
        all_models = all_models.merge(df_add, on=join_keys, how="left", validate="many_to_one")
        n_after = len(all_models)
        if n_after != n_before:
            raise RuntimeError(f"EMPRES {empres_type} merge changed row count: {n_before:,} -> {n_after:,}")

        n_unmatched = int(all_models[empres_cols[0]].isna().sum())
        pct = 100.0 * n_unmatched / max(n_after, 1)
        print(f"  EMPRES {empres_type}: merged; {n_unmatched:,} / {n_after:,} "
              f"({pct:.2f}%) base rows have no matching EMPRES {empres_type} prediction")

    out_all = os.path.join(
        output_dir,
        "EMPRES_all_models_pred_new_test_species_with_PhytoExpr.csv",
    )
    all_models.to_csv(out_all, index=False)
    print(f"\nWrote {out_all}  (shape {all_models.shape})")

    # Rows with a prediction from every model (for a like-for-like comparison)
    pred_first_cols = [c for c in all_models.columns if c.endswith("_pred_median_TPM1")]
    n_all = int(all_models[pred_first_cols].notna().all(axis=1).sum())
    print(f"Rows with predictions from all {len(pred_first_cols)} models: {n_all:,} / {len(all_models):,}")

    # ------------------------------------------------------------------
    # 3) Final summary
    # ------------------------------------------------------------------
    print()
    print("=" * 79)
    print("Summary of output files")
    print("=" * 79)
    for empres_type in (1, 2, 3, 4):
        p = os.path.join(output_dir, f"EMPRES_{empres_type}_pred_new_test_species.csv")
        sz = os.path.getsize(p) / (1024 ** 2)
        print(f"  {p}  ({sz:.2f} MiB)")
    p = out_all
    sz = os.path.getsize(p) / (1024 ** 2)
    print(f"  {p}  ({sz:.2f} MiB)")

    print("\nDone.")


if __name__ == "__main__":
    main()
