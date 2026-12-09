#!/usr/bin/env python
"""
validate_predictions_new_test_species_all_models.py

Compute MSE and Pearson correlation coefficient between observed log-TPM and
predicted log-TPM for ALL SEVEN model families on the entirely held-out new
(test) species dataset:

    PhytoExpr Model B
    PhytoExpr Model C
    EMPRES 0
    EMPRES 1
    EMPRES 2
    EMPRES 3
    EMPRES 4

using the all-models joined predictions CSV produced by
consolidate_test_species_predictions.py
(EMPRES_all_models_pred_new_test_species_with_PhytoExpr.csv).

For each of the seven model families, metrics are computed at two levels:
  - per-fold             : one (MSE, Pearson_r) pair per CV fold (five in total).
  - Across all CV folds  : mean of the five per-fold predictions per gene, then
                           scored once (this parallels the across-fold
                           ensembling logic used in aggregate_predictions.py
                           for the training species).

All metrics are at GENE level: the joined file has one row per gene-transcript
record, so the predictions of all transcripts of a gene are averaged (per fold
and across folds), and each gene contributes one (observed, predicted) pair.
The observed value is the same for all transcripts of a gene.

Both levels are further computed at two scopes:
  - per species : separately for each held-out test species.
  - overall     : 'Mean of species', the unweighted mean of the per-species
                  MSE and Pearson_r values (n_samples = total number of genes).

Optional --obs_table (per-gene table with columns species, gene and --obs_col,
in linear TPM, e.g. median_TPM_check/gene_mean_median_TPM.csv written by
add_median_TPM_test_species.py) replaces the 'median_TPM' column of the joined
file, which holds the mean TPM across runs. Every gene must match.

All predicted values in the joined file, and the log10(1 + median_TPM)
transformation applied here to the observed values, are in log10(1 + TPM)
space. The observed 'median_TPM' column in the joined file is in linear TPM
scale and is log-transformed by this script into a new 'log_median_TPM' column.

CLI mirrors the other scripts in this repository:
    --save_dir     Directory containing the joined predictions CSV; also where
                   the output metrics CSV is written.
    --joined_file  Full path to the all-models joined predictions CSV.
                   Default: {save_dir}/EMPRES_all_models_pred_new_test_species_with_PhytoExpr.csv
    --out_file     Full path to the output metrics CSV.
                   Default: {save_dir}/validation_test_species_all_models.csv
"""

import os
import argparse

import numpy as np
import pandas as pd


# Label used everywhere the across-fold aggregate appears (fold column value
# and printed section header). Changed from "ensemble" for output clarity.
ACROSS_FOLDS_LABEL = "Across all CV folds"


def score(pred, obs):
    """
    Compute (n_valid, MSE, Pearson_r) for a predicted vector against an
    observed vector, dropping any position where either is NaN or infinite.
    Returns (n, NaN, NaN) if fewer than 2 valid pairs remain (Pearson_r is
    undefined for n < 2).
    """
    pred = np.asarray(pred, dtype=np.float64)
    obs  = np.asarray(obs,  dtype=np.float64)
    mask = np.isfinite(pred) & np.isfinite(obs)
    n = int(mask.sum())
    if n < 2:
        return n, float("nan"), float("nan")
    p = pred[mask]
    o = obs[mask]
    mse = float(np.mean((p - o) ** 2))
    r = float(np.corrcoef(p, o)[0, 1])
    return n, mse, r


def main():
    # ------------------------------------------------------------------
    # 1) Parse CLI
    # ------------------------------------------------------------------
    parser = argparse.ArgumentParser(
        description=(
            "Validate test-species predictions from all 7 model families "
            "(PhytoExpr Model B, PhytoExpr Model C, EMPRES 0, EMPRES 1, "
            "EMPRES 2, EMPRES 3, EMPRES 4) against observed "
            "log10(1 + median_TPM) values."
        )
    )
    parser.add_argument(
        "--save_dir", type=str, required=True,
        help=(
            "Directory containing the all-models joined predictions CSV and "
            "where the output metrics CSV is saved."
        ),
    )
    parser.add_argument(
        "--joined_file", type=str, default=None,
        help=(
            "Path to the all-models joined predictions CSV. Defaults to "
            "{save_dir}/EMPRES_all_models_pred_new_test_species_with_PhytoExpr.csv."
        ),
    )
    parser.add_argument(
        "--out_file", type=str, default=None,
        help=(
            "Path for the output metrics CSV. Defaults to "
            "{save_dir}/validation_test_species_all_models.csv."
        ),
    )
    parser.add_argument(
        "--obs_table", type=str, default=None,
        help="Optional per-gene table (species, gene, <obs_col>; linear TPM) that replaces median_TPM.",
    )
    parser.add_argument(
        "--obs_col", type=str, default="median_TPM",
        help="Column of --obs_table to use as the observed value (default: median_TPM).",
    )
    args = parser.parse_args()

    save_dir = args.save_dir
    joined_file = (
        args.joined_file if args.joined_file is not None
        else os.path.join(
            save_dir,
            "EMPRES_all_models_pred_new_test_species_with_PhytoExpr.csv",
        )
    )
    out_file = (
        args.out_file if args.out_file is not None
        else os.path.join(
            save_dir, "validation_test_species_all_models.csv"
        )
    )

    print("Configuration:")
    print(f"  SAVE_DIR    = {save_dir}")
    print(f"  JOINED_FILE = {joined_file}")
    print(f"  OUT_FILE    = {out_file}")

    # ------------------------------------------------------------------
    # 2) Load the joined predictions CSV
    # ------------------------------------------------------------------
    if not os.path.exists(joined_file):
        raise FileNotFoundError(f"Joined predictions file not found: {joined_file}")

    df = pd.read_csv(joined_file)
    print(f"\nLoaded joined predictions: shape {df.shape}")

    # ------------------------------------------------------------------
    # 3) Log-transform the observed median_TPM (linear -> log10(1+x))
    # ------------------------------------------------------------------
    if "median_TPM" not in df.columns:
        raise ValueError("Input file is missing 'median_TPM' column.")
    if args.obs_table is not None:
        ot = pd.read_csv(args.obs_table, usecols=["species", "gene", args.obs_col])
        if ot.duplicated(["species", "gene"]).any():
            raise ValueError(f"Duplicated (species, gene) in {args.obs_table}")
        n0 = len(df)
        df = df.merge(ot.rename(columns={args.obs_col: "_obs"}), on=["species", "gene"],
                      how="left", validate="many_to_one")
        n_miss = int(df["_obs"].isna().sum())
        if n_miss or len(df) != n0:
            raise ValueError(f"{n_miss:,} records have no '{args.obs_col}' in {args.obs_table}")
        print(f"Observed values: '{args.obs_col}' from {args.obs_table} "
              f"(all {n0:,} records matched; replaces the joined file's median_TPM)")
        df["median_TPM"] = df.pop("_obs")
    df["log_median_TPM"] = np.log10(1.0 + df["median_TPM"].astype(np.float64))

    # ------------------------------------------------------------------
    # 4) Define the seven model families and their per-fold column prefixes
    # ------------------------------------------------------------------
    model_families = [
        ("PhytoExpr_ModelB", "ModelB_pred_median_TPM"),
        ("PhytoExpr_ModelC", "ModelC_pred_median_TPM"),
        ("EMPRES_0",         "EMPRES_0_pred_median_TPM"),
        ("EMPRES_1",         "EMPRES_1_pred_median_TPM"),
        ("EMPRES_2",         "EMPRES_2_pred_median_TPM"),
        ("EMPRES_3",         "EMPRES_3_pred_median_TPM"),
        ("EMPRES_4",         "EMPRES_4_pred_median_TPM"),
    ]
    fold_labels = ["1", "2", "3", "4", "5"]

    # Sanity check that all expected per-fold columns are present.
    for family_name, col_prefix in model_families:
        for f in fold_labels:
            col = f"{col_prefix}{f}"
            if col not in df.columns:
                raise ValueError(f"Expected column '{col}' not found in joined file.")

    # ------------------------------------------------------------------
    # 5) Compute the across-fold ensemble column per family
    #    (mean of the 5 per-fold predictions per gene, NaN if any fold NaN)
    # ------------------------------------------------------------------
    ensemble_col_of = {}
    for family_name, col_prefix in model_families:
        cols = [f"{col_prefix}{f}" for f in fold_labels]
        ens_col = f"{col_prefix}_ensemble"
        df[ens_col] = df[cols].mean(axis=1, skipna=False)
        ensemble_col_of[family_name] = ens_col

    # ------------------------------------------------------------------
    # 6) Iterate over (scope, model family, fold-or-across-folds) and score
    # ------------------------------------------------------------------
    # Gene level: one row per gene, predictions averaged over its transcripts.
    pred_cols = [f"{p}{f}" for _, p in model_families for f in fold_labels] + list(ensemble_col_of.values())
    n_obs = df.groupby(["species", "gene"])["log_median_TPM"].nunique()
    if (n_obs > 1).any():
        raise ValueError(f"{int((n_obs > 1).sum()):,} genes have different observed values across transcripts")
    n_records = len(df)
    df = df.groupby(["species", "gene"])[["log_median_TPM"] + pred_cols].mean().reset_index()
    print(f"\nGene level: {n_records:,} gene-transcript records -> {len(df):,} genes")

    species_list = sorted(df["species"].unique())
    print(f"\nFound {len(species_list)} test species: {species_list}")

    records = []
    scopes = [(sp, df[df["species"] == sp]) for sp in species_list]

    for scope_name, scope_df in scopes:
        scope_obs = scope_df["log_median_TPM"].values
        scope_kind = "overall" if scope_name == "ALL" else "species"

        for family_name, col_prefix in model_families:
            for f in fold_labels:
                col = f"{col_prefix}{f}"
                n, mse, r = score(scope_df[col].values, scope_obs)
                records.append({
                    "scope":     scope_kind,
                    "species":   scope_name,
                    "model":     family_name,
                    "fold":      f,
                    "n_samples": n,
                    "MSE":       mse,
                    "Pearson_r": r,
                })
            ens_col = ensemble_col_of[family_name]
            n, mse, r = score(scope_df[ens_col].values, scope_obs)
            records.append({
                "scope":     scope_kind,
                "species":   scope_name,
                "model":     family_name,
                "fold":      ACROSS_FOLDS_LABEL,
                "n_samples": n,
                "MSE":       mse,
                "Pearson_r": r,
            })

    results = pd.DataFrame(records)

    # Overall = unweighted mean of the per-species values (not pooled across species).
    overall_rows = (results.groupby(["model", "fold"], sort=False)
                    .agg(n_samples=("n_samples", "sum"), MSE=("MSE", "mean"), Pearson_r=("Pearson_r", "mean"))
                    .reset_index())
    overall_rows.insert(0, "species", "Mean of species")
    overall_rows.insert(0, "scope", "overall")
    results = pd.concat([overall_rows, results], ignore_index=True)

    # ------------------------------------------------------------------
    # 7) Print overall summary (mean of species) - full 5 folds + across-fold
    # ------------------------------------------------------------------
    print()
    print("=" * 79)
    print(f"OVERALL (gene level, mean of the {len(species_list)} per-species values; n = total genes)")
    print("=" * 79)
    overall = results[results["scope"] == "overall"]
    for family_name, _ in model_families:
        sub = overall[overall["model"] == family_name]
        print(f"\n{family_name}:")
        print(f"  {'fold':<22} {'n':>10} {'MSE':>12} {'Pearson_r':>12}")
        for _, row in sub.iterrows():
            print(
                f"  {str(row['fold']):<22} "
                f"{row['n_samples']:>10,} "
                f"{row['MSE']:>12.6f} "
                f"{row['Pearson_r']:>12.6f}"
            )

    # ------------------------------------------------------------------
    # 8) Print per-species summary (across-fold only, per model)
    #    (Full per-fold per-species metrics are still in the saved CSV.)
    # ------------------------------------------------------------------
    print()
    print("=" * 79)
    print(f"PER-SPECIES ({ACROSS_FOLDS_LABEL} = mean of the 5 per-fold predictions)")
    print("=" * 79)
    per_species_ens = results[
        (results["scope"] == "species") & (results["fold"] == ACROSS_FOLDS_LABEL)
    ]
    print(f"\n{'species':<28} {'model':<22} {'n':>10} {'MSE':>12} {'Pearson_r':>12}")
    print("-" * 88)
    for sp in species_list:
        for family_name, _ in model_families:
            row = per_species_ens[
                (per_species_ens["species"] == sp)
                & (per_species_ens["model"] == family_name)
            ].iloc[0]
            print(
                f"{sp:<28} "
                f"{family_name:<22} "
                f"{row['n_samples']:>10,} "
                f"{row['MSE']:>12.6f} "
                f"{row['Pearson_r']:>12.6f}"
            )
        print("-" * 88)

    # ------------------------------------------------------------------
    # 9) Save the full long-format metrics table
    # ------------------------------------------------------------------
    os.makedirs(save_dir, exist_ok=True)
    results.to_csv(out_file, index=False)
    print(f"\nSaved validation metrics to: {out_file}")
    print(f"  Shape: {results.shape}")
    print("\nDone.")


if __name__ == "__main__":
    main()
