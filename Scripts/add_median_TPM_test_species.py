#!/usr/bin/env python
"""
Add the median TPM across RNA-seq runs to a copy of the test-species table.

Camous's data.review.csv has a column 'median_TPM' that holds the MEAN TPM
across runs. This script:
  1. reads the per-run TPM tables from "10 species.zip" (one CSV per species,
     first column 'Geneid', one column per run);
  2. computes, per gene, the number of runs, the mean and the median TPM;
  3. checks the per-run tables (unique gene IDs, numeric, no missing or
     negative values);
  4. streams data.review.csv row by row and writes a copy with one new column
     (default name 'median_TPM_runs'). All other fields are copied unchanged.
     Each row is matched on (species, gene ID); the gene ID must match a
     'Geneid' exactly. If any row cannot be matched the copy is not written;
  5. checks that the stored 'median_TPM' equals the recomputed mean;
  6. re-reads the written copy and checks every new value against the lookup;
  7. writes per-gene and per-species tables, a log, and one figure with the
     distributions of the mean and the median TPM of all genes in the table.

Species in data.review.csv are matched to the zip file names after
normalising both ('Actinidia_chinensis_TPM.csv' -> 'actinidia chinensis').
"""
import argparse
import csv
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

MEAN_COLOUR = "#999999"
MEDIAN_COLOUR = "#000000"


def log(msg, fh=None):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


def norm_species(s):
    s = os.path.basename(str(s))
    for suffix in ("_TPM.csv", ".csv"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return " ".join(s.replace("_", " ").split()).lower()


def read_tpm_zip(zip_path, fh):
    """Return a per-gene table: species_key, species_file, gene, n_runs, mean_TPM, median_TPM."""
    out = []
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.infolist() if m.filename.lower().endswith(".csv") and not m.is_dir()
                   and not os.path.basename(m.filename).startswith(("._", "."))]
        if not members:
            sys.exit(f"ERROR: no CSV files in {zip_path}")
        for m in sorted(members, key=lambda x: x.filename):
            with z.open(m) as f:
                d = pd.read_csv(f, dtype={0: str})
            id_col = d.columns[0]
            if id_col != "Geneid":
                log(f"WARNING: first column of {m.filename} is '{id_col}', not 'Geneid'", fh)
            genes = d[id_col].astype(str).str.strip()
            runs = d.drop(columns=[id_col])
            bad_cols = [c for c in runs.columns if not pd.api.types.is_numeric_dtype(runs[c])]
            if bad_cols:
                sys.exit(f"ERROR: non-numeric run columns in {m.filename}: {bad_cols[:5]}")
            if genes.duplicated().any():
                sys.exit(f"ERROR: duplicated gene IDs in {m.filename}: {genes[genes.duplicated()].head().tolist()}")
            n_na = int(runs.isna().sum().sum())
            n_neg = int((runs < 0).sum().sum())
            if n_na or n_neg:
                sys.exit(f"ERROR: {m.filename} has {n_na} missing and {n_neg} negative TPM values")
            if runs.columns.duplicated().any():
                log(f"WARNING: duplicated run IDs in {m.filename}", fh)
            x = runs.to_numpy(dtype=float)
            sp = norm_species(m.filename)
            out.append(pd.DataFrame({
                "species_key": sp,
                "species_file": os.path.basename(m.filename),
                "gene": genes.values,
                "n_runs": x.shape[1],
                "mean_TPM": x.mean(axis=1),
                "median_TPM": np.median(x, axis=1),
            }))
            log(f"{os.path.basename(m.filename)}: {len(d):,} genes x {x.shape[1]} runs", fh)
    tpm = pd.concat(out, ignore_index=True)
    if tpm["species_key"].duplicated().any() and tpm.duplicated(["species_key", "gene"]).any():
        sys.exit("ERROR: the same species appears in more than one zip member with shared gene IDs")
    return tpm


def fmt(v):
    return format(float(v), ".10g")


def stream_copy(review, out_csv, lookup, mean_lookup, new_col, tol, fh, progress_every=100000):
    """Write the copy with the new column. Returns per-row statistics."""
    tmp = out_csv + ".tmp"
    n_rows = 0
    missing = {}
    species_unknown = {}
    n_mean_ok = n_mean_bad = n_mean_na = 0
    bad_examples = []
    with open(review, "r", newline="", encoding="utf-8") as fin, \
         open(tmp, "w", newline="", encoding="utf-8") as fout:
        r = csv.reader(fin)
        w = csv.writer(fout, lineterminator="\n")
        header = next(r)
        problem = (f"column '{new_col}' already exists" if new_col in header else
                   next((f"column '{c}' missing" for c in ("gene", "species", "median_TPM") if c not in header), None))
        if problem:
            fout.close(); os.remove(tmp)
            sys.exit(f"ERROR: {problem} in {review} header {header}")
        ig, isp, itpm = header.index("gene"), header.index("species"), header.index("median_TPM")
        known_species = {k for k, _ in lookup}
        w.writerow(header + [new_col])
        for row in r:
            n_rows += 1
            sp = norm_species(row[isp])
            g = row[ig].strip()
            key = (sp, g)
            val = lookup.get(key)
            if val is None:
                if sp not in known_species:
                    species_unknown[row[isp]] = species_unknown.get(row[isp], 0) + 1
                else:
                    missing[key] = missing.get(key, 0) + 1
                w.writerow(row + [""])
            else:
                w.writerow(row + [fmt(val)])
                try:
                    stored = float(row[itpm])
                    mu = mean_lookup[key]
                    if abs(stored - mu) <= tol * max(1.0, abs(mu)):
                        n_mean_ok += 1
                    else:
                        n_mean_bad += 1
                        if len(bad_examples) < 10:
                            bad_examples.append((row[isp], g, stored, mu))
                except ValueError:
                    n_mean_na += 1
            if n_rows % progress_every == 0:
                log(f"  {n_rows:,} rows written", fh)
    return dict(tmp=tmp, header=header, n_rows=n_rows, missing=missing, species_unknown=species_unknown,
                n_mean_ok=n_mean_ok, n_mean_bad=n_mean_bad, n_mean_na=n_mean_na, bad_examples=bad_examples)


def verify_copy(out_csv, lookup, new_col, fh, chunk=50000):
    """Re-read the written copy and check every new value against the lookup."""
    n = n_bad = 0
    for ch in pd.read_csv(out_csv, usecols=["gene", "species", new_col], dtype={"gene": str, "species": str},
                          chunksize=chunk):
        exp = np.array([lookup[(norm_species(s), g.strip())] for s, g in zip(ch["species"], ch["gene"])])
        got = ch[new_col].to_numpy(dtype=float)
        n_bad += int((~np.isclose(got, exp, rtol=1e-9, atol=1e-9)).sum())
        n += len(ch)
    log(f"Verification of written copy: {n:,} rows read, {n_bad:,} values differ from the lookup", fh)
    return n, n_bad


def plot_distributions(genes, out_base, fh):
    """genes: one row per (species, gene) in data.review.csv, with mean_TPM and median_TPM."""
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6,
                         "ytick.labelsize": 6, "legend.fontsize": 7, "axes.linewidth": 0.6,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    lm = np.log10(1 + genes["mean_TPM"].to_numpy())
    ld = np.log10(1 + genes["median_TPM"].to_numpy())
    xmax = np.ceil(max(lm.max(), ld.max()) * 2) / 2
    bins = np.arange(0, xmax + 0.1, 0.1)
    species = sorted(genes["species"].unique())
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 6.0))
    axes = axes.ravel()
    panels = [(s, genes["species"].to_numpy() == s) for s in species] + [("All species", np.ones(len(genes), bool))]
    for ax, (name, m) in zip(axes, panels):
        w = np.full(m.sum(), 100.0 / m.sum())
        ax.hist(lm[m], bins=bins, weights=w, color=MEAN_COLOUR, alpha=0.8, linewidth=0, label="Mean across runs")
        ax.hist(ld[m], bins=bins, weights=w, histtype="step", color=MEDIAN_COLOUR, linewidth=0.8,
                label="Median across runs")
        ax.set_title(f"{name} (n = {m.sum():,})", style="normal" if name == "All species" else "italic")
        ax.set_xlim(0, xmax)
        ax.spines[["top", "right"]].set_visible(False)
    for i, ax in enumerate(axes[: len(panels)]):
        if i % 4 == 0:
            ax.set_ylabel("Genes (%)")
        if i // 4 == 2:
            ax.set_xlabel("log10(TPM + 1)")
    # last panel: median vs mean per gene
    ax = axes[len(panels)]
    hb = ax.hexbin(lm, ld, gridsize=60, bins="log", cmap="Greys", mincnt=1, linewidths=0)
    ax.plot([0, xmax], [0, xmax], color="#D55E00", linewidth=0.7, linestyle="--")
    ax.set_xlim(0, xmax); ax.set_ylim(0, xmax)
    ax.set_xlabel("Mean, log10(TPM + 1)"); ax.set_ylabel("Median, log10(TPM + 1)")
    r = np.corrcoef(lm, ld)[0, 1]
    ax.set_title(f"Median vs mean, all genes (r = {r:.3f})")
    ax.spines[["top", "right"]].set_visible(False)
    cb = fig.colorbar(hb, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("Genes", fontsize=6); cb.ax.tick_params(labelsize=5.5)
    for ax in axes[len(panels) + 1:]:
        ax.set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Mean and Median Gene Expression Across RNA-seq Runs in the Test Species", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 0.97), h_pad=1.2, w_pad=0.8)
    for ext in ("png", "pdf", "svg", "tiff"):
        fig.savefig(f"{out_base}.{ext}", dpi=300)
    plt.close(fig)
    log(f"Figure written: {out_base}.{{png,pdf,svg,tiff}}", fh)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", required=True, help="data.review.csv (uncompressed)")
    ap.add_argument("--zip", required=True, help='"10 species.zip" with one <Species>_TPM.csv per species')
    ap.add_argument("--out_csv", default=None, help="copy to write (default: <review dir>/data.review.median_TPM.csv)")
    ap.add_argument("--out_dir", default=None, help="tables, log, figure (default: <review dir>/median_TPM_check)")
    ap.add_argument("--new_col", default="median_TPM_runs", help="name of the new column")
    ap.add_argument("--mean_tol", type=float, default=1e-4, help="tolerance for stored median_TPM == recomputed mean")
    ap.add_argument("--allow_missing", action="store_true",
                    help="write the copy even if some rows cannot be matched (new value left empty)")
    ap.add_argument("--skip_verify", action="store_true", help="skip re-reading the written copy")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    review = os.path.abspath(a.review)
    rdir = os.path.dirname(review)
    out_csv = os.path.abspath(a.out_csv or os.path.join(rdir, "data.review.median_TPM.csv"))
    out_dir = os.path.abspath(a.out_dir or os.path.join(rdir, "median_TPM_check"))
    if out_csv == review:
        sys.exit("ERROR: --out_csv must differ from --review")
    if os.path.exists(out_csv) and not a.overwrite:
        sys.exit(f"ERROR: {out_csv} exists (use --overwrite)")
    os.makedirs(out_dir, exist_ok=True)
    fh = open(os.path.join(out_dir, "add_median_TPM_log.txt"), "w")
    log(f"review : {review}", fh)
    log(f"zip    : {os.path.abspath(a.zip)}", fh)
    log(f"out_csv: {out_csv}", fh)
    log(f"out_dir: {out_dir}", fh)

    # 1-3. per-run tables
    tpm = read_tpm_zip(a.zip, fh)
    lookup = dict(zip(zip(tpm["species_key"], tpm["gene"]), tpm["median_TPM"]))
    mean_lookup = dict(zip(zip(tpm["species_key"], tpm["gene"]), tpm["mean_TPM"]))

    # 4-5. stream the copy
    log("Streaming data.review.csv ...", fh)
    s = stream_copy(review, out_csv, lookup, mean_lookup, a.new_col, a.mean_tol, fh)
    log(f"Rows in data.review.csv: {s['n_rows']:,}", fh)
    n_missing_rows = sum(s["missing"].values()) + sum(s["species_unknown"].values())
    if s["species_unknown"]:
        log(f"Species in data.review.csv with no zip file: {s['species_unknown']}", fh)
    log(f"Rows whose (species, gene) is not in the zip: {sum(s['missing'].values()):,} "
        f"({len(s['missing']):,} genes)", fh)
    if s["missing"]:
        pd.DataFrame([(k[0], k[1], v) for k, v in s["missing"].items()],
                     columns=["species", "gene", "n_rows"]).to_csv(os.path.join(out_dir, "unmatched_genes.csv"), index=False)
        log("  examples: " + ", ".join(f"{k[0]}|{k[1]}" for k in list(s["missing"])[:10]), fh)
    if n_missing_rows and not a.allow_missing:
        os.remove(s["tmp"])
        log("ERROR: unmatched rows; copy NOT written (see unmatched_genes.csv, or use --allow_missing)", fh)
        sys.exit(1)
    os.replace(s["tmp"], out_csv)
    log(f"Copy written with new column '{a.new_col}'", fh)
    log(f"Stored median_TPM vs recomputed mean across runs (tol {a.mean_tol}): {s['n_mean_ok']:,} equal, "
        f"{s['n_mean_bad']:,} differ, {s['n_mean_na']:,} not numeric", fh)
    for ex in s["bad_examples"]:
        log(f"  differs: {ex[0]} {ex[1]} stored={ex[2]} mean={ex[3]}", fh)

    # 6. verify
    if not a.skip_verify:
        n, n_bad = verify_copy(out_csv, lookup, a.new_col, fh)
        if n != s["n_rows"] - (n_missing_rows if a.allow_missing else 0) and not a.allow_missing:
            log(f"ERROR: row count of written copy ({n:,}) differs from input ({s['n_rows']:,})", fh)
        if n_bad:
            log("ERROR: written values differ from the lookup", fh)

    # 7. tables and figure (genes present in data.review.csv)
    rv = pd.read_csv(out_csv, usecols=["gene", "species", "median_TPM"], dtype={"gene": str, "species": str})
    rv["n_records"] = 1
    gg = rv.groupby(["species", "gene"], as_index=False).agg(n_records=("n_records", "sum"),
                                                             stored_median_TPM=("median_TPM", "first"),
                                                             stored_values=("median_TPM", "nunique"))
    if (gg["stored_values"] > 1).any():
        log(f"WARNING: {(gg['stored_values'] > 1).sum():,} genes have more than one stored median_TPM", fh)
    gg["species_key"] = gg["species"].map(norm_species)
    gg["gene"] = gg["gene"].str.strip()
    gg = gg.merge(tpm, on=["species_key", "gene"], how="inner", validate="one_to_one")
    gg = gg[["species", "gene", "n_records", "n_runs", "stored_median_TPM", "mean_TPM", "median_TPM"]]
    gg.to_csv(os.path.join(out_dir, "gene_mean_median_TPM.csv"), index=False)

    in_review = set(zip(gg["species"].map(norm_species), gg["gene"]))
    tpm["in_review"] = [k in in_review for k in zip(tpm["species_key"], tpm["gene"])]
    rows = []
    for sp, d in gg.groupby("species"):
        lm, ld = np.log10(1 + d["mean_TPM"]), np.log10(1 + d["median_TPM"])
        z = tpm[tpm["species_key"] == norm_species(sp)]
        rows.append(dict(species=sp, zip_file=z["species_file"].iloc[0], n_runs=int(d["n_runs"].iloc[0]),
                         genes_in_zip=len(z), genes_in_review=len(d), zip_genes_not_in_review=int((~z["in_review"]).sum()),
                         records_in_review=int(d["n_records"].sum()),
                         median_of_mean_TPM=d["mean_TPM"].median(), median_of_median_TPM=d["median_TPM"].median(),
                         frac_median_below_mean=float((d["median_TPM"] < d["mean_TPM"]).mean()),
                         frac_median_zero=float((d["median_TPM"] == 0).mean()),
                         pearson_r_log_mean_vs_log_median=float(np.corrcoef(lm, ld)[0, 1]),
                         max_abs_stored_minus_mean=float((d["stored_median_TPM"] - d["mean_TPM"]).abs().max())))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out_dir, "summary_per_species.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        log("Per-species summary:\n" + summ.to_string(index=False), fh)

    plot_distributions(gg, os.path.join(out_dir, "mean_vs_median_TPM_distribution"), fh)
    log("Done.", fh)
    fh.close()


if __name__ == "__main__":
    main()
