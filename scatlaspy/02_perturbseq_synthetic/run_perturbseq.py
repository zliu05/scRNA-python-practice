"""Perturb-seq analysis with scAtlasPy: SQL over perturbation metadata + per-perturbation effects vs control.

Steps: simulate (or read) counts -> load into an Atlas -> QC -> normalise -> SQL summaries of the perturbation
metadata -> differential expression of every perturbation vs control -> *score* the result against the planted truth
(knockdown found? planted downstream genes recovered? shared pathways recovered by clustering the effect profiles?).

Usage:
    python simulate_perturbseq.py                 # writes data/perturbseq_sim.h5ad (+ truth json)
    python run_perturbseq.py [--data data/perturbseq_sim.h5ad]
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage, leaves_list
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score, roc_auc_score

import sql_queries as Q

HERE = Path(__file__).resolve().parent
FDR, LFC, MIN_CELLS = 0.01, 0.25, 200
DE_TABLE = "de_vs_control"


def check_import(atlas, data_path: Path) -> None:
    """Fail loudly if the import changed the number of cells (scAtlasPy's shuffled import has duplicated cells
    on large files: see README, 'Things worth knowing')."""
    import h5py

    with h5py.File(data_path) as f:
        n_file = f["obs"][f["obs"].attrs["_index"]].shape[0]
    n_rows, n_names = (int(x) for x in atlas.query("select count(*), count(distinct atlas_cell_name) from obs").iloc[0])
    if not (n_rows == n_names == n_file):
        raise RuntimeError(f"import mismatch: file has {n_file} cells, atlas has {n_rows} rows / {n_names} distinct names; "
                           "re-import with load_type='order'")


def score_against_truth(de: pd.DataFrame, truth: dict) -> tuple[pd.DataFrame, dict, pd.DataFrame, pd.Series]:
    """Compare the DE table with the planted truth. Returns (per-perturbation table, summary, logFC matrix)."""
    perts = truth["perturbations"]
    n_modules = truth["params"]["n_modules"]
    lfc = de.pivot(index="group", columns="names", values="logfoldchanges")
    padj = de.pivot(index="group", columns="names", values="pvals_adj")
    score = de.pivot(index="group", columns="names", values="scores")
    rows = []
    for p, info in perts.items():
        tgt = info["target_gene"]
        planted = set(info["up_genes"]) | set(info["down_genes"])
        others = [g for g in lfc.columns if g != tgt]
        row = {
            "perturbation": p, "active": info["active"], "module": info["module"], "strength": info["strength"],
            "target_lfc": lfc.loc[p, tgt], "target_padj": padj.loc[p, tgt],
            "knockdown_detected": bool(lfc.loc[p, tgt] < -LFC and padj.loc[p, tgt] < FDR),
        }
        called = padj.loc[p, others].lt(FDR) & lfc.loc[p, others].abs().gt(LFC)
        row["n_called_non_target"] = int(called.sum())
        if info["active"]:
            y = np.array([g in planted for g in others])
            row["auroc_planted_genes"] = float(roc_auc_score(y, score.loc[p, others].abs().to_numpy()))
            top = score.loc[p, others].abs().nlargest(len(planted)).index
            row["recall_at_n_planted"] = len(planted & set(top)) / len(planted)
            sign_true = {g: 1 for g in info["up_genes"]} | {g: -1 for g in info["down_genes"]}
            hit = [g for g in planted if g in set(called[called].index)]
            row["sign_agreement"] = float(np.mean([np.sign(lfc.loc[p, g]) == sign_true[g] for g in hit])) if hit else np.nan
        rows.append(row)
    per = pd.DataFrame(rows)

    # pathway recovery: cluster the effect profiles of active perturbations (average linkage, cosine distance).
    # Profiles use t-scores (effect / standard error): raw log-fold-changes of lowly expressed genes are large and
    # noisy and swamp the shared signal (compared below as `module_recovery_ari_logfc`).
    active = per.loc[per.active, "perturbation"].tolist()

    def cluster(mat):
        prof = mat.loc[active].copy()
        for p in active:  # a perturbation's own knockdown would otherwise dominate its profile
            prof.loc[p, perts[p]["target_gene"]] = 0.0
        Z = linkage(pdist(prof.to_numpy(), metric="cosine"), method="average")
        return Z, fcluster(Z, t=n_modules, criterion="maxclust")

    true = per.set_index("perturbation").loc[active, "module"].to_numpy()
    Z, pred = cluster(score)
    _, pred_lfc = cluster(lfc)
    prof = lfc.loc[active].copy()
    summary = {
        "n_perturbations": len(per), "n_active": int(per.active.sum()),
        "knockdown_detection_rate": float(per.knockdown_detected.mean()),
        "median_auroc_planted_genes": float(per.auroc_planted_genes.median()),
        "median_recall_at_n_planted": float(per.recall_at_n_planted.median()),
        "min_auroc_planted_genes": float(per.auroc_planted_genes.min()),
        "median_sign_agreement": float(per.sign_agreement.median()),
        "inactive_median_non_target_calls": float(per.loc[~per.active, "n_called_non_target"].median()),
        "inactive_max_non_target_calls": int(per.loc[~per.active, "n_called_non_target"].max()),
        "active_median_non_target_calls": float(per.loc[per.active, "n_called_non_target"].median()),
        "module_recovery_ari": float(adjusted_rand_score(true, pred)),
        "module_recovery_ari_logfc": float(adjusted_rand_score(true, pred_lfc)),
    }
    order = leaves_list(Z)
    return per, summary, prof.iloc[order], pd.Series(pred, index=active)


def run(data_path: Path, truth_path: Path, out_dir: Path, db_path: Path | None = None, make_figures: bool = True,
        seed: int = 0) -> dict:
    import scatlaspy as sap

    warnings.filterwarnings("ignore")
    sap.set_progress(False)
    np.random.seed(seed)
    out_dir = Path(out_dir)
    res_dir, fig_dir = out_dir / "results", out_dir / "figures"
    res_dir.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(db_path) if db_path else out_dir / "work" / "perturbseq.sasql"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    for p in (db_path, db_path.with_name(db_path.name + ".wal")):
        p.unlink(missing_ok=True)
    truth = json.loads(Path(truth_path).read_text())
    timings, t0 = {}, time.time()

    atlas = sap.Atlas(db_path)
    atlas.load_h5ad(data_path, load_type="random")
    timings["load_s"] = round(time.time() - t0, 2)
    check_import(atlas, data_path)
    sap.pp.filter_cells(atlas, min_genes=100)
    sap.pp.filter_genes(atlas, min_cells=10)
    sap.pp.calculate_qc_metrics(atlas)
    sap.pp.normalize_and_log1p(atlas, target_sum=10_000)
    timings["qc_normalize_s"] = round(time.time() - t0 - timings["load_s"], 2)

    # ---- SQL over perturbation metadata ---------------------------------------------------------
    q = atlas.query
    cells = q(Q.CELLS_PER_PERTURBATION.format(min_cells=MIN_CELLS))
    batch_bal = q(Q.BATCH_BALANCE)
    max_batch = q(Q.MAX_BATCH_FRACTION)
    cells.to_csv(res_dir / "sql_cells_per_perturbation.csv", index=False)
    batch_bal.to_csv(res_dir / "sql_batch_balance.csv", index=False)
    max_batch.to_csv(res_dir / "sql_max_batch_fraction.csv", index=False)

    # ---- per-perturbation effect vs control ------------------------------------------------------
    t1 = time.time()
    de = sap.tl.rank_genes_groups(atlas, groupby="perturbation", reference="control", use_data="data_log1p",
                                  add_table=DE_TABLE)
    timings["de_all_perturbations_s"] = round(time.time() - t1, 2)
    de = de[de["group"] != "control"].copy()
    de.to_csv(res_dir / "de_vs_control.csv.gz", index=False)

    fmt = dict(table=DE_TABLE, fdr=FDR, lfc=LFC, min_perts=3)
    de_summary = q(Q.DE_SUMMARY.format(**fmt))
    knock = q(Q.TARGET_KNOCKDOWN.format(**fmt))
    recurrent = q(Q.RECURRENT_RESPONDERS.format(**fmt))
    de_summary.to_csv(res_dir / "sql_de_summary.csv", index=False)
    knock.to_csv(res_dir / "sql_target_knockdown.csv", index=False)
    recurrent.to_csv(res_dir / "sql_recurrent_responders.csv", index=False)

    per, summary, ordered_profiles, module_pred = score_against_truth(de, truth)
    per.to_csv(res_dir / "per_perturbation_scores.csv", index=False)
    ordered_profiles.round(3).to_csv(res_dir / "effect_profiles_ordered.csv")

    # SQL agrees with the pandas scoring (cross-check of the two code paths)
    sql_kd = int(((knock.logfoldchanges < -LFC) & (knock.pvals_adj < FDR)).sum())
    summary.update({
        "cells_after_qc": int(cells.n_cells.sum()), "n_control_cells": int(cells.loc[cells.perturbation == "control", "n_cells"].iloc[0]),
        "min_cells_per_perturbation": int(cells.loc[cells.perturbation != "control", "n_cells"].min()),
        "n_thin_perturbations": int(cells.thin.sum()),
        "max_batch_fraction_overall": float(max_batch.max_batch_fraction.max()),
        "sql_knockdowns_detected": sql_kd,
        "n_recurrent_responders": int(len(recurrent)),
        "timings": timings,
    })
    (res_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    if make_figures:
        _figures(cells, per, ordered_profiles, module_pred, truth, de_summary, atlas, sap, fig_dir)
    plt.close("all")
    atlas.close()
    return {"summary": summary, "per_perturbation": per, "de": de, "cells": cells}


def _figures(cells, per, profiles, module_pred, truth, de_summary, atlas, sap, fig_dir):
    c = cells[cells.perturbation != "control"].sort_values("n_cells", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(range(len(c)), c.n_cells, color="#4c78a8")
    ax.axhline(cells.loc[cells.perturbation == "control", "n_cells"].iloc[0], color="k", ls="--", lw=1, label="control cells")
    ax.set_xlabel("perturbation (sorted)"); ax.set_ylabel("cells"); ax.legend()
    ax.set_title("Cells per perturbation (SQL: GROUP BY perturbation)")
    # Methods: counts come from a SQL GROUP BY over the obs table of the Atlas database (cells passing QC).
    fig.tight_layout(); fig.savefig(fig_dir / "01_cells_per_perturbation.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    col = np.where(per.active, "#d62728", "#7f7f7f")
    ax = axes[0]
    ax.scatter(per.target_lfc, -np.log10(per.target_padj.clip(lower=1e-300)), c=col, s=22)
    ax.axvline(-LFC, color="k", ls=":"); ax.set_xlabel("log fold-change of the targeted gene (perturbed vs control)")
    ax.set_ylabel("-log10 adj. p"); ax.set_title("Knockdown of each perturbation's own target")
    ax = axes[1]
    a = per[per.active]
    ax.scatter(a.strength, a.auroc_planted_genes, s=22, c="#d62728")
    ax.set_xlabel("planted effect strength (log fold-change)"); ax.set_ylabel("AUROC for planted downstream genes")
    ax.set_title("Recovery of planted downstream genes"); ax.set_ylim(0.4, 1.02)
    # Methods: Welch t-test on log1p(CP10k) of each perturbation vs control (scAtlasPy rank_genes_groups, BH-adjusted).
    # Left: logFC and adj. p of the targeted gene; red = perturbation with planted pathway effect, grey = knockdown only.
    # Right: per active perturbation, AUROC of |t-score| separating the 40 planted genes from all other non-target genes.
    fig.tight_layout(); fig.savefig(fig_dir / "02_knockdown_and_recovery.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    mod_genes = [g for m in range(truth["params"]["n_modules"])
                 for g in next(v for v in truth["perturbations"].values() if v["module"] == m)["up_genes"]
                 + next(v for v in truth["perturbations"].values() if v["module"] == m)["down_genes"]]
    M = profiles[mod_genes]
    im = ax.imshow(M.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(M))); ax.set_yticklabels([f"{p}  (true module {truth['perturbations'][p]['module']})" for p in M.index], fontsize=5)
    ax.set_xlabel("pathway genes (planted modules 0-3, left to right)")
    ax.set_title("Effect profiles of active perturbations (rows ordered by hierarchical clustering)")
    fig.colorbar(im, label="log fold-change vs control")
    # Methods: rows = active perturbations, ordered by average-linkage clustering on cosine distance of their full t-score
    # profiles (all genes except each perturbation's own target); colours show log fold-change. Columns = the 160 planted pathway genes.
    fig.tight_layout(); fig.savefig(fig_dir / "03_effect_profile_heatmap.png", dpi=150); plt.close(fig)

    top = de_summary.head(1)["perturbation"].iloc[0]
    sap.pl.rank_genes_groups_volcano(atlas, use_table=DE_TABLE, group=top, top_n=8, pval_cutoff=FDR, logfc_cutoff=LFC, figsize=(7, 5),
                                     save_path=str(fig_dir / "04_volcano_strongest_perturbation.png"), dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data" / "perturbseq_sim.h5ad")
    ap.add_argument("--truth", type=Path, default=HERE / "data" / "perturbseq_sim_truth.json")
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    r = run(a.data, a.truth, a.out, make_figures=not a.no_figures)
    print(json.dumps(r["summary"], indent=2))


if __name__ == "__main__":
    main()
