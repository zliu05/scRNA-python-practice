"""PBMC3k basic exploration with scAtlasPy.

Follows the official tutorial
https://scatlaspy.readthedocs.io/en/latest/tutorials/basic/basic_exploration.html
step by step (load -> QC -> normalise -> HVG -> scale -> PCA -> UMAP ->
distilled Louvain -> markers -> annotation), but

* starts from raw integer counts rebuilt by ``prepare_data.py``,
* writes every figure and table to disk instead of showing them,
* derives the cluster -> cell-type mapping from marker genes
  (``annotation.py``) instead of hard-coding cluster numbers.

Usage:
    python prepare_data.py
    python run_basic_exploration.py [--data data/pbmc3k_counts.h5ad] [--out .]
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures are saved, never shown

import pandas as pd

from annotation import MARKERS, annotate_clusters

HERE = Path(__file__).resolve().parent

DOTPLOT_GENES = [
    "IL7R", "CD3D", "CD79A", "MS4A1", "CD8A", "CD8B", "CD14", "LGALS3", "S100A8",
    "GNLY", "NKG7", "KLRB1", "FCGR3A", "MS4A7", "FCER1A", "CST3", "PPBP",
]
CELL_TYPE_ORDER = [
    "CD4 T", "B", "CD8 T", "CD14+ Monocytes", "NK", "FCGR3A+ Monocytes",
    "Dendritic",
]


def _obs_with_id(atlas) -> pd.DataFrame:
    """``get_obs_df()`` keeps ``atlas_cell_id`` as the index; make it a column."""
    obs = atlas.get_obs_df()
    if "atlas_cell_id" not in obs.columns:
        obs = obs.rename_axis("atlas_cell_id").reset_index()
    return obs


def run_workflow(data_path: Path, out_dir: Path, db_path: Path | None = None, make_figures: bool = True,
                 seed: int = 0) -> dict:
    """Run the full tutorial workflow. Returns a dict of results (also saved to ``out_dir``)."""
    import scatlaspy as sap

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    sap.set_progress(False)

    # The UMAP / Louvain students are trained with PyTorch; fix the global seeds so reruns agree.
    import numpy as np
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir = Path(out_dir)
    fig_dir, res_dir = out_dir / "figures", out_dir / "results"
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(db_path) if db_path else out_dir / "work" / "pbmc3k_basic.sasql"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    for p in (db_path, db_path.with_name(db_path.name + ".wal")):
        p.unlink(missing_ok=True)

    def fig(name: str) -> dict:
        return {"save_path": str(fig_dir / name), "dpi": 150} if make_figures else {"save_path": None}

    timings: dict[str, float] = {}
    t0 = time.time()

    def tick(label: str) -> None:
        timings[label] = round(time.time() - t0, 2)

    # 1-2. Create the Atlas database ------------------------------------------------
    atlas = sap.Atlas(db_path)
    atlas.load_h5ad(data_path, load_type="random")
    n_cells_raw, n_genes_raw = (int(x) for x in atlas.query("select (select count(*) from obs), (select count(*) from var)").iloc[0])
    tick("load")

    # 3. QC -------------------------------------------------------------------------
    if make_figures:
        sap.pl.highest_expr_genes(atlas, n_top=20, **fig("01_highest_expr_genes.png"))
    sap.pp.filter_cells(atlas, min_genes=200)
    sap.pp.filter_genes(atlas, min_cells=3)
    sap.pp.calculate_qc_metrics(atlas)
    if make_figures:
        sap.pl.violin_qc_metrics(atlas, **fig("02_qc_violin.png"))
        sap.pl.scatter_qc_metrics(atlas, **fig("03_qc_scatter.png"))
    tick("qc")

    # 4-6. Normalise, HVG, scale ----------------------------------------------------
    sap.pp.normalize_and_log1p(atlas, target_sum=10_000)
    sap.pp.highly_variable_genes(atlas, flavor="seurat")
    if make_figures:
        sap.pl.highly_variable_genes(atlas, flavor="seurat", **fig("04_hvg.png"))
    sap.pp.scale(atlas)
    tick("normalize_hvg_scale")

    # 7-8. Read index + PCA ---------------------------------------------------------
    atlas.build_read_index(use_hvg=True, use_data="data_scale")
    sap.tl.pca(atlas, n_components=30)
    if make_figures:
        sap.pl.pca_variance_ratio_cumsum(atlas, n_pcs=20, **fig("05_pca_variance_cumsum.png"))
        for gene in ["IL7R", "LYZ", "NKG7", "MS4A1"]:
            sap.pl.pca(atlas, color=gene, x_pc=0, y_pc=1, use_data="data_log1p",
                       point_size=20, figsize=(8, 6), **fig(f"06_pca_{gene}.png"))
    tick("pca")

    # 9. UMAP + distilled Louvain ---------------------------------------------------
    sap.tl.umap(atlas, n_pcs=20, n_neighbors=30, min_dist=0.3, torch_epochs=20, eval_sample_n=1000)
    tick("umap")
    sap.tl.graph_clustering(atlas, mode="distilled_louvain", n_pcs=20, n_neighbors=30,
                            add_obs_col="scatlas_cluster")
    tick("distilled_louvain")
    if make_figures:
        sap.pl.umap(atlas, color="scatlas_cluster", legend_loc="on_data", sample_n=None,
                    point_size=20, figsize=(8, 6), **fig("07_umap_clusters.png"))
        sap.pl.cluster_size(atlas, use_obs_col="scatlas_cluster", **fig("08_cluster_size.png"))
        sap.pl.umap(atlas, color=["CST3", "NKG7", "PPBP"], use_data="data_log1p", sample_n=None,
                    point_size=20, figsize=(12, 4), **fig("09_umap_markers.png"))

    # 12. Marker genes --------------------------------------------------------------
    rank = sap.tl.rank_genes_groups(atlas, groupby="scatlas_cluster", use_data="data_log1p",
                                    add_table="rank_genes_groups")
    if make_figures:
        sap.pl.rank_genes_groups(atlas, n_genes=5, **fig("10_rank_genes_groups.png"))
        sap.pl.rank_genes_groups_volcano(atlas, group="0", top_n=6, figsize=(8, 6),
                                         **fig("11_volcano_cluster0.png"))
    tick("markers")

    # 13. Annotation (data-driven) --------------------------------------------------
    obs = _obs_with_id(atlas)
    obs = obs[obs["filter_cells"].astype(bool)]
    panel = sorted({g for gs in MARKERS.values() for g in gs})
    ad = atlas.get_anndata(obs["atlas_cell_id"].to_numpy(),
                           use_data="data_log1p", include_obsm=False, include_varm=False)
    expr = pd.DataFrame(ad.X.toarray() if hasattr(ad.X, "toarray") else ad.X,
                        index=ad.obs_names, columns=ad.var_names)[[g for g in panel if g in ad.var_names]]
    clusters = pd.Series(ad.obs["scatlas_cluster"].to_numpy(), index=ad.obs_names)
    mapping, scores = annotate_clusters(expr, clusters)
    summary = sap.tl.manual_annotate_clusters(
        atlas, cluster_to_cell_type=mapping, groupby="scatlas_cluster", obs_col="cell_type_manual",
        table_name="manual_cluster_annotation", unknown_label="Unknown",
    )
    if make_figures:
        sap.pl.dotplot(atlas, genes=DOTPLOT_GENES, groupby="scatlas_cluster", use_data="data_log1p",
                       **fig("12_dotplot_clusters.png"))
        sap.pl.umap(atlas, color="cell_type_manual", legend_loc="on_data", sample_n=None,
                    point_size=20, figsize=(9, 7), **fig("13_umap_cell_type.png"))
        present = [c for c in CELL_TYPE_ORDER if c in set(mapping.values())]
        sap.pl.dotplot(atlas, genes=DOTPLOT_GENES, groupby="cell_type_manual", use_data="data_log1p",
                       order=present, **fig("14_dotplot_cell_type.png"))
    tick("annotation")

    # Collect results ---------------------------------------------------------------
    obs = _obs_with_id(atlas)
    obs = obs[obs["filter_cells"].astype(bool)]
    umap = atlas.get_obsm_df("obsm_X_umap").reset_index()
    cells = obs[["atlas_cell_id", "atlas_cell_name", "scanpy_cell_type", "scatlas_cluster",
                 "cell_total_counts", "n_genes_by_counts", "pct_counts_mt"]].merge(
        umap, on="atlas_cell_id", how="left")
    cells["cell_type_manual"] = cells["scatlas_cluster"].astype(str).map(mapping)
    var = atlas.get_var_df()

    pca = atlas.get_obsm_df("obsm_X_pca")
    pca.index = cells.set_index("atlas_cell_id").loc[pca.index, "atlas_cell_name"].to_numpy()
    pca.index.name = "atlas_cell_name"
    pca.round(5).to_csv(res_dir / "pca_coordinates.csv")
    cells.to_csv(res_dir / "cell_assignments.csv", index=False)
    rank.groupby("group").head(10).to_csv(res_dir / "cluster_markers_top10.csv", index=False)
    scores.round(3).to_csv(res_dir / "cluster_marker_scores.csv")
    pd.Series(mapping, name="cell_type").rename_axis("cluster").to_csv(res_dir / "cluster_to_cell_type.csv")
    contingency = pd.crosstab(cells["scatlas_cluster"], cells["scanpy_cell_type"])
    contingency.to_csv(res_dir / "cluster_vs_scanpy_labels.csv")
    hvg_names = var.loc[var["highly_variable_genes"].astype(bool), "atlas_gene_name"].tolist()
    pd.Series(hvg_names, name="gene").to_csv(res_dir / "hvg_genes.csv", index=False)

    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    result = {
        "cells_raw": n_cells_raw, "genes_raw": n_genes_raw,
        "cells_after_qc": int(len(cells)), "genes_after_qc": int(var["filter_genes"].astype(bool).sum()),
        "n_hvg": len(hvg_names),
        "seed": seed,
        "n_clusters": int(cells["scatlas_cluster"].nunique()),
        "cluster_sizes": {str(k): int(v) for k, v in cells["scatlas_cluster"].value_counts().sort_index().items()},
        "cluster_to_cell_type": mapping,
        "ari_clusters_vs_scanpy_labels": float(adjusted_rand_score(cells["scanpy_cell_type"], cells["scatlas_cluster"])),
        "nmi_clusters_vs_scanpy_labels": float(normalized_mutual_info_score(cells["scanpy_cell_type"], cells["scatlas_cluster"])),
        "timings_s_cumulative": timings,
    }
    result["_summary_table"] = summary
    result["_hvg_names"] = hvg_names
    result["_cells"] = cells
    serialisable = {k: v for k, v in result.items() if not k.startswith("_")}
    (res_dir / "summary.json").write_text(json.dumps(serialisable, indent=2))
    import matplotlib.pyplot as plt

    plt.close("all")
    print(atlas.describe())
    atlas.close()
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data" / "pbmc3k_counts.h5ad")
    ap.add_argument("--out", type=Path, default=HERE, help="figures/ and results/ are written here")
    ap.add_argument("--db", type=Path, default=None, help="path of the .sasql database (default: <out>/work/)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.data.exists():
        raise SystemExit(f"{args.data} not found - run prepare_data.py first")
    res = run_workflow(args.data, args.out, args.db, make_figures=not args.no_figures, seed=args.seed)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("_")}, indent=2))


if __name__ == "__main__":
    main()
