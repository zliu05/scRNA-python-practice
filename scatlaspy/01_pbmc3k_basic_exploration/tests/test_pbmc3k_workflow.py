"""Integration tests: scAtlasPy PBMC3k workflow vs. scanpy on the same raw counts.

Thresholds are deliberately loose: scAtlasPy's UMAP / Louvain are *distilled*
(neural-network) approximations and scanpy's are exact, so agreement is
expected to be high but not perfect.
"""
import numpy as np
import pandas as pd


def test_counts_are_integers(counts_path):
    import anndata as ad

    X = ad.read_h5ad(counts_path).X
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    assert X.min() >= 0 and np.allclose(X, np.rint(X))


def test_qc_and_hvg(workflow):
    res, _ = workflow
    assert res["cells_raw"] == 2638 and res["genes_raw"] == 13714
    assert res["cells_after_qc"] == 2638  # PBMC3k is already filtered
    assert 13000 < res["genes_after_qc"] <= 13714
    assert res["n_hvg"] == 2000


def test_cluster_structure(workflow):
    res, _ = workflow
    sizes = res["cluster_sizes"]
    assert 6 <= res["n_clusters"] <= 10
    assert sum(sizes.values()) == res["cells_after_qc"]
    assert min(sizes.values()) >= 10


def test_clusters_agree_with_reference_labels(workflow):
    res, _ = workflow
    assert res["ari_clusters_vs_scanpy_labels"] > 0.5
    assert res["nmi_clusters_vs_scanpy_labels"] > 0.65


def test_annotation_matches_reference_labels(workflow):
    """Marker-derived labels vs. the scanpy tutorial's labels, never used for the mapping."""
    res, _ = workflow
    cells = res["_cells"]
    ref = cells["scanpy_cell_type"].str.replace(" cells", "", regex=False)  # "CD4 T cells" -> "CD4 T"
    pred = cells["cell_type_manual"]
    major = ref.isin(["CD4 T", "CD8 T", "B", "NK", "CD14+ Monocytes", "FCGR3A+ Monocytes"])
    acc = (pred[major] == ref[major]).mean()
    assert acc > 0.8, acc


def test_result_files_written(workflow):
    _, out = workflow
    for name in ["summary.json", "cell_assignments.csv", "cluster_markers_top10.csv",
                 "cluster_to_cell_type.csv", "hvg_genes.csv", "pca_coordinates.csv"]:
        assert (out / "results" / name).exists(), name
    cells = pd.read_csv(out / "results" / "cell_assignments.csv")
    assert cells["atlas_cell_name"].is_unique


def test_hvg_overlap_with_scanpy(scanpy_comparison):
    assert scanpy_comparison["hvg_jaccard"] > 0.95


def test_pca_subspace_matches_scanpy(scanpy_comparison):
    assert scanpy_comparison["pca_subspace_similarity_20pcs"] > 0.85  # identical gene set + scale clipping


def test_clustering_matches_scanpy(scanpy_comparison):
    assert scanpy_comparison["ari_scatlas_vs_scanpy"] > 0.7
    assert scanpy_comparison["nmi_scatlas_vs_scanpy"] > 0.75
