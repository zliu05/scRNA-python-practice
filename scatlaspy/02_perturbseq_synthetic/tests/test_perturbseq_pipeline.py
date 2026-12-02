"""Score scAtlasPy's per-perturbation analysis against the planted truth (small 12k x 1k simulation)."""
import numpy as np
import pandas as pd


def test_all_knockdowns_detected(pipeline):
    r, _ = pipeline
    assert r["summary"]["knockdown_detection_rate"] >= 0.95


def test_planted_downstream_genes_recovered(pipeline):
    r, _ = pipeline
    per = r["per_perturbation"]
    assert r["summary"]["median_auroc_planted_genes"] > 0.95
    assert r["summary"]["median_sign_agreement"] > 0.9
    # strong perturbations must be recovered almost perfectly
    assert per.loc[per.strength > 0.9, "auroc_planted_genes"].min() > 0.9


def test_inactive_perturbations_are_quiet(pipeline):
    """Specificity: knockdown-only perturbations should call few genes besides their target."""
    s = pipeline[0]["summary"]
    assert s["inactive_median_non_target_calls"] <= 5
    assert s["active_median_non_target_calls"] > 4 * max(1, s["inactive_median_non_target_calls"])


def test_shared_pathways_recovered_from_t_scores(pipeline):
    s = pipeline[0]["summary"]
    assert s["module_recovery_ari"] > 0.8


def test_sql_and_pandas_agree(pipeline):
    r, d = pipeline
    knock = pd.read_csv(d / "results" / "sql_target_knockdown.csv")
    assert len(knock) == len(r["per_perturbation"])  # one JOIN row per perturbation
    from run_perturbseq import FDR, LFC

    sql_n = int(((knock.logfoldchanges < -LFC) & (knock.pvals_adj < FDR)).sum())
    assert sql_n == int(r["per_perturbation"].knockdown_detected.sum())


def test_sql_cell_counts_match_truth(pipeline, sim):
    r, d = pipeline
    adata, _ = sim
    sql = pd.read_csv(d / "results" / "sql_cells_per_perturbation.csv").set_index("perturbation").n_cells
    true = adata.obs.perturbation.value_counts()
    assert (sql.reindex(true.index) == true).all()


def test_batch_balance_query(pipeline):
    d = pipeline[1]
    bal = pd.read_csv(d / "results" / "sql_batch_balance.csv")
    assert np.allclose(bal.groupby("perturbation").frac_of_perturbation.sum(), 1.0, atol=0.01)
    assert pd.read_csv(d / "results" / "sql_max_batch_fraction.csv").max_batch_fraction.max() < 0.5


def test_streamed_gene_means_equal_exact(pipeline, sim, tmp_path):
    """scAtlasPy's database-side statistics must match numpy on the in-memory matrix."""
    import scatlaspy as sap

    adata, _ = sim
    d = pipeline[1]
    atlas = sap.Atlas(tmp_path / "x.sasql")
    atlas.load_h5ad(d / "sim.h5ad", load_type="random")
    sap.pp.calculate_qc_metrics(atlas)
    var = atlas.get_var_df()
    atlas.close()
    exact = np.asarray(adata.X.sum(0)).ravel()
    got = var.set_index("atlas_gene_name").loc[adata.var_names, "gene_total_counts"].to_numpy()
    assert np.allclose(got, exact)
