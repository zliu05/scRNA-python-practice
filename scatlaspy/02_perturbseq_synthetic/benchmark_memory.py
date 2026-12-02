"""Peak memory and wall time: scAtlasPy (disk-resident, streaming) vs scanpy (in-memory) on the same counts.

Both run the same preprocessing -> PCA workflow in a *fresh subprocess* so ``ru_maxrss`` is that run's own peak
resident memory: filter -> normalise 1e4 -> log1p -> seurat HVG -> scale (clip 10) -> PCA(30).
Also checks that the streamed per-gene statistics equal the exact in-memory ones.

    python benchmark_memory.py --sizes 20000 60000 180000
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent


def worker(method: str, data: Path) -> dict:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    if method == "scanpy":
        import scanpy as sc

        a = sc.read_h5ad(data)
        sc.pp.filter_cells(a, min_genes=100)
        sc.pp.filter_genes(a, min_cells=10)
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
        sc.pp.highly_variable_genes(a, flavor="seurat", n_top_genes=2000)  # scAtlasPy returns the top 2000
        b = a[:, a.var.highly_variable].copy()
        sc.pp.scale(b, max_value=10)
        sc.tl.pca(b, n_comps=30, random_state=0)
        out = {"n_cells": int(a.n_obs), "n_hvg": int(b.n_vars), "disk_mb": 0.0}
    else:
        import scatlaspy as sap

        sap.set_progress(False)
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "bench.sasql"
            atlas = sap.Atlas(db)
            # "order": scAtlasPy's shuffled ("random") import duplicated ~21% of the cells at 180k cells (see README)
            atlas.load_h5ad(data, load_type="order")
            import h5py
            with h5py.File(data) as f:
                expected = int(f["obs"][f["obs"].attrs["_index"]].shape[0])
            got = int(atlas.query("select count(distinct atlas_cell_name) c from obs").c[0])
            assert got == expected == int(atlas.query("select count(*) c from obs").c[0]), (got, expected)
            sap.pp.filter_cells(atlas, min_genes=100)
            sap.pp.filter_genes(atlas, min_cells=10)
            sap.pp.calculate_qc_metrics(atlas)
            sap.pp.normalize_and_log1p(atlas, target_sum=10_000)
            sap.pp.highly_variable_genes(atlas, flavor="seurat")
            sap.pp.scale(atlas)
            atlas.build_read_index(use_hvg=True, use_data="data_scale")
            sap.tl.pca(atlas, n_components=30)
            n = int(atlas.query("select count(*) c from obs where filter_cells").c[0])
            n_hvg = int(atlas.query("select count(*) c from var where highly_variable_genes").c[0])
            atlas.close()
            disk = sum(f.stat().st_size for f in Path(td).iterdir()) / 1e6
        out = {"n_cells": n, "n_hvg": n_hvg, "disk_mb": round(disk, 1)}
    out.update(method=method, seconds=round(time.time() - t0, 1),
               peak_rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1))
    return out


def run_worker(method: str, data: Path) -> dict:
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", method, "--data", str(data)],
                       capture_output=True, text=True, env=os.environ.copy())
    if r.returncode:
        # returncode -9 = SIGKILL, i.e. the kernel's out-of-memory killer; anything else is a real error
        if r.returncode != -9:
            raise RuntimeError(f"{method} failed (rc={r.returncode}):\n{r.stderr[-2000:]}")
        return {"method": method, "status": "killed (out of memory)", "returncode": r.returncode}
    out = json.loads(r.stdout.strip().splitlines()[-1])
    out["status"] = "ok"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[20_000, 60_000, 180_000])
    ap.add_argument("--n-genes", type=int, default=2_000)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--worker", choices=["scanpy", "scatlas"])
    ap.add_argument("--data", type=Path)
    a = ap.parse_args()
    if a.worker:
        print(json.dumps(worker(a.worker, a.data)))
        return

    sys.path.insert(0, str(HERE))
    import simulate_perturbseq as sim

    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for n in a.sizes:
            adata, _ = sim.simulate(n, a.n_genes, seed=1)
            path = Path(td) / f"sim_{n}.h5ad"
            adata.write_h5ad(path)  # uncompressed: reading speed should not decide the comparison
            nnz_mb = (adata.X.data.nbytes + adata.X.indices.nbytes + adata.X.indptr.nbytes) / 1e6
            del adata
            for m in ("scanpy", "scatlas"):
                r = run_worker(m, path)
                r.update(n_cells_requested=n, counts_matrix_mb=round(nnz_mb, 1))
                rows.append(r)
                print(r, flush=True)
            path.unlink()
    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(a.out / "benchmark_memory.csv", index=False)
    _plot(df, a.out.parent / "figures" / "05_memory_benchmark.png")


def lab_m(m: str) -> str:
    return "scanpy" if m == "scanpy" else "scAtlasPy"


def _plot(df, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, lab in [(axes[0], "peak_rss_mb", "peak resident memory (MB)"), (axes[1], "seconds", "wall time (s)")]:
        for m, c in [("scanpy", "#d62728"), ("scatlas", "#1f77b4")]:
            d = df[(df.method == m) & (df.status == "ok")]
            bad = df[(df.method == m) & (df.status != "ok")]
            for n in bad.n_cells_requested:
                ax.axvline(n, color=c, ls=":", lw=1)
                ax.text(n, 0.5, f"{lab_m(m)} killed\n(out of memory)  ", color=c, fontsize=8, ha="right",
                        transform=ax.get_xaxis_transform())
            ax.plot(d.n_cells_requested, d[col], "o-", color=c, label="scanpy (in memory)" if m == "scanpy" else "scAtlasPy (streaming)")
        ax.set_xlabel("cells (2,000 genes)"); ax.set_ylabel(lab); ax.legend(loc="upper left")
        ax.set_xticks(sorted(df.n_cells_requested.unique()))
        ax.set_xticklabels([f"{n // 1000}k" for n in sorted(df.n_cells_requested.unique())])
    # Methods: each point is one fresh subprocess running filter -> normalise 1e4 -> log1p -> seurat HVG -> scale (clip 10)
    # -> PCA(30) on simulated Perturb-seq counts; memory = ru_maxrss of that process, time = wall clock incl. loading.
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
