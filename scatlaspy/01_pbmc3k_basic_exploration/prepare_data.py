"""Prepare the PBMC 3k input file for the scAtlasPy basic exploration example.

The scAtlasPy tutorial starts from a raw-count PBMC 3k h5ad file. No such file is
reachable from every environment, but a processed copy of the same dataset is hosted
in the chanzuckerberg/cellxgene repository on GitHub. Its ``.raw`` layer holds
log1p(UMI counts), so the original integer counts can be recovered exactly:

    counts = round(expm1(raw))

This script downloads that file, recovers the counts, checks that the recovery is exact
and writes ``data/pbmc3k_counts.h5ad``. The cell-type labels of the Scanpy tutorial are
kept as ``scanpy_cell_type`` so that the scAtlasPy results can be compared with them.

Usage (from this folder):  python prepare_data.py
"""
import hashlib
import shutil
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

URL = ("https://raw.githubusercontent.com/chanzuckerberg/cellxgene/main/"
       "example-dataset/pbmc3k.h5ad")
SHA256 = "0db367b991dd95809732b218539ede489bea99113807f62ebd7ccc970025fe38"
DATA_DIR = Path(__file__).resolve().parent / "data"
SOURCE = DATA_DIR / "pbmc3k_processed_source.h5ad"
OUT = DATA_DIR / "pbmc3k_counts.h5ad"


def sha256sum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_source(path=SOURCE):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with urllib.request.urlopen(URL, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(path)
    if sha256sum(path) != SHA256:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def recover_counts(source):
    """Return an AnnData with integer UMI counts in X (cells x genes)."""
    a = ad.read_h5ad(source)
    raw = sparse.csr_matrix(a.raw.X)
    values = np.expm1(raw.data.astype(np.float64))
    counts_data = np.rint(values)
    # The recovery is exact only if every value was a log1p of an integer.
    if np.abs(values - counts_data).max() > 1e-3 or counts_data.min() < 1:
        raise ValueError("raw layer is not log1p of integer counts")
    counts = sparse.csr_matrix((counts_data.astype(np.float32), raw.indices, raw.indptr),
                               shape=raw.shape)

    out = ad.AnnData(
        X=counts,
        obs=pd.DataFrame({"scanpy_cell_type": a.obs["louvain"].astype(str).to_numpy()},
                         index=a.obs_names.copy()),
        var=pd.DataFrame(index=a.raw.var_names.copy()),
    )
    out.obs["scanpy_cell_type"] = out.obs["scanpy_cell_type"].astype("category")

    # Consistency with the metadata stored in the source file.
    total = np.asarray(counts.sum(axis=1)).ravel()
    n_genes = np.diff(counts.indptr)
    info = {
        "cells": out.n_obs, "genes": out.n_vars,
        "total_umi": int(total.sum()),
        "matches_n_counts_column": bool(np.allclose(total, a.obs["n_counts"].to_numpy())),
        "nnz_per_cell_le_n_genes": bool((n_genes <= a.obs["n_genes"].to_numpy()).all()),
    }
    return out, info


def main():
    out, info = recover_counts(download_source())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(OUT, compression="gzip")
    print(f"wrote {OUT.name}: {info}")
    return info


if __name__ == "__main__":
    main()
