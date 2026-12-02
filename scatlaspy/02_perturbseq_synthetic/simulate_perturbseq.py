"""Simulate a CRISPRi Perturb-seq screen with known ground truth.

Real Perturb-seq data (Norman et al. 2019, Replogle et al. 2022) could not be downloaded in the
environment this example was built in, so the examples run on simulated counts whose answers are known.
Because the truth is planted, the analysis can be *scored* (did it find the knockdown? the downstream genes?
the shared pathways?) instead of only eyeballed. Swapping in a real h5ad later only needs the same obs columns.

Model
-----
* gene g has baseline mean mu_g ~ lognormal; cell c has library factor s_c ~ lognormal and a batch effect.
* counts ~ Poisson(s_c * mu_g * fold * Gamma(1/phi, phi))  (negative binomial, overdispersion phi)
* an *active* perturbation knocks its target down (fold 0.2) and shifts a pathway ("module") of genes:
  half up, half down, by a perturbation-specific strength (log fold-change 0.5-1.2). Perturbations in the
  same module share the pathway, so their effects are correlated (like real complexes / pathways).
* an *inactive* perturbation only knocks down its target (a guide that hits but has no phenotype).
* a fraction of cells carries a non-targeting guide ("control").

obs columns: perturbation ("control" or "PERT_<gene>"), target_gene, batch, is_control.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

KNOCKDOWN_FOLD = 0.2
DISPERSION = 0.3


def simulate(n_cells: int = 30_000, n_genes: int = 2_000, n_perts: int = 60, n_inactive: int = 10,
             n_modules: int = 4, genes_per_module: int = 40, control_frac: float = 0.2,
             n_batches: int = 4, seed: int = 0, chunk: int = 5_000):
    rng = np.random.default_rng(seed)
    genes = np.array([f"GENE{i:05d}" for i in range(n_genes)])
    mu = np.exp(rng.normal(-1.2, 1.1, n_genes))  # mean UMIs per cell for a typical-size cell

    # modules take the first genes; perturbation targets are drawn from the rest
    module_genes = [np.arange(m * genes_per_module, (m + 1) * genes_per_module) for m in range(n_modules)]
    module_sign = [np.where(np.arange(genes_per_module) % 2 == 0, 1.0, -1.0) for _ in range(n_modules)]
    target_pool = np.arange(n_modules * genes_per_module, n_genes)
    # targets must be expressed well enough for knockdown to be detectable
    well_expressed = target_pool[mu[target_pool] > np.quantile(mu, 0.5)]
    targets = rng.choice(well_expressed, n_perts, replace=False)

    pert_names = [f"PERT_{genes[t]}" for t in targets]
    active = np.ones(n_perts, bool)
    active[rng.choice(n_perts, n_inactive, replace=False)] = False
    module_of = np.where(active, np.arange(n_perts) % n_modules, -1)
    strength = np.where(active, rng.uniform(0.5, 1.2, n_perts), 0.0)

    # per-perturbation multiplicative fold changes (n_perts x n_genes), row n_perts = control
    log_fold = np.zeros((n_perts + 1, n_genes))
    for p in range(n_perts):
        log_fold[p, targets[p]] = np.log(KNOCKDOWN_FOLD)
        if active[p]:
            m = module_of[p]
            log_fold[p, module_genes[m]] += strength[p] * module_sign[m]
    fold = np.exp(log_fold)

    # cells per perturbation (unequal, at least 40) and controls
    n_ctrl = int(round(control_frac * n_cells))
    w = np.exp(rng.normal(0, 0.5, n_perts)); w /= w.sum()
    per = np.maximum(40, np.floor(w * (n_cells - n_ctrl)).astype(int))
    labels = np.concatenate([np.repeat(np.arange(n_perts), per), np.full(n_ctrl, n_perts)])
    labels = labels[rng.permutation(len(labels))]
    N = len(labels)

    batch = rng.integers(0, n_batches, N)
    batch_effect = np.exp(rng.normal(0, 0.1, (n_batches, n_genes)))
    lib = np.exp(rng.normal(0, 0.35, N))

    blocks = []
    for s in range(0, N, chunk):
        sl = slice(s, min(s + chunk, N))
        lam = mu[None, :] * fold[labels[sl]] * batch_effect[batch[sl]] * lib[sl, None]
        lam = lam * rng.gamma(1 / DISPERSION, DISPERSION, lam.shape)
        blocks.append(sp.csr_matrix(rng.poisson(lam).astype(np.float32)))
    X = sp.vstack(blocks, format="csr")

    pert_label = np.array(pert_names + ["control"])[labels]
    tgt = np.array([genes[t] for t in targets] + ["non-targeting"])[labels]
    obs = pd.DataFrame({"perturbation": pert_label, "target_gene": tgt,
                        "batch": [f"batch{b}" for b in batch], "is_control": labels == n_perts},
                       index=[f"cell{i:07d}" for i in range(N)])
    adata = ad.AnnData(X, obs=obs, var=pd.DataFrame(index=genes))

    truth = {
        "perturbations": {
            pert_names[p]: {
                "target_gene": str(genes[targets[p]]), "active": bool(active[p]),
                "module": int(module_of[p]), "strength": float(strength[p]),
                "up_genes": [str(genes[g]) for g, sgn in zip(module_genes[module_of[p]], module_sign[module_of[p]]) if sgn > 0] if active[p] else [],
                "down_genes": [str(genes[g]) for g, sgn in zip(module_genes[module_of[p]], module_sign[module_of[p]]) if sgn < 0] if active[p] else [],
            } for p in range(n_perts)
        },
        "params": {"n_cells": int(N), "n_genes": n_genes, "n_perts": n_perts, "n_inactive": n_inactive,
                   "n_modules": n_modules, "genes_per_module": genes_per_module, "knockdown_fold": KNOCKDOWN_FOLD,
                   "dispersion": DISPERSION, "seed": seed},
    }
    return adata, truth


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-cells", type=int, default=30_000)
    ap.add_argument("--n-genes", type=int, default=2_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    adata, truth = simulate(a.n_cells, a.n_genes, seed=a.seed)
    adata.write_h5ad(a.out / "perturbseq_sim.h5ad", compression="gzip")
    (a.out / "perturbseq_sim_truth.json").write_text(json.dumps(truth, indent=1))
    print(adata, "\nnnz/cell:", adata.X.nnz / adata.n_obs)


if __name__ == "__main__":
    main()
