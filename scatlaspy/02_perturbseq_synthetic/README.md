# 02 · Perturb-seq with scAtlasPy (simulated screen with known answers)

SQL over perturbation metadata, per-perturbation effects against control, and a memory/time benchmark against scanpy.

> **The data are simulated.** The real Perturb-seq sets (Norman 2019 / Replogle 2022 on Zenodo via scPerturb) could not be
> downloaded in the environment where this was built (every data host except GitHub raw files was blocked).
> The simulator plants a ground truth, so the analysis is *scored* instead of eyeballed. For real data the SQL and
> differential-expression steps apply as they are (h5ad with obs columns `perturbation`, with control = `"control"`,
> `target_gene`, `batch`), but `run_perturbseq.py` currently also requires the truth file, so the scoring step would
> need to be made optional first. Not done or tested.

## Run it

Python 3.11 or 3.12 (see `requirements.txt`).

```bash
pip install -r requirements.txt
python simulate_perturbseq.py       # 30k cells x 2,000 genes, 60 perturbations + 6,000 controls -> data/
python run_perturbseq.py            # ~15 s: SQL summaries, DE of every perturbation vs control, scoring, figures/results
python benchmark_memory.py          # ~4-5 min, needs ~7 GB RAM: 20k / 60k / 180k cells, scanpy vs scAtlasPy
pytest                              # 12 tests (~1 min)
```

## What the simulation plants

* 60 CRISPRi-style perturbations (one target gene each) + non-targeting controls; 4 batches; overdispersed counts.
* Every perturbation knocks its target down to 20% of baseline.
* 50 are **active**: they also shift a 40-gene pathway ("module", half up, half down) by log fold-change 0.5-1.2.
  Perturbations sharing a module share the pathway, as real complexes do. 10 are **inactive** (knockdown only).

## Results (`results/summary.json`)

| question | result |
|---|---|
| own target knocked down and called (LFC < -0.25, FDR < 0.01) | 60 / 60 |
| planted downstream genes recovered (AUROC of \|t\|, active perturbations) | median 0.998, min 0.90 |
| direction of called planted genes correct | median 100% |
| specificity: genes called besides the target, inactive vs active perturbations | median 1 (max 5) vs median 39 |
| shared pathways recovered by clustering effect profiles (ARI) | 1.00 with t-scores, 0.40 with raw log fold-changes |
| `rank_genes_groups` for all 60 perturbations x 2,000 genes (30k cells) | 1.1 s |

![recovery](figures/02_knockdown_and_recovery.png)
![pathways](figures/03_effect_profile_heatmap.png)

**Effect profiles should be compared as t-scores, not log fold-changes.** Log fold-changes of lowly expressed genes are large
and noisy and swamp the shared signal (ARI 0.40); dividing by the standard error (t-scores) gives ARI 1.00. I changed
the profile after seeing the first result against the truth, so treat the 1.00 as "the right statistic", not as an
untouched held-out test.

## SQL over perturbation metadata (`sql_queries.py`)

scAtlasPy keeps `obs`, `var` and every result table in one DuckDB file, so metadata questions are plain SQL via
`atlas.query(...)`. The queries produce the `results/sql_*.csv` files:

* cells and UMIs per perturbation, flagging thin perturbations (< 200 cells);
* batch composition of each perturbation (`sum(count(*)) OVER (PARTITION BY ...)`) and the worst batch concentration (max 0.34 here, i.e. no confounding);
* DE summary per perturbation (`count(*) FILTER (WHERE ...)`), the knockdown of each perturbation's own target (a JOIN of
  the DE table to `obs`), and genes that respond in >= 3 perturbations.

## Memory and time vs scanpy (`results/benchmark_memory.csv`)

Same workflow in a fresh process each (filter, normalise, log1p, 2,000 seurat HVGs, scale, PCA 30), on this 2-CPU / 7 GB machine:

| cells | scanpy peak RAM / time | scAtlasPy peak RAM / time | scAtlasPy database |
|---|---|---|---|
| 20k | 1.4 GB / 18 s | 1.9 GB / 17 s | 0.27 GB |
| 60k | 3.5 GB / 44 s | 3.5 GB / 34 s | 0.80 GB |
| 180k | **killed (out of memory)** | 5.8 GB / 89 s | 2.4 GB |

![benchmark](figures/05_memory_benchmark.png)

Honest reading: scAtlasPy is **not** lighter on small data (it is slightly heavier at 20k and equal at 60k), is faster at 60k,
and was the only one to finish at 180k cells on a 7 GB machine. Its peak memory still grows with cell number here, and
DuckDB's default memory limit is 4 GB, so this is not a flat curve. One run per point on one machine; no repeats, so small
differences are within noise. The database holds the counts plus the log1p and scaled copies (about 2.7x the sparse matrix).

## Things worth knowing

* **scAtlasPy bug: shuffled import duplicates cells on larger files.** `load_h5ad(path, load_type="random")` (the default)
  on a 179,971-cell file produced 218,756 rows (38,785 duplicated cell names, 135.7M stored values vs 111.6M in the file);
  20k, 60k and 30k-cell files were correct. `load_type="order"` imported the same file exactly. Everything downstream
  would silently run on duplicated cells. `run_perturbseq.py` checks the imported cell count against the file
  (`check_import`) and the benchmark uses `"order"`. Worth reporting upstream; I have not opened an issue.
* Same requirements pins as example 01 (`duckdb<2`, Python <= 3.12, `setuptools<81`, scAtlasPy from GitHub).
* `rank_genes_groups` log fold-changes are not finite-safe for near-silent genes (`lfc_eps`); `sql_recurrent_responders`
  ignores genes with mean expression <= 0.05 in both groups.
