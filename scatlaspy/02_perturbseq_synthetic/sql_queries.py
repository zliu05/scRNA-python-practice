"""SQL used against the scAtlasPy database (DuckDB). Table/column names are scAtlasPy's:
``obs`` (one row per cell), ``var`` (one row per gene), and the result table written by
``rank_genes_groups`` (one row per perturbation x gene)."""

# cells per perturbation + simple per-perturbation QC; flags thin perturbations
CELLS_PER_PERTURBATION = """
SELECT perturbation,
       any_value(target_gene)                       AS target_gene,
       count(*)                                     AS n_cells,
       round(avg(cell_total_counts), 1)             AS mean_umi,
       round(avg(n_genes_by_counts), 1)             AS mean_genes,
       count(*) < {min_cells}                       AS thin
FROM obs
WHERE filter_cells
GROUP BY perturbation
ORDER BY n_cells DESC
"""

# batch composition of each perturbation: a perturbation confined to one batch would confound effect and batch
BATCH_BALANCE = """
SELECT perturbation, batch, count(*) AS n_cells,
       round(count(*) * 1.0 / sum(count(*)) OVER (PARTITION BY perturbation), 3) AS frac_of_perturbation
FROM obs
WHERE filter_cells
GROUP BY perturbation, batch
ORDER BY perturbation, batch
"""

# perturbations whose cells are concentrated in a single batch (max batch fraction)
MAX_BATCH_FRACTION = """
SELECT perturbation, max(frac) AS max_batch_fraction
FROM (SELECT perturbation, batch, count(*) * 1.0 / sum(count(*)) OVER (PARTITION BY perturbation) AS frac
      FROM obs WHERE filter_cells GROUP BY perturbation, batch)
GROUP BY perturbation
ORDER BY max_batch_fraction DESC
"""

# per-perturbation differential-expression summary from the rank_genes_groups result table
DE_SUMMARY = """
SELECT "group" AS perturbation,
       count(*) FILTER (WHERE pvals_adj < {fdr} AND abs(logfoldchanges) > {lfc})                           AS n_de_genes,
       count(*) FILTER (WHERE pvals_adj < {fdr} AND logfoldchanges >  {lfc})                                AS n_up,
       count(*) FILTER (WHERE pvals_adj < {fdr} AND logfoldchanges < -{lfc})                                AS n_down
FROM {table}
GROUP BY "group"
ORDER BY n_de_genes DESC
"""

# the knockdown of each perturbation's own target: join the DE table to the perturbation's target gene
TARGET_KNOCKDOWN = """
SELECT d."group" AS perturbation, d.names AS target_gene, d.logfoldchanges, d.pvals_adj,
       d.mean_in AS mean_perturbed, d.mean_ref AS mean_control
FROM {table} d
JOIN (SELECT DISTINCT perturbation, target_gene FROM obs) t
  ON d."group" = t.perturbation AND d.names = t.target_gene
ORDER BY d.logfoldchanges
"""

# genes that respond in many perturbations (pleiotropic / shared pathway genes)
RECURRENT_RESPONDERS = """
SELECT names AS gene, count(DISTINCT "group") AS n_perturbations,
       round(avg(logfoldchanges), 3) AS mean_lfc
FROM {table}
WHERE pvals_adj < {fdr} AND abs(logfoldchanges) > {lfc}
  AND greatest(mean_in, mean_ref) > 0.05   -- ignore near-silent genes: their log-fold-change is dominated by lfc_eps
GROUP BY names
HAVING count(DISTINCT "group") >= {min_perts}
ORDER BY n_perturbations DESC, gene
"""
