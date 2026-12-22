# Thesis metric figures

Run `all`. [Combined PDF](all_figures.pdf) · [Captions, source CSVs, input hashes, and library versions](manifest.json)

From the repository root, run `python3 eval/metrics/plot_results.py` to rebuild from the five saved metric CSVs. Use `--run-id`, `--input-dir`, and `--output-dir` to select other data or destinations. `--formats` selects individual exports and `--dpi` controls raster resolution.

Structured diversity samples from the whole pool at each size. The other curves use nested prefixes. Semantic 95% intervals describe repeated subsampling within each prefix. Exact duplicate rates use every nonblank text in the prefix.

[Contact sheet](contact_sheet.png) · PNG exports at 300 dpi

| Figure | Files |
|---|---|
| Distributional fidelity | [PDF](01_distributional_fidelity.pdf) · [SVG](01_distributional_fidelity.svg) · [PNG](01_distributional_fidelity.png) |
| Structured diversity | [PDF](02_structured_diversity.pdf) · [SVG](02_structured_diversity.svg) · [PNG](02_structured_diversity.png) |
| Semantic diversity across prefixes | [PDF](03_semantic_diversity.pdf) · [SVG](03_semantic_diversity.svg) · [PNG](03_semantic_diversity.png) |
| Semantic diversity at the largest prefix | [PDF](04_semantic_diversity_comparison.pdf) · [SVG](04_semantic_diversity_comparison.svg) · [PNG](04_semantic_diversity_comparison.png) |
| Near duplicates across prefixes | [PDF](05_near_duplicates.pdf) · [SVG](05_near_duplicates.svg) · [PNG](05_near_duplicates.png) |
| Exact duplicates across dataset prefixes | [PDF](06_exact_duplicates.pdf) · [SVG](06_exact_duplicates.svg) · [PNG](06_exact_duplicates.png) |
| Duplicate metrics at the largest prefix | [PDF](07_duplicate_comparison.pdf) · [SVG](07_duplicate_comparison.svg) · [PNG](07_duplicate_comparison.png) |
| Nearest-neighbor similarity across prefixes | [PDF](08_nearest_neighbor_similarity.pdf) · [SVG](08_nearest_neighbor_similarity.svg) · [PNG](08_nearest_neighbor_similarity.png) |
| Selected high-similarity text pairs | [PDF](09_duplicate_examples.pdf) · [SVG](09_duplicate_examples.svg) · [PNG](09_duplicate_examples.png) |
