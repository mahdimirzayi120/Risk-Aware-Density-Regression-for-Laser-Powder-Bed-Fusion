# Data

`dataset.xlsx`, sheet `data`: 1,579 rows. Source: Barrionuevo, La Fé-Perdomo and Ramos-Grez (2025), *Scientific Data* 12, 375, https://doi.org/10.1038/s41597-025-04576-x. The proposal states a CC BY 4.0 licence; confirm this on the article page before making the repository public.

`processed.csv` is produced by `experiments/01_prepare_data.py`:

- 36 duplicates removed (same alloy, P, v, hatch, layer and RD): 24 across two papers, 12 within one paper; 1,543 rows remain.
- `paper`: normalised DOI. `group`: papers sharing at least five identical records or settings are merged.
- `split`: 1,227 development rows (68 papers) and 316 test rows (17 papers); seed 42. `split_draft` keeps the split before six rows of a twin paper were moved to development.

`alloy_compositions.csv`, `alloy_composition_descriptors.csv` and `composition_sources.csv` hold nominal compositions compiled by the team from standards and datasheets.
