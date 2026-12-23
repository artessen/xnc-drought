# Changelog

## 1.1.0 (2026-12-23)

- New `pzero_method='centre_of_mass'` in `compute_standardized_indicator`, `spi`, `spei`, `ssmi` and `sqi`: totals at or below `min_value` get the centre of the zero class, `(n0 + 1) / (2 * (n + 1))`, capped at the mixed distribution of `min_value` so that a zero never ranks above a non-zero total. Zero totals at calendar positions without a zero in the reference period become finite instead of `-inf` (with a positive `min_value`). The default `'empirical'` gives bit-identical results to 1.0.1.
- Parameter files hold the number of valid reference values (`n_ref`) and the attributes `compute_pzero` and `min_value`, and one file serves both methods. Files written by 1.0.1 or earlier still work with the default and raise a `ValueError` asking for a refit with `'centre_of_mass'`. The probability of zero returned in memory carries `n_ref` as a coordinate.
- Outputs computed with a probability of zero record `pzero_method` as a global attribute.
- New validation script `validation/compare_pzero_methods.py` with its log (ERA5, western Mediterranean).

## 1.0.1 (2026-12-17)

- Rolling accumulations (`agg_period`) are computed in float64 and returned in the input dtype, so results no longer depend on whether `bottleneck` is installed. With `bottleneck`, xarray's float32 running-window sums drifted by up to about 2e-5 relative depending on where the series started, which shifted SPI values by up to about 1e-4, could move extreme-tail values between `-inf` and finite, and made one-call and two-step runs differ. New regression test `test_rolling_accumulation_independent_of_bottleneck`. The run time is unchanged within noise.
- README performance figures re-measured with `bottleneck` installed (scaling unchanged; the xclim comparison is faster on this machine for both packages, with or without `bottleneck`).

## 1.0.0 (2026-12-14)

First public release, from the JRC internal modules `aux_drought_indices.py` and `aux_pet_ETo.py`, with a new module for extreme value analysis. Depends on `xnc-tools` 1.0.0.

- `spi`, `spei`, `ssmi`, `sqi`, `compute_standardized_indicator`, `fit_dist_params`, `get_dask_client` and `get_dist` in `xnc_drought`, and the PET methods in `xnc_drought.pet`, with the Aschonitis et al. (2017) coefficient grids bundled (CC-BY-3.0).
- Reading, dekad identification and writing use `xnc-tools`. Outputs are written with `xnc_tools.write_nc_xr`.
- Output metadata no longer default to a personal author, contact and institution: `author` and `contact` are written only when given, and a `source` attribute records the package version.
- New `centred` argument (alias `centered`) on all functions: re-centres longitudes before `bbox`, so domains crossing Greenwich can be selected from 0-360 inputs.
- Work is split into at least twice as many spatial tiles as workers, for both fitting and standardisation, so that every worker is busy (previously one tile per calendar position for the fit, and often a single tile for the standardisation).
- New `max_memory_gb` and `n_blocks` arguments: the domain is processed in latitude bands to keep peak memory within a budget, with resumable per-band files when writing to disk. Results are identical to a single-piece run.
- `no_negative_values` is applied in place on the loaded copy, and per-period intermediates are released as soon as possible.
- New `overwrite` argument (default `False`): existing output and parameter files raise `FileExistsError` instead of being replaced silently.

Fixes relative to the internal module (applied to the internal module as well on 2026-12-09), each confirmed against an independent implementation with Hosking's R package `lmom`:

- Fitting within `compute_standardized_indicator` (no `par_file`) failed with a `ValueError` for any accumulation period above 1. The accumulation function is now passed to the fit, and the reference period is read even where it lies outside the computation period (it was previously cut to the computation period).
- Missing values became zeros: inputs already at the target time step were re-aggregated with a `sum` without minimum count, and `no_negative_values` replaced missing values with 0. Inputs at the target step are now used as they are, genuine aggregation keeps all-missing periods missing, and `no_negative_values` leaves missing values alone.
- For monthly inputs the last month of the reference period (December of its last year) was left out of the fit, because re-aggregation moved timestamps to the month end. Monthly aggregation now labels periods at the month start, and inputs at the target step are not re-aggregated.
- The probability of zero was divided by all years of the reference period, missing ones included, which biased it low wherever values were missing (at least the first k-1 calendar positions of a k-step index). It is now the share of zeros among valid values.
- Output file names replaced every `.nc` in the path (`out_file.replace('.nc', ...)`), so a folder name containing `.nc` produced a wrong path. Only the extension is replaced now. (Not patched in the internal module.)
- In-memory dekadal `DataArray`s were rejected by the wrappers; they are now accepted, and daily in-memory inputs are aggregated to dekads with `xnc-tools`.
- An accumulation of one time step (`agg_period` containing 1) kept the step that precedes the reference window, which is read so that longer accumulations have their lead-in: when the record started before the reference period, one extra value per calendar position entered that fit in the one-call route (one extra December for monthly data), and `agg_period=[1]` alone also returned one step before `computation_period`. Both are trimmed now, and the one-call and parameter-file routes agree exactly. Found while writing the example notebooks. (Applied to the internal module as well on 2026-12-10, which is now marked stale in favour of this package.)

Documentation:

- Four example notebooks in `examples/`: SPI from monthly data, SPEI from daily data on dekads, fitting once and applying many times, and parallel computing and large domains. They run on synthetic data and are stored with their outputs.
- Docstrings use one style (`:param`/`:return`) throughout, as in `xnc-tools`.
- Scaling plot (`docs/scaling.png`) and a speed and agreement comparison against `xclim` (`benchmarks/compare_xclim.py`).

Extreme value analysis:

- New module `xnc_drought.extremes`: per-cell extreme value analysis of gridded time series. Block extremes (`block_extremes`, with partial-block removal, seasonal blocks and water years) fitted with the GEV (`fit_gev`, `gev_return_levels`), and peaks over threshold with runs declustering (`decluster`) fitted with the generalised Pareto distribution and the cluster rate (`fit_gpd`, `gpd_return_levels`, `threshold_stability`). Upper or lower tail, L-moments (vectorised) or maximum likelihood, bootstrap intervals for return levels and shape, physical bounds, and the one-call `return_levels` from NetCDF to NetCDF. Ported and extended from `raster_return_levels` in the R package rgeoproc; L-moment fits checked against R `lmom`.
- `return_levels` gains `max_memory_gb` and `n_blocks` (latitude bands, resumable with `out_file`, identical to a single-piece run) and `centred`. Bootstrap draws no longer depend on the chunking, so intervals are the same for any `ncores` or band layout. The bootstrap resamples cells in batches to bound its temporary arrays, and the upper-tail POT path no longer copies the series.
- Non-stationary extreme value fits by maximum likelihood: `fit_gev_ns` (location and/or log-scale linear in a covariate) and `fit_gpd_ns` (log-scale linear in a covariate, with a threshold that follows the covariate by per-cell quantile regression), `gev_return_levels_ns` and `gpd_return_levels_ns` for effective return levels, and `covariate`, `trend`, `at` and `threshold_trend` in `return_levels`. Each fit reports AIC, BIC and a likelihood-ratio test against the stationary MLE fit. Checked against R `extRemes`. With a covariate, `max_memory_gb` plans the latitude bands with a larger memory factor (16 rather than 10), measured on ERA5 Europe 1950-2024. Notebook 05 gains a non-stationary GEV section.
- New example notebook `05_return_levels.ipynb` on a bundled ERA5 daily precipitation sample (`examples/data/`, 63 cells around Valencia, 1981-2024, CC-BY 4.0).
- README: full reference list for the method papers, checked against their DOIs.
