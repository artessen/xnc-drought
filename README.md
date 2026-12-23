# xnc-drought

[![tests](https://github.com/artessen/xnc-drought/actions/workflows/ci.yml/badge.svg)](https://github.com/artessen/xnc-drought/actions/workflows/ci.yml)
[![License: EUPL-1.2](https://img.shields.io/badge/License-EUPL--1.2-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25194879.svg)](https://doi.org/10.5281/zenodo.25194879)

**Fast, multi-core standardised drought indices for gridded data.** `xnc-drought` computes the Standardized Precipitation Index (SPI), the Standardized Precipitation-Evapotranspiration Index (SPEI), the Standardized Soil Moisture Index (SSMI), the Standardized Streamflow Index (SQI), and the standardised index of any other variable, directly from NetCDF files or xarray objects. Distributions are fitted per grid cell and per calendar position (month, dekad or day of year) by L-moments or maximum likelihood, in parallel with dask, for several accumulation periods in one call. A companion module, `xnc_drought.pet`, computes potential evapotranspiration, the second input of SPEI, with five methods. A second, `xnc_drought.extremes`, fits extreme value distributions per cell (GEV to block extremes, generalised Pareto to peaks over threshold) and gives return levels for the upper or the lower tail.

It builds on [`xnc-tools`](https://github.com/artessen/xnc-tools), which handles reading, aggregation (including 10-day dekads), regridding and writing of NetCDF data.

## Contents

- [Why xnc-drought](#why-xnc-drought)
- [Provenance](#provenance)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Example notebooks](#example-notebooks)
- [The indices and their defaults](#the-indices-and-their-defaults)
- [How the computation works](#how-the-computation-works)
- [Workflows: one call or fit once, apply many times](#workflows-one-call-or-fit-once-apply-many-times)
- [Options in detail](#options-in-detail)
- [Outputs](#outputs)
- [Parallel computing and memory](#parallel-computing-and-memory)
- [Potential evapotranspiration: `xnc_drought.pet`](#potential-evapotranspiration-xnc_droughtpet)
- [Return levels: `xnc_drought.extremes`](#return-levels-xnc_droughtextremes)
- [Validation](#validation)
- [Performance](#performance)
- [Known limitations](#known-limitations)
- [Testing](#testing)
- [Citing](#citing)
- [Licence, third-party components and disclaimer](#licence-third-party-components-and-disclaimer)
- [Acknowledgements](#acknowledgements)
- [Contact](#contact)

## Why xnc-drought

Standardised indices are simple to define and expensive to compute on modern grids: a global 0.25° dekadal SPI fits one distribution for each of about one million cells and each of 36 dekads, for every accumulation period. `xnc-drought` is built for that scale:

- **Parallel by construction.** Fitting and standardisation run as dask graphs over spatial tiles, on a local pool of processes (`ncores=16`) or on a `dask.distributed` cluster, including SLURM through `dask-jobqueue`.
- **Bounded memory.** Spatial chunks are sized automatically to a target in megabytes, and the standardisation step streams over tiles, so a global multi-decade run does not need the whole parameter cube in memory.
- **Many accumulations in one pass.** `agg_period=[1, 3, 6, 12]` computes SPI-1 to SPI-12 from one read of the data.
- **Daily, dekadal and monthly data.** Inputs at a finer time step are aggregated on the fly (for example daily precipitation to monthly totals), and inputs already at the target step are used as they are.
- **Reusable parameters.** Fitted parameters and the probability of zero are written to a compact NetCDF file that later runs read instead of fitting again, which keeps a baseline fixed while new data arrive.
- **NetCDF in, NetCDF out.** Any CF-like NetCDF input (one file, many files or a glob pattern) and compressed, CF-compliant outputs with the fitting choices recorded as attributes.

## Provenance

`xnc-drought` was developed by Arthur Hrast Essenfelder, Scientific Project Officer at the European Commission's Joint Research Centre (JRC), Disaster Risk Management Unit, in the scientific work supporting the Copernicus Emergency Management Service (CEMS) European and Global Drought Observatories (EDO and GDO). It has been used to validate operational drought indicators of EDO and GDO.

This is a research tool. It is not the operational EDO/GDO production chain, and the official EDO/GDO products should be obtained from the observatories themselves.

## Installation

The package requires Python 3.10 or later.

```bash
pip install "git+https://github.com/artessen/xnc-drought.git"

# Optional extras: Anderson-Darling goodness of fit (scikit-gof) and SLURM clusters (dask-jobqueue)
pip install "xnc-drought[gof,slurm] @ git+https://github.com/artessen/xnc-drought.git"
```

`xnc-tools` is installed automatically. With conda, install the scientific stack from conda-forge first:

```bash
conda install -c conda-forge numpy scipy pandas xarray dask distributed netcdf4 h5netcdf lmoments3
pip install --no-deps "git+https://github.com/artessen/xnc-tools.git" "git+https://github.com/artessen/xnc-drought.git"
```

For development:

```bash
git clone https://github.com/artessen/xnc-drought.git
cd xnc-drought
pip install -e ".[test]"
pytest
```

## Quick start

```python
import xnc_drought as xd

if __name__ == "__main__":          # needed in scripts: workers are separate processes
    # SPI-1, SPI-3 and SPI-6 (1, 3 and 6 months) from dekadal precipitation, baseline 1991-2020.
    # On dekadal data agg_period counts dekads: 3 months = 9 dekads.
    spi1, spi3, spi6 = xd.spi(
        var="era5_tp_dekad_*.nc", var_name="tp",
        agg_period=[3, 9, 18], periodicity="dekadal",
        reference_period=[1991, 2020],
        bbox=[-25, 45, 34, 72],     # Europe, [lon1, lon2, lat1, lat2]
        centred="atlantic",        # ERA5 files are on 0..360: re-centre first
        ncores=16,
    )
    spi3["spi"].sel(time="2022-08-21").plot()
```

Each element of the returned tuple is an `xarray.Dataset` holding one accumulation period. Pass `out_file="spi.nc"` to write `spi_spi03.nc`, `spi_spi09.nc` and `spi_spi18.nc` instead (file names carry the accumulation in time steps).

SPEI takes the climatic water balance, precipitation minus PET, as its input:

```python
from xnc_tools import read_nc_xr

if __name__ == "__main__":
    p = read_nc_xr("tp_monthly.nc")["tp"]
    e = read_nc_xr("pet_monthly.nc")["pet"]
    wb = (p - e).rename("wb")
    spei3, spei12 = xd.spei(var=wb, var_name="wb", agg_period=[3, 12], periodicity="monthly",
                            reference_period=[1991, 2020], ncores=8)
```

## Example notebooks

Five notebooks in [`examples/`](examples) need no download (they also need `matplotlib`): the first four run on small synthetic fields, and the fifth on a bundled 1.1 MB ERA5 sample (see [`examples/data/README.md`](examples/data/README.md) for its source and CC-BY 4.0 licence). They are stored with their outputs, so they can be read on GitHub without running them.

| Notebook | Shows |
|---|---|
| [`01_spi_monthly.ipynb`](examples/01_spi_monthly.ipynb) | SPI-1, SPI-3 and SPI-12 in one call, checking the result is standard normal, an imposed dry event, writing to NetCDF |
| [`02_spei_dekadal.ipynb`](examples/02_spei_dekadal.ipynb) | Daily temperature to Hargreaves PET with `xnc_drought.pet`, the water balance on dekads, SPEI-1 and SPEI-3 (`agg_period=[3, 9]`), infinite values |
| [`03_reuse_parameters.ipynb`](examples/03_reuse_parameters.ipynb) | Fitting once with `fit_dist_params`, applying the parameter file, identity with the one-call route, standardising a new year |
| [`04_parallel_and_large_domains.ipynb`](examples/04_parallel_and_large_domains.ipynb) | `ncores` and schedulers, the `__main__` guard, latitude bands with `n_blocks`, resumable runs, a SLURM cluster |
| [`05_return_levels.ipynb`](examples/05_return_levels.ipynb) | ERA5 daily precipitation around Valencia: GEV on annual maxima with bootstrap intervals, threshold choice and POT/GPD, GEV against GPD, driest annual totals, how rare 29 October 2024 was in ERA5 and what such a statement must report |

## The indices and their defaults

All four wrappers call the same engine, `compute_standardized_indicator`, with defaults chosen for the variable. Every default can be overridden.

| Function | Input | Distribution | Fitting | Accumulation | Zeros |
|---|---|---|---|---|---|
| `spi` | precipitation | gamma (`'gam'`) | L-moments | running sum | values ≤ 0.01 are zeros; probability of zero mixed in; negatives set to 0 |
| `spei` | precipitation − PET | generalised logistic, i.e. log-logistic (`'glo'`) | L-moments | running sum | none (the water balance is continuous and can be negative) |
| `ssmi` | soil moisture (volumetric fraction, 0 to 1) | beta | maximum likelihood | running mean | values ≤ 0 are zeros; probability of zero mixed in |
| `sqi` | river discharge | gamma (`'gam'`) | L-moments | running sum | values ≤ 0.01 are zeros; probability of zero mixed in |
| `compute_standardized_indicator` | any | any supported (see below) | `'lmom'`, `'MLE'` or `'MM'` | any of `sum, mean, median, min, max, std, var, count` | configurable |

SPI follows McKee et al. (1993) and SPEI follows Vicente-Serrano et al. (2010). SPEI values depend on how PET was computed, so report the PET method with any SPEI result (see [`xnc_drought.pet`](#potential-evapotranspiration-xnc_droughtpet)).

**Distributions.** With `method='lmom'` (or `'lmom_ratios'`) the distribution names are those of the [`lmoments3`](https://github.com/OpenHydrology/lmoments3) package, for example `'gam'`, `'glo'`, `'gev'`, `'gpa'`, `'gno'`, `'pe3'`, `'kap'`, `'wak'`. With `method='MLE'` or `'MM'` they are `scipy.stats` names, for example `'gamma'` (fitted with the location fixed at 0), `'beta'` (location 0, scale 1), `'lognorm'`, `'fisk'`. `get_dist(name, method)` returns the distribution object and its parameter names.

## How the computation works

For each accumulation period $k$, grid cell and calendar position $c$ (month, dekad or day of year):

1. **Aggregate in time** if the input is finer than the requested periodicity (for example daily to monthly), keeping periods whose values are all missing as missing.
2. **Accumulate** over the last $k$ steps with `agg_fun`, a running sum for SPI and SPEI: $x_t^{(k)} = \sum_{i=0}^{k-1} x_{t-i}$.
3. **Estimate the probability of zero** $p_0$ (when `compute_pzero=True`) as the share of valid values at or below `min_value` in the reference period, at that calendar position.
4. **Fit** the distribution $F$ to the reference-period values at that calendar position, excluding the zeros when `remove_zeros_fit=True`. Cells with fewer than `min_obs_points` values (default 20) are left missing.
5. **Standardise** every value of the computation period with the mixed distribution and the inverse standard normal:

$$H(x) = p_0 + (1 - p_0)\,F(x), \qquad z = \Phi^{-1}\!\left(H(x)\right)$$

With $p_0 = 0$ this is $z = \Phi^{-1}(F(x))$. For the generalised logistic distribution the probability is set to 0 or 1 beyond the support bound implied by the shape parameter.

## Workflows: one call or fit once, apply many times

**One call.** Without `par_file`, the distribution is fitted on `reference_period` and applied to `computation_period` in the same call. The data of both periods are read, so the reference period can lie partly or wholly outside the computation period:

```python
# Index for 2021-2025 against the 1991-2020 baseline
out = xd.spi(var=files, var_name="tp", agg_period=[3], periodicity="dekadal",
             reference_period=[1991, 2020], computation_period=[2021, 2025], ncores=16)
```

**Fit once, apply many times.** `fit_dist_params` writes the parameters to a file, and later calls read it with `par_file` instead of fitting. This is how a fixed baseline is kept while new data arrive:

```python
xd.fit_dist_params(var=files, var_name="tp", distribution="gam", method="lmom",
                   reference_period=[1991, 2020], periodicity="dekadal", agg_period=[1, 3],
                   agg_fun="sum", no_negative_values=True, compute_pzero=True,
                   remove_zeros_fit=True, min_value=0.01,
                   par_file="spi_params_1991-2020.nc", ncores=16)

new = xd.spi(var="tp_2026.nc", var_name="tp", agg_period=[1, 3], periodicity="dekadal",
             par_file="spi_params_1991-2020.nc", ncores=16)
```

Pass the same zero-handling options to `fit_dist_params` as the wrapper uses. Both workflows give identical results (this is tested). The parameter file holds `pzero` and one variable per distribution parameter (for gamma `a`, `loc`, `scale`) on dimensions `(time, lat, lon, agg_period)`, where `time` is the calendar position, plus the reference period, distribution and method as attributes.

## Options in detail

| Argument | Meaning |
|---|---|
| `var`, `var_name` | Path, list of paths, glob pattern, `DataArray` or `Dataset`, and the variable name (required for files and `Dataset`s). |
| `periodicity` | `'monthly'`, `'dekadal'` or `'daily'`: the time step at which calendar positions are defined. Inferred from the time axis when omitted. |
| `agg_period` | List of accumulation lengths **in time steps of `periodicity`**: months for monthly data, dekads for dekadal data, days for daily data. A 3-month SPI is `agg_period=[3]` on monthly data and `agg_period=[9]` on dekadal data, which is how EDO and GDO define their dekadal SPI-3. |
| `agg_fun` | Reduction over the accumulation window and for aggregating finer inputs (`'sum'` for SPI/SPEI/SQI, `'mean'` for SSMI). |
| `reference_period`, `computation_period` | `[first_year, last_year]` of the baseline and of the output. Both default to the whole record. |
| `distribution`, `method` | See [The indices and their defaults](#the-indices-and-their-defaults). |
| `compute_pzero`, `remove_zeros_fit`, `min_value` | Probability-of-zero mixing, exclusion of zeros from the fit, and the threshold at or below which a value counts as zero. |
| `pzero_method` | Probability given to zero totals: `'empirical'` (default, as EDO and GDO) or `'centre_of_mass'` (see [below](#zero-totals)). |
| `no_negative_values` | Sets negative values to 0 before anything else (missing values stay missing). |
| `min_obs_points` | Minimum number of fitted values per cell and calendar position (default 20). |
| `bound_extremes` | Clips the index to $[-b, b]$; `False` (default) leaves it unbounded (see below). |
| `goodness_of_fit` | Adds Kolmogorov-Smirnov statistics and p-values to the parameters, and Anderson-Darling ones when `skgof` is installed (the `gof` extra). The extra installs a maintained fork of scikit-gof, because the PyPI release 0.1.3 no longer imports with current SciPy. Without it the Anderson-Darling columns are missing values. |
| `bbox` | `[lon1, lon2, lat1, lat2]` subset, read lazily. |
| `centred` (or `centered`) | `'atlantic'` (-180 to 180) or `'pacific'` (0 to 360): re-centres the longitudes before `bbox` is applied, so that, for example, Europe can be selected from 0 to 360 ERA5 files with `bbox=[-25, 45, 34, 72], centred='atlantic'`. Outputs and parameter files use the re-centred convention. |
| `par_file`, `out_file`, `overwrite` | Parameter file to read (engine) or write (`fit_dist_params`), output file stem, and whether existing files may be replaced (default `False`: `FileExistsError`). |
| `ncores`, `scheduler`, `chunks`, `target_chunk_mb`, `max_memory_gb`, `n_blocks` | See [Parallel computing and memory](#parallel-computing-and-memory). |
| `return_params` | Also return the fitted parameters and probability of zero. |
| `author`, `contact` | Optional global attributes of the outputs. |

**Infinite values.** When $H(x)$ is exactly 0 or 1 the index is $-\infty$ or $+\infty$. This happens, for example, for a month with zero precipitation at a calendar position whose reference period had no zeros ($p_0 = 0$, $F(0) = 0$), or for SPEI values beyond the bound of the fitted log-logistic distribution. These cases are rare and usually outside the reference period, but they are real outcomes of the method and are kept by default. Pass `bound_extremes=b` to clip the index to $[-b, b]$ when downstream tools need finite values, and report the bound used.

<a id="zero-totals"></a>**Zero totals.** With the default `pzero_method='empirical'`, a total at or below `min_value` gets the probability $p_0$, the upper edge of the zero class, which places zeros at the wettest end of what they could represent and gives $-\infty$ where the reference period has no zero. `pzero_method='centre_of_mass'` gives them instead

$$H_0 = \min\!\left(\frac{n_0 + 1}{2\,(n + 1)},\; H(\texttt{min\_value})\right)$$

with $n_0$ zeros among the $n$ valid reference values of that calendar position. The first term is the centre of probability mass of the zero totals with Weibull plotting positions, proposed by Stagge et al. (2015) and implemented in the R package `SCI` (option `p0.center.mass`). The second is an addition of this package and only acts where $n_0 = 0$: it stops a zero from ranking above a small non-zero total. Non-zero totals keep exactly their default values, as Stagge et al. (2015) state for their method (`SCI` uses $p_0 = n_0/(n+1)$ for them instead). On ERA5 over the western Mediterranean (SPI over 3 and 9 dekads, reference 1991-2020, computed for 1940-2025), it removes all 6,426 $-\infty$ values, changes only zero totals (0.79 % and 0.02 % of the values), and where $p_0 \geq 0.1$ brings the share of 3-dekad SPI values below -1 from 3.2 % to 14.5 % (15.9 % expected for a standard normal): see `validation/compare_pzero_methods.py` and its log. Four points matter when using it:

- Every zero total changes, so the result is not comparable with EDO/GDO products or with an index computed with the default.
- Where the reference has no zero, values below about -3 extrapolate the tail of the fitted distribution: read them as "below -3", not as a rarity estimate. Stagge et al. (2015) recommend bounding the index to between -3 and 3 for a 30-year reference (`bound_extremes=3`).
- With `min_value=0` (the SSMI default) and a distribution that starts at 0, $H(0) = 0$ where $n_0 = 0$, so those zeros remain $-\infty$. Use a positive `min_value` or `bound_extremes`.
- Positions with fewer than `min_obs_points` non-zero values stay missing, so very arid cells still need a mask.

**Missing values** stay missing at every step: a missing input value gives a missing index, and the probability of zero is computed over valid values only.

## Outputs

Without `out_file`, the functions return a tuple of `xarray.Dataset`s, one per accumulation period, each with one variable (`spi`, `spei`, `ssmi`, `sqi` or `indicator_varname`) on `(time, lat, lon)`. With `out_file="path/name.nc"`, each period is written to `path/name_<varname><kk>.nc`, e.g. `spi_spi03.nc`, through `xnc_tools.write_nc_xr`: zlib level 5, `float32`, CF coordinate attributes, the time axis in seconds since 1970-01-01, and a history line. Global attributes record `frequency`, `reference_period`, `agg_prd`, `distribution`, `method` and `source` (`xnc-drought <version>`), plus `author` and `contact` when given.

## Parallel computing and memory

```python
out = xd.spi(..., ncores=16)                 # local pool of 16 processes
```

- **`ncores`** sets the number of worker processes of the local dask scheduler (default 1). Processes, not threads, are used because the fitting code holds Python's global interpreter lock.
- **Scripts need a `__main__` guard.** Worker processes are started with `spawn` and re-import the calling script, so put the computation under `if __name__ == "__main__":`. In Jupyter, set `multiprocessing.set_start_method("spawn", force=True)` at the top of the notebook before other imports.
- **`scheduler='auto'`** (default) uses an active `dask.distributed.Client` if there is one and the local pool otherwise. `'distributed'` requires a client, `'local'` forces the local pool.
- **Clusters.** `get_dask_client(cluster_type="slurm", cores=16, memory="64GB", walltime="02:00:00", n_jobs=4)` starts a SLURM cluster through `dask-jobqueue` and registers its client, after which the functions use it automatically.
- **Memory and large domains.** The input of the computation window is held in memory while it is processed, and peak memory (driver and workers together) is about 12 times its size: a global 0.25° dekadal record for 1991-2025 (5.2 GB in `float32`) would need about 65 GB in one piece. Pass `max_memory_gb` to stay within a budget: the domain is then split into latitude bands processed one after the other, with the number of bands chosen from the estimated peak (13 times the input of a band). `n_blocks` sets the number of bands directly. Results are identical to a single-piece run, since cells are independent (this is tested).

```python
xd.spi(var=files, var_name="tp", periodicity="dekadal", agg_period=[1, 3],
       reference_period=[1991, 2020], centred="atlantic",
       ncores=8, max_memory_gb=30, out_file="/data/era5_spi_dekad.nc")
```

  With `out_file`, each band is written to `<out_file stem>_blocks/` with a completion marker, and the bands are merged into the final files at the end, after which the block folder is removed. If a long run is interrupted, calling it again with the same arguments skips the finished bands. Without `out_file`, bands are joined in memory, so the results themselves must fit. `fit_dist_params` accepts the same arguments. Within each band, work is split into spatial tiles sized by `target_chunk_mb` (default 1024 MB) and into at least twice as many tiles as workers, or set explicitly with `chunks={"lat": ..., "lon": ...}`.

## Potential evapotranspiration: `xnc_drought.pet`

```python
from xnc_drought import pet

e = pet.ETo(method="penman_monteith", tn=tn, tx=tx, rs=rs, u2=u2, ea=ea, z=elevation)
e = pet.ETo(method="hargreaves", tm=tm, tn=tn, tx=tx, ch="short")
```

| Method | Function | Inputs | Time step | Reference |
|---|---|---|---|---|
| `'penman_monteith'` | `ETo_penman_monteith` | `tn`, `tx`, `rs`, `u2`, `ea`, `z` (`tm` optional); `reference='grass'` (FAO-56) or `'alfalfa'` | daily | Allen et al. (1998) |
| `'priestley_taylor'` | `ETo_priestley_taylor` | `tn`, `tx`, `rs`, `ea`, `z`; coefficient `alpha_pt` | daily | Priestley-Taylor, with coefficients from Aschonitis et al. (2017) |
| `'hargreaves'` | `ETo_hargreaves` | `tm`, `tn`, `tx`; coefficient `ch` | daily | Hargreaves and Samani (1985) |
| `'oudin'` | `ETo_oudin` | `tm` | daily | Oudin et al. (2005) |
| `'thornthwaite'` | `ETo_thornthwaite` | `tm` | monthly | Thornthwaite (1948) |

Inputs are `xarray.DataArray`s on `(time, lat, lon)`, temperatures in °C, radiation in MJ m⁻² day⁻¹, wind in m s⁻¹, vapour pressure in kPa and elevation in m. Extraterrestrial radiation is computed from the latitude and the day of year (`Ra`). Helpers convert wind speed to 2 m (`uz_to_u2`) and dewpoint or relative humidity to actual vapour pressure (`td_to_ea`, `rh_to_ea`). Outputs are in mm day⁻¹ (mm month⁻¹ for Thornthwaite).

**Calibrated coefficients.** `ch="short"`/`"tall"` (Hargreaves) and `alpha_pt="short"`/`"tall"` (Priestley-Taylor) use the global 0.5° coefficient grids of Aschonitis et al. (2017), calibrated against the ASCE-standardised Penman-Monteith method for a grass (`short`) or alfalfa (`tall`) reference crop and bundled with the package (see [NOTICE.md](NOTICE.md)). `coef_map` aligns them to the data grid by nearest neighbour after padding coastal cells. Use the `short` grids for anything that must line up with grass-reference PET. The coefficients are annual values fitted on 1950-2000 monthly climatologies under a stationary climate, so applying them to daily data or later years extends them beyond their calibration.

## Return levels: `xnc_drought.extremes`

`xnc_drought.extremes` estimates how rare a value is, per grid cell, by extreme value analysis. Standardised indices do not do this: an SPI of -2 is a property of the normal transform of the whole distribution, not an estimate of how often such a drought occurs, so a return period needs a fit to the extremes of the quantity of interest. Two sampling schemes are available, both dask-parallel over space and fitted by L-moments (default, vectorised over cells) or maximum likelihood (scipy, one optimisation per cell):

| Scheme | Functions | Distribution |
|---|---|---|
| Block extremes (annual or monthly maximum, minimum, total or mean) | `block_extremes`, `fit_gev`, `gev_return_levels` | Generalised extreme value (GEV) |
| Peaks over threshold, with runs declustering | `decluster`, `fit_gpd`, `gpd_return_levels`, `threshold_stability` | Generalised Pareto (GPD), with the cluster rate per year |

`return_levels` chains either scheme from a NetCDF file or an xarray object to a NetCDF output, with optional bootstrap intervals for the return levels and the shape parameter:

```python
import xnc_drought.extremes as xe

if __name__ == "__main__":
    # 10- to 100-year daily precipitation maxima by GEV on annual maxima, with 90 % intervals
    rl = xe.return_levels("pr_daily_*.nc", var_name="pr", return_periods=[10, 20, 50, 100],
                          approach="gev", n_boot=200, bounds=[0, None], ncores=8,
                          out_file="pr_return_levels.nc")

    # Dry side: annual precipitation totals undercut once in 10, 20 and 50 years
    dry = xe.return_levels("pr_daily_*.nc", var_name="pr", return_periods=[10, 20, 50],
                           approach="gev", tail="lower", block_fun="sum", bounds=[0, None], ncores=8)

    # Peaks over the per-cell 99th percentile, clusters closed after 3 dry days
    pot = xe.return_levels("pr_daily_*.nc", var_name="pr", return_periods=[10, 50],
                           approach="gpd", threshold="q0.99", run_length=3, ncores=8)
```

Conventions and choices to report with any result:

- `shape` is xi: positive means a heavy, unbounded upper tail and negative a bounded one. Hosking's k (R `lmom`, `lmoments3`) is -xi.
- `tail="lower"` works on the negated series: block minima are fitted as the GEV of -x, and POT excesses are deficits below the threshold. Return levels come back in the units of the data, so the lower-tail 50-year level is the value undercut on average once in 50 years.
- Blocks shorter than a complete block (a partial first or last year) and cells with less than `min_coverage` (default 0.9) valid steps in a block are dropped. `months` and `year_start` select seasonal blocks or water years (for example `months=[12, 1, 2], year_start=12` for winters, `year_start=10` for a water year starting in October).
- The POT threshold is a number, a grid, or `"q<p>"` for a per-cell quantile of the series. `threshold_stability` returns the shape, the modified scale and the mean excess over candidate thresholds: choose the lowest threshold above which the first two are stable.
- The output records the number of extremes `n`, the fit `status` (0 fitted, 1 too few values, 2 constant sample, 3 fit failed), the record length (`years`, POT) and the cluster `rate`, and with `bounds` a `clamped` flag where a return level was cut to the physical range.
- Large domains: `max_memory_gb` (or `n_blocks`) processes the domain in latitude bands one after the other, which matters mostly for `approach="gpd"`, where the whole series of a band is held in memory as float32. Bands are planned at about 10 times their input as float32 (measured 7.4 times for POT on ERA5 with 200 bootstrap replicates): European daily precipitation for 1981-2020 (2.5 GB) with `max_memory_gb=10` ran in 3 bands under a hard 13 GB limit. Each band re-reads its part of the files, which costs read time. Results equal a single-piece run, and with `out_file` an interrupted run resumes from per-band files. `centred` and `bbox` select the domain as in the index functions.
- The bootstrap is reproducible: with the same `seed`, the intervals do not depend on `ncores`, the chunking or the latitude bands.
- Without a covariate the fits are stationary and assume independent, identically distributed extremes. Seasonality inside a POT series, trends and persistent dependence break these assumptions. Return levels far beyond the record length are extrapolations driven by the shape parameter: report the record length, scheme, method and the shape with its interval alongside them.

**Non-stationary fits.** With a covariate, the GEV location and/or log-scale (`trend=("location", "scale")`), or the GPD log-scale, vary linearly with it and are fitted by maximum likelihood with a constant shape. The covariate is `"year"` or a DataArray with a `time` dimension: a global series such as CO2 concentration or a climate index, or a per-cell field, matched to the blocks or days directly or by calendar year. For POT, a `"q<p>"` threshold follows the covariate by per-cell linear quantile regression (`threshold_trend=True`, default), so that the exceedance rate, held constant in the model, stays close to 1 - p. Every fit is compared with the stationary maximum-likelihood fit on the same sample: the output holds `aic`, `aic_stationary`, `bic`, `bic_stationary` and `lr_pvalue`, and the effective return levels (the level with exceedance probability 1/T in a year with covariate value c) come on a `covariate` dimension for the values in `at`:

```python
ns = xe.return_levels("pr_daily_*.nc", var_name="pr", return_periods=[20, 100], approach="gev",
                      covariate="year", trend=("location",), at=[1960, 2020], bounds=[0, None], ncores=8)
better = ns.aic < ns.aic_stationary  # report both criteria, not only the preferred model
```

Choose the stationary model unless the comparison favours the trend, and prefer a physical covariate to a bare time trend: a fitted slope in time explains nothing and should not be extrapolated beyond the record. With `fit_gev_ns`, `fit_gpd_ns`, `gev_return_levels_ns` and `gpd_return_levels_ns` the steps can be run separately. Bootstrap intervals are not available for non-stationary fits. The fits match the R package `extRemes` (`fevd` with `location.fun`, `scale.fun` and `use.phi = TRUE`) on test series to 2e-3, at an equal or better likelihood. On ERA5 daily precipitation over Europe (0-70E, 34-72N, 42,993 grid cells, 1950-2024) with a linear trend in the year, AIC preferred the trend in 28 % of the cells for the GEV (location trend) and 18 % for POT (q0.99, run length 3, scale trend and quantile-regression threshold), and the likelihood-ratio test rejected the stationary model at 5 % in 13 % and 7 % of the cells, close to the 5 % expected without any trend for POT. The median 20-year level changed by +2.6 % (GEV) and +5.6 % (POT) between 1960 and 2020, and the two schemes agreed on the 2020 level (r = 0.98). The GEV run took 34 min and POT 45 min on 8 cores; POT with a covariate peaked at about 16 times the band input, so `max_memory_gb` uses a larger factor for covariate runs.

The L-moment estimators and quantiles match Hosking's R package `lmom` (`pelgev`, `quagev`, `pelgpa` with `bound = 0`, `quagpa`) to 1e-4 for the GEV, where `lmom` uses a rational approximation for the shape, and to machine precision for the GPD. The test suite runs this comparison when R and `lmom` are installed.

## Validation

**Against the reference L-moments implementation.** SPI (gamma with probability of zero) and SPEI (generalised logistic) for 1, 3, 6 and 12-month accumulations were compared with an independent implementation written with J. R. M. Hosking's R package `lmom`, on synthetic monthly fields with a 1981-2010 baseline. Where both produce a value, they agree to within about $10^{-6}$ in $z$ for $|z| < 3.5$, and to within $10^{-2}$ beyond, where single-precision parameter storage limits the far tails. They return non-finite values in exactly the same cells. The comparison runs as part of the test suite when R and `lmom` are available.

**Against xclim.** A monthly SPI-3 over Europe agrees with `xclim` to a mean absolute difference of 0.0005 (r = 0.9994, 99.96 % in the same class), with the remaining differences explained by the definition of zero (see [Performance](#performance)).

**Against FAO-56.** `ETo_penman_monteith` reproduces Example 18 of FAO Irrigation and Drainage Paper 56 (Allen et al., 1998; Uccle, Brussels, 6 July): 3.88 mm day⁻¹.

**Against the operational GDO product.** The Global Drought Observatory's dekadal SPI-3 from ERA5 (`spa03`, version 2.0.0) was recomputed with `xnc-drought` from GDO's own dekadal ERA5 precipitation (`prera`, version 2.0.0), following the method of the EDO/GDO SPI factsheet: gamma distribution fitted by L-moments to non-zero 3-month (9-dekad) totals, probability of zero below 0.01 mm, at least 10 non-zero values, baseline 1991-2020 (`agg_period=[9]`, `min_obs_points=10`). The two were compared for every dekad of 2021-2025 (180 dekads, 186 million cell-dekads with values in both):

| Measure | Value |
|---|---|
| Correlation | 0.9988 |
| Mean difference (bias) | −0.0001 |
| Mean absolute difference | 0.013 |
| Cell-dekads within 0.01 / within 0.1 | 77.5 % / 97.5 % |
| 99th percentile of the absolute difference | 0.21 |
| Same SPI class (7 classes at ±1, ±1.5, ±2) | 98.9 % (97.3 % of GDO drought cells, SPI ≤ −1) |

![Mean absolute difference between xnc-drought and GDO spa03](docs/validation_gdo_spa03_mad.png)

The residual differences have no bias and no large-scale pattern. They are slightly larger in the tropics and in dry regions, which is consistent with a small difference in how the 3-month totals are accumulated or pre-processed operationally, a detail the factsheet does not specify. Two further differences are known: GDO reports large finite values where the cumulative probability reaches 0 or 1 (down to −12.6 and up to 8.2 in this period), where `xnc-drought` returns ±∞ by default (0.004 % of cell-dekads here); and about 0.04 % of cell-dekads have a value in only one of the two products, mostly in dry regions near the minimum-sample threshold.

GDO data acknowledgement, as required by the products: European Drought Observatory, https://drought.emergency.copernicus.eu (C) European Commission - JRC, 2012 - 2026; Cammalleri, C., Barbosa, P. and Vogt, J. V. (2020), Evaluating simulated daily discharge for operational hydrological drought monitoring in the Global Drought Observatory (GDO), Hydrological Sciences Journal 65:8, 1316-1325. The comparison scripts are in `validation/`.

## Performance

Measured on a desktop workstation (AMD Ryzen 7 5700X, 8 cores / 16 threads, 64 GB RAM), reading ERA5 dekadal precipitation (0.25°, one NetCDF file per year) from a hard disk, with a 1991-2020 baseline and the index computed for 1991-2025. Timings were measured on 2026-12-17 with numpy 2.2.6, xarray 2025.3.1 and `bottleneck` 1.6.0 installed.

**Scaling** (dekadal SPI over a 3-dekad accumulation, 0-70°E × 34-72°N, 280 × 152 cells, 1,260 dekads):

| Processes (`ncores`) | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Wall time (s) | 104 | 63 | 41 | 32 | 32 |
| Speed-up | 1.0 | 1.7 | 2.5 | 3.2 | 3.3 |

![Wall time and speed-up against the number of worker processes](docs/scaling.png)

The distribution fitting itself scales about 5.5 times on 8 physical cores. The rest of the time goes to reading the input files (serial, about 10 s here) and to the standardisation step. Use as many processes as physical cores: hyper-threads add nothing.

**With and without bottleneck.** When `bottleneck` is installed, xarray uses it for rolling sums and some reductions. Rolling accumulations are computed in float64, so the indices are identical with and without it, and the run time is the same within noise (8 processes: 32 s with `bottleneck`, 33 s without).

**Global** (dekadal SPI over 1- and 3-dekad accumulations, 1,440 × 721 cells, 1,260 dekads, about 5.2 GB of input): 52 minutes with `ncores=8` and `max_memory_gb=30`, which processed the globe in 3 latitude bands with a measured peak of 21.9 GB, including writing the two global output files.

Peak memory (all processes) is about 12 times the input of the computation window. Size `max_memory_gb` from the memory you can spare, and measure a small domain first on a new machine.

**Against xclim.** The same monthly SPI-3 (gamma by L-moments, baseline 1991-2020, 1991-2025) was computed with `xnc-drought` and with [`xclim`](https://github.com/Ouranosinc/xclim) 0.62.0 (`standardized_precipitation_index`, `method="PWM"` with the `lmoments3` gamma distribution) from the same in-memory input: ERA5 monthly totals, 0-70°E × 34-72°N, 281 × 153 cells, 420 months (72 MB). The time to read the input is excluded, and xclim was given the same chunking (whole time axis, at least twice as many spatial tiles as workers) on dask's processes scheduler:

| | 1 process | 8 processes |
|---|---|---|
| `xnc-drought` | 31 s | 9 s |
| `xclim` | 36 s | 20 s |

With 8 processes `xnc-drought` is about twice as fast. The two agree closely: over 18 million cell-months finite in both, r = 0.9994, mean absolute difference 0.0005, 99.93 % within 0.1 and 99.96 % in the same SPI class. The few larger differences sit in 1,307 dry cells and come from the definition of zero: `xnc-drought` counts totals below `min_value=0.01` mm as zero, as EDO and GDO do, while xclim counts only exact zeros. `xnc-drought` also leaves a cell missing for a calendar position with fewer than `min_obs_points` non-zero values, where xclim fits regardless. The script is [`benchmarks/compare_xclim.py`](benchmarks/compare_xclim.py) (xclim in a separate environment) and the raw output, including the same runs without `bottleneck` (within 1 s of these), is in `benchmarks/compare_xclim_results.log`.

The same comparison for monthly SPEI-3 (generalised logistic by L-moments in both packages, climatic water balance from ERA5 with Hargreaves PET, same domain, periods and chunking, measured on 2026-12-21):

| | 1 process | 8 processes (mean of 3 runs) |
|---|---|---|
| `xnc-drought` | 28 s | 8.4 s |
| `xclim` | 31 s | 14.6 s |

With 8 processes `xnc-drought` is about 1.7 times as fast, and on one process about 10 % faster. The results are practically identical: over 18 million cell-months finite in both, r = 1.00000 and the largest absolute difference is 0.003. They differ in the far tail, where the fitted CDF reaches 0 or 1 (about 2,600 values, 0.015 %): `xnc-drought` returns an infinity, while xclim returns a missing value or clips to ±8.21. The script is [`benchmarks/compare_xclim_spei.py`](benchmarks/compare_xclim_spei.py) and the raw output is in `benchmarks/compare_xclim_spei_results.log`.

## Known limitations

- Regular latitude/longitude grids only (inherited from `xnc-tools`).
- Distribution fitting needs at least `min_obs_points` values per cell and calendar position: short records or very dry calendar positions (many zeros) are left missing.
- With `compute_pzero=True`, a long-accumulation SPI in very dry regions is dominated by the probability of zero, and the index cannot go below $\Phi^{-1}(p_0)$ at zero precipitation (about $\Phi^{-1}(p_0/2)$ with `pzero_method='centre_of_mass'`).
- The bundled PET coefficient grids are annual and calibrated on 1950-2000 climatologies (see above).

## Testing

```bash
pip install -e ".[test]"
pytest
```

The tests check that SPI and SPEI are standard normal over the reference period, the probability-of-zero mapping, that missing values stay missing, identical results for one-call and two-step workflows, serial and parallel runs, file and in-memory inputs, daily input aggregated to monthly, dekadal inputs, reference periods outside the computation period, cftime calendars, gamma by maximum likelihood, SSMI with the beta distribution, `min_obs_points`, `bound_extremes` and infinite values, goodness-of-fit statistics, output files and metadata, overwrite protection and input validation. The R `lmom` comparison runs when `Rscript` and `lmom` are installed, and the PET tests include FAO-56 Example 18.

## Citing

Please cite the software with its Zenodo DOI (metadata also in [`CITATION.cff`](CITATION.cff); GitHub shows a "Cite this repository" button), together with the method papers of the indices you use: McKee et al. (1993) for SPI and Vicente-Serrano et al. (2010) for SPEI, Aschonitis et al. (2017) when the bundled PET coefficients are used, and Hosking (1990) and Hosking and Wallis (1987) for the L-moment return levels.

The concept DOI [10.5281/zenodo.25194879](https://doi.org/10.5281/zenodo.25194879) always resolves to the latest version. To cite the exact version you used, take its own DOI from the Zenodo record (version 1.0.0: [10.5281/zenodo.25194880](https://doi.org/10.5281/zenodo.25194880)).

Hrast Essenfelder, A. (2026). xnc-drought: fast, multi-core standardised drought indices and extreme value analysis for gridded data. Zenodo. https://doi.org/10.5281/zenodo.25194879

```bibtex
@software{hrastessenfelder_xncdrought,
  author    = {Hrast Essenfelder, Arthur},
  title     = {{xnc-drought: fast, multi-core standardised drought indices and extreme value analysis for gridded data}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25194879},
  url       = {https://doi.org/10.5281/zenodo.25194879}
}
```

### References

- Allen, R. G., Pereira, L. S., Raes, D. and Smith, M. (1998). Crop evapotranspiration: guidelines for computing crop water requirements. FAO Irrigation and Drainage Paper 56. FAO, Rome.
- Aschonitis, V. G., et al. (2017). High-resolution global grids of revised Priestley-Taylor and Hargreaves-Samani coefficients for assessing ASCE-standardized reference crop evapotranspiration and solar radiation. *Earth System Science Data*, 9, 615-638. https://doi.org/10.5194/essd-9-615-2017
- Hargreaves, G. H. and Samani, Z. A. (1985). Reference crop evapotranspiration from temperature. *Applied Engineering in Agriculture*, 1(2), 96-99. https://doi.org/10.13031/2013.26773
- Hosking, J. R. M. (1990). L-moments: analysis and estimation of distributions using linear combinations of order statistics. *Journal of the Royal Statistical Society Series B*, 52(1), 105-124. https://doi.org/10.1111/j.2517-6161.1990.tb01775.x
- Hosking, J. R. M. and Wallis, J. R. (1987). Parameter and quantile estimation for the generalized Pareto distribution. *Technometrics*, 29(3), 339-349. https://doi.org/10.1080/00401706.1987.10488243
- Hosking, J. R. M., Wallis, J. R. and Wood, E. F. (1985). Estimation of the generalized extreme-value distribution by the method of probability-weighted moments. *Technometrics*, 27(3), 251-261. https://doi.org/10.2307/1269706
- McKee, T. B., Doesken, N. J. and Kleist, J. (1993). The relationship of drought frequency and duration to time scales. In *Proceedings of the 8th Conference on Applied Climatology*, Anaheim, CA, American Meteorological Society, 179-184.
- Oudin, L., et al. (2005). Which potential evapotranspiration input for a lumped rainfall-runoff model? Part 2: Towards a simple and efficient potential evapotranspiration model for rainfall-runoff modelling. *Journal of Hydrology*, 303, 290-306. https://doi.org/10.1016/j.jhydrol.2004.08.026
- Stagge, J. H., Tallaksen, L. M., Gudmundsson, L., Van Loon, A. F. and Stahl, K. (2015). Candidate distributions for climatological drought indices (SPI and SPEI). *International Journal of Climatology*, 35(13), 4027-4040. https://doi.org/10.1002/joc.4267
- Thornthwaite, C. W. (1948). An approach toward a rational classification of climate. *Geographical Review*, 38(1), 55-94. https://doi.org/10.2307/210739
- Vicente-Serrano, S. M., Beguería, S. and López-Moreno, J. I. (2010). A multiscalar drought index sensitive to global warming: the standardized precipitation evapotranspiration index. *Journal of Climate*, 23(7), 1696-1718. https://doi.org/10.1175/2009JCLI2909.1

## Licence, third-party components and disclaimer

The code is released under the [European Union Public Licence v. 1.2](LICENSE) (EUPL-1.2). The bundled PET coefficient grids of Aschonitis et al. (2017) are distributed under CC-BY-3.0, the ERA5 example sample in `examples/data/` under CC-BY-4.0, and the `lmoments3` dependency is distributed under the GNU General Public License (see [NOTICE.md](NOTICE.md)).

The software is provided "as is", without warranty of any kind. Views expressed in this repository are those of the author and do not necessarily reflect the official position of the European Commission.

## Acknowledgements

The development of `xnc-drought` was assisted by Claude (Anthropic), see [`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md).

## Contact

Arthur Hrast Essenfelder, European Commission, Joint Research Centre (JRC), Disaster Risk Management Unit. E-mail: arthur.hrast-essenfelder@ec.europa.eu or arthur.essenfelder@gmail.com.

Bug reports and feature requests are welcome as [GitHub issues](https://github.com/artessen/xnc-drought/issues).
