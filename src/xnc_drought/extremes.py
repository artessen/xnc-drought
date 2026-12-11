"""Extreme value analysis of gridded time series: block extremes, GEV and GPD fits, return levels.

Two sampling schemes are offered, fitted per cell and dask-parallel over space:

* **Block maxima (or minima)** with the generalised extreme value (GEV) distribution:
  :func:`block_extremes` builds one value per block (calendar or shifted year, or month),
  :func:`fit_gev` fits it and :func:`gev_return_levels` inverts the fit.
* **Peaks over threshold** with the generalised Pareto distribution (GPD): :func:`decluster`
  keeps one peak per cluster of exceedances (runs declustering), :func:`fit_gpd` fits the
  excesses and the cluster rate, and :func:`gpd_return_levels` inverts the fit.

:func:`return_levels` chains either scheme from a NetCDF file or an xarray object to a NetCDF
output, with optional bootstrap confidence intervals, and :func:`threshold_stability` gives
the parameter-stability diagnostics used to choose a POT threshold.

Conventions
-----------
* ``shape`` is xi: positive means a heavy, unbounded upper tail, negative a bounded one, and
  0 the Gumbel (GEV) or exponential (GPD) limit. Hosking's ``k`` (used by the R package lmom
  and by ``lmoments3``) is ``-xi``; scipy's ``genextreme`` uses ``c = -xi`` and its
  ``genpareto`` ``c = xi``.
* ``tail='lower'`` analyses low extremes (droughts, minima) by working on the negated series:
  block minima are fitted as the GEV of ``-x``, and POT excesses are deficits ``u - x`` below
  the threshold ``u``. Return levels are always given back in the units of ``x``, so a lower-
  tail return level for T = 100 is the value undercut on average once in 100 years.
* The fits are stationary and assume independent, identically distributed extremes. Return
  levels far beyond the record are extrapolations governed mainly by the shape parameter:
  report the record length, sampling scheme, method and shape (with its interval) with them.

Status codes (``status`` variable): 0 fitted, 1 too few values, 2 constant sample, 3 fit
failed or sample L-moments outside the valid range of the distribution.
"""
import gc
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from scipy.special import gamma as _gamma_fn

from xnc_tools import write_nc_xr

_LN2 = np.log(2.0)
_LN3 = np.log(3.0)
_EULER = 0.5772156649015329
_VALID_TAILS = ("upper", "lower")
_VALID_METHODS = ("lmom", "mle")


# --------------------------------------------------------------------------------
# Numerical kernels (numpy, sample along the last axis, NaN = missing)
# --------------------------------------------------------------------------------
def _sample_lmoments(x):
    """
    Unbiased sample L-moments l1, l2 and the ratio t3 along the last axis, ignoring NaN.

    :param x: numpy array (..., n); non-finite values are treated as missing
    :return: tuple (l1, l2, t3, n) of arrays of shape (...)
    """
    x = np.where(np.isfinite(x), x, np.nan)
    xs = np.sort(x, axis=-1)
    n = np.isfinite(xs).sum(axis=-1)
    j = np.arange(xs.shape[-1], dtype=float)
    nf = n.astype(float)[..., None]
    xz = np.where(j < nf, xs, 0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        b0 = xz.sum(axis=-1) / nf[..., 0]
        b1 = (xz * j / (nf - 1.0)).sum(axis=-1) / nf[..., 0]
        b2 = (xz * j * (j - 1.0) / ((nf - 1.0) * (nf - 2.0))).sum(axis=-1) / nf[..., 0]
        l1 = b0
        l2 = 2.0 * b1 - b0
        l3 = 6.0 * b2 - 6.0 * b1 + b0
        t3 = l3 / l2
    return l1, l2, t3, n


def _gev_k_from_t3(t3, n_iter=30):
    """
    Hosking's GEV shape k (= -xi) from the L-skewness t3, solving
    t3 = 2 (1 - 3^-k) / (1 - 2^-k) - 3 by Newton-Raphson from the Hosking et al. (1985)
    quadratic approximation.

    :param t3: numpy array of L-skewness values
    :param n_iter: integer, Newton-Raphson iterations
    :return: numpy array of k (NaN where t3 is outside (-1, 1) or no solution was found)
    """
    t3 = np.asarray(t3, dtype=float)
    c = 2.0 / (3.0 + t3) - _LN2 / _LN3
    k = 7.8590 * c + 2.9554 * c ** 2
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        for _ in range(n_iter):
            k = np.where(np.abs(k) < 1e-7, 1e-7, k)
            a = 2.0 ** (-k)
            b = 3.0 ** (-k)
            g = 2.0 * (1.0 - b) / (1.0 - a) - 3.0
            dg = 2.0 * (_LN3 * b * (1.0 - a) - _LN2 * a * (1.0 - b)) / (1.0 - a) ** 2
            k = np.clip(k - (g - t3) / dg, -0.999999, 50.0)
        a = 2.0 ** (-k)
        b = 3.0 ** (-k)
        resid = 2.0 * (1.0 - b) / (1.0 - a) - 3.0 - t3
    ok = np.isfinite(k) & (np.abs(t3) < 1.0) & (np.abs(resid) < 1e-8) & (k > -0.999999)
    return np.where(ok, k, np.nan)


def _gev_lmom_params(l1, l2, t3):
    """
    GEV location, scale and xi from sample L-moments (Hosking, 1990).

    :return: tuple (loc, scale, xi) of arrays; NaN where the L-moments are invalid
    """
    k = _gev_k_from_t3(t3)
    small = np.abs(k) < 1e-6
    ks = np.where(small, 1.0, k)
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        g = _gamma_fn(1.0 + ks)
        scale = np.where(small, l2 / _LN2, l2 * ks / ((1.0 - 2.0 ** (-ks)) * g))
        loc = np.where(small, l1 - _EULER * scale, l1 - scale * (1.0 - g) / ks)
    bad = ~(np.isfinite(k) & np.isfinite(scale) & (scale > 0) & (l2 > 0))
    return (np.where(bad, np.nan, loc), np.where(bad, np.nan, scale),
            np.where(bad, np.nan, np.where(small, 0.0, -k)))


def _gpd_lmom_params(l1, l2):
    """
    GPD scale and xi of excesses over a known threshold (lower bound 0) from sample
    L-moments (Hosking and Wallis, 1987; as lmom::pelgpa with bound = 0).

    :return: tuple (scale, xi) of arrays; NaN where 0 < l2 < l1 does not hold
    """
    with np.errstate(invalid='ignore', divide='ignore'):
        k = l1 / l2 - 2.0
        scale = (1.0 + k) * l1
    bad = ~((l2 > 0) & (l2 < l1) & np.isfinite(k))
    return np.where(bad, np.nan, scale), np.where(bad, np.nan, -k)


def _gev_quantile(prob, loc, scale, xi):
    """GEV quantile at non-exceedance probability prob (arrays broadcast)."""
    y = -np.log(prob)
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        small = np.abs(xi) < 1e-6
        q = loc + scale / np.where(small, 1.0, xi) * (y ** (-np.where(small, 1.0, xi)) - 1.0)
        return np.where(small, loc - scale * np.log(y), q)


def _gpd_quantile(prob, scale, xi):
    """GPD excess quantile at non-exceedance probability prob (arrays broadcast)."""
    with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
        small = np.abs(xi) < 1e-6
        q = scale / np.where(small, 1.0, xi) * ((1.0 - prob) ** (-np.where(small, 1.0, xi)) - 1.0)
        return np.where(small, -scale * np.log1p(-prob), q)


def _mle_loop(x, kind, start):
    """
    Maximum-likelihood fit per sample with scipy, started from the L-moment estimates.

    :param x: numpy array (m, n) of samples (NaN = missing)
    :param kind: 'gev' or 'gpd'
    :param start: tuple of arrays (m,) of L-moment start values: (loc, scale, xi) for 'gev',
        (scale, xi) for 'gpd'
    :return: tuple of arrays (m,) with the same layout as start
    """
    out = [np.full(x.shape[0], np.nan) for _ in start]
    for i in range(x.shape[0]):
        s = x[i][np.isfinite(x[i])]
        if any(not np.isfinite(p[i]) for p in start):
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                if kind == 'gev':
                    c, loc, scale = stats.genextreme.fit(s, -start[2][i], loc=start[0][i], scale=start[1][i])
                    res = (loc, scale, -c)
                else:
                    c, _, scale = stats.genpareto.fit(s, start[1][i], floc=0.0, scale=start[0][i])
                    res = (scale, c)
        except Exception:
            continue
        if np.all(np.isfinite(res)) and res[-2] > 0:
            for o, r in zip(out, res):
                o[i] = r
    return tuple(out)


_BOOT_BATCH_ELEMENTS = 4_000_000


def _fit_kernel(x, kind, method, min_n, rate=None, probs=None, n_boot=0, ci=0.9, seed=0):
    """
    Fits GEV or GPD to every sample (last axis) and optionally return levels with bootstrap
    percentile intervals.

    :param x: numpy array (..., n), block extremes (GEV) or POT excesses (GPD), NaN = missing
    :param kind: 'gev' or 'gpd'
    :param method: 'lmom' or 'mle'
    :param min_n: integer, minimum number of finite values for a fit
    :param rate: numpy array (...) of clusters per year (GPD only)
    :param probs: None or 1-D array of non-exceedance probabilities per block (GEV) or the
        return periods in years (GPD)
    :param n_boot: integer, bootstrap replicates (0 = no intervals)
    :param ci: float, central coverage of the bootstrap intervals
    :param seed: integer, random seed of the bootstrap
    :return: numpy array (..., P) stacking params, n, status and, if probs is given, return
        levels and their lower and upper bounds (see _kernel_layout)
    """
    lead = x.shape[:-1]
    xf = x.reshape(-1, x.shape[-1]).astype(float)
    xf = np.where(np.isfinite(xf), xf, np.nan)
    xf = np.sort(xf, axis=-1)
    n = np.isfinite(xf).sum(axis=-1)
    nmax = int(n.max()) if n.size else 0
    xf = xf[:, :max(nmax, 1)]
    ratef = None if rate is None else np.broadcast_to(rate, lead).reshape(-1).astype(float)

    def fit(sample):
        l1, l2, t3, nn = _sample_lmoments(sample)
        if kind == 'gev':
            pars = _gev_lmom_params(l1, l2, t3)
        else:
            pars = _gpd_lmom_params(l1, l2)
        if method == 'mle':
            shp = sample.shape[:-1]
            pars = _mle_loop(sample.reshape(-1, sample.shape[-1]), kind, tuple(p.reshape(-1) for p in pars))
            pars = tuple(p.reshape(shp) for p in pars)
        return pars, l2

    def levels(pars, rate_):
        if probs is None:
            return None
        pr = np.asarray(probs, dtype=float)
        if kind == 'gev':
            loc, scale, xi = (p[..., None] for p in pars)
            return _gev_quantile(pr, loc, scale, xi)
        scale, xi = (p[..., None] for p in pars)
        with np.errstate(divide='ignore', invalid='ignore'):
            pe = 1.0 - 1.0 / (rate_[..., None] * pr)  # pr holds return periods in years
        pe = np.where(pe > 0, pe, np.nan)
        return _gpd_quantile(pe, scale, xi)

    pars, l2 = fit(xf)
    status = np.zeros(xf.shape[0])
    ok = np.all([np.isfinite(p) for p in pars], axis=0)
    status[~ok] = 3
    status[(l2 == 0) & (n >= min_n)] = 2
    status[n < min_n] = 1
    pars = tuple(np.where(status == 0, p, np.nan) for p in pars)
    parts = list(pars) + [n.astype(float), status]
    rl = levels(pars, ratef)
    if rl is not None:
        parts_rl = [rl]
        if n_boot > 0:
            rng = np.random.default_rng(seed)
            # Drawn column by column so that the draws for the first n positions do not depend on
            # the chunk's widest sample: results are the same for any chunking or latitude bands
            u = rng.random((xf.shape[1], n_boot)).T
            # Cells are resampled in batches so that the temporary (cells, n_boot, n) arrays stay
            # near _BOOT_BATCH_ELEMENTS values whatever the tile size
            step = max(1, int(_BOOT_BATCH_ELEMENTS // max(1, n_boot * xf.shape[1])))
            brl, bxi = [], []
            for i0 in range(0, xf.shape[0], step):
                sl = slice(i0, i0 + step)
                nn = n[sl]
                idx = np.floor(u[None, :, :] * np.maximum(nn, 1)[:, None, None]).astype(np.int32)
                idx = np.minimum(idx, np.maximum(nn - 1, 0)[:, None, None])
                samp = np.take_along_axis(np.broadcast_to(xf[sl, None, :], idx.shape), idx, axis=-1)
                del idx
                samp = np.where(np.arange(xf.shape[1]) < nn[:, None, None], samp, np.nan)
                bp, _ = fit(samp)
                del samp
                brl.append(levels(bp, None if ratef is None else ratef[sl, None]))
                bxi.append(bp[-1])
            brl = np.concatenate(brl, axis=0)
            bpars = (np.concatenate(bxi, axis=0),)
            a = (1.0 - ci) / 2.0
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                lo = np.nanquantile(brl, a, axis=1)
                hi = np.nanquantile(brl, 1.0 - a, axis=1)
                xlo = np.nanquantile(bpars[-1], a, axis=1)
                xhi = np.nanquantile(bpars[-1], 1.0 - a, axis=1)
            bad = status != 0
            lo[bad] = np.nan
            hi[bad] = np.nan
            xlo[bad] = np.nan
            xhi[bad] = np.nan
            parts_rl += [lo, hi]
            parts += [xlo, xhi]
        out = np.concatenate([np.stack(parts, axis=-1)] + parts_rl, axis=-1)
    else:
        out = np.stack(parts, axis=-1)
    return out.reshape(lead + (out.shape[-1],))


def _decluster_kernel(x, u, run_length):
    """
    Runs declustering of exceedances of u along the last axis.

    :param x: numpy array (..., T); NaN counts as a non-exceedance
    :param u: numpy array (...) of thresholds
    :param run_length: integer, a cluster ends after this many consecutive non-exceedances;
        0 keeps every exceedance as its own peak
    :return: numpy array (..., T) holding the excess x - u at the time step of each cluster
        maximum and NaN elsewhere
    """
    lead = x.shape[:-1]
    xf = x.reshape(-1, x.shape[-1]).astype(float)
    uf = np.broadcast_to(u, lead).reshape(-1).astype(float)
    with np.errstate(invalid='ignore'):
        exc = xf > uf[:, None]
    out = np.full(xf.shape, np.nan)
    if run_length <= 0:
        out[exc] = (xf - uf[:, None])[exc]
        return out.reshape(x.shape)
    m = xf.shape[0]
    rows = np.arange(m)
    active = np.zeros(m, bool)
    cmax = np.full(m, -np.inf)
    cidx = np.zeros(m, int)
    gap = np.zeros(m, int)
    for t in range(xf.shape[1]):
        e = exc[:, t]
        v = xf[:, t]
        start = e & ~active
        cmax[start] = v[start]
        cidx[start] = t
        up = e & active & (v > cmax)
        cmax[up] = v[up]
        cidx[up] = t
        gap[e] = 0
        active |= e
        q = active & ~e
        gap[q] += 1
        close = q & (gap >= run_length)
        out[rows[close], cidx[close]] = cmax[close] - uf[close]
        active[close] = False
    out[rows[active], cidx[active]] = cmax[active] - uf[active]
    return out.reshape(x.shape)


# --------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------
def _check(tail, method):
    if tail not in _VALID_TAILS:
        raise ValueError(f"tail={tail!r}; use one of {_VALID_TAILS}.")
    if method not in _VALID_METHODS:
        raise ValueError(f"method={method!r}; use one of {_VALID_METHODS}.")


def _as_dataarray(var, var_name=None, bbox=None, tbox=None, centred=None):
    """
    Returns a DataArray from a DataArray, a Dataset (var_name or its only variable) or a
    NetCDF path, list of paths or glob (read lazily with xnc_tools.read_nc_xr).
    """
    if isinstance(var, xr.DataArray):
        return var
    if not isinstance(var, xr.Dataset):
        from .indices import _load_var_data
        if var_name is None:
            raise ValueError("var_name is required when reading from a file path.")
        return _load_var_data(var, var_name=var_name, bbox=bbox, tbox=tbox, centred=centred)
    if var_name is None:
        if len(var.data_vars) != 1:
            raise ValueError(f"var_name is required: the dataset holds {list(var.data_vars)}.")
        var_name = list(var.data_vars)[0]
    return var[var_name]


def _time_chunked(da, dim='time'):
    """Puts the whole time axis in one chunk when the array is dask-backed."""
    if da.chunks is not None:
        return da.chunk({dim: -1})
    return da


def _steps_per_year(da, dim='time'):
    """Number of time steps per year, inferred from the span of the time axis."""
    t = pd.DatetimeIndex(da[dim].values) if np.issubdtype(da[dim].dtype, np.datetime64) else None
    if t is not None and len(t) > 1:
        step = np.median(np.diff(t.values).astype('timedelta64[s]').astype(float)) / 86400.0
        span = (t[-1] - t[0]).total_seconds() / 86400.0 + step
    else:
        tv = da[dim].values
        step = np.median([(b - a).total_seconds() for a, b in zip(tv[:-1], tv[1:])]) / 86400.0
        span = (tv[-1] - tv[0]).total_seconds() / 86400.0 + step
    return da.sizes[dim] / (span / 365.25)


def _years_of_record(da, dim='time'):
    """Effective record length in years per cell: valid steps divided by steps per year."""
    return da.notnull().sum(dim) / _steps_per_year(da, dim)


def _pot_kernel(x, u_in, spy, q, run_length, method, min_n, probs, n_boot, ci, seed):
    """
    Threshold, runs declustering, GPD fit, cluster rate and (optionally) return levels for
    one spatial tile in a single pass, so that no full-length series of peaks is kept.

    :param x: numpy array (..., T), already multiplied by the tail sign
    :param u_in: numpy array (...) of thresholds (sign applied), ignored when q is given
    :param spy: float, time steps per year
    :param q: float or None, per-cell quantile used as threshold (sign applied)
    :return: numpy array (..., P), the _fit_kernel layout followed by threshold and years
    """
    if q is not None:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            u = np.nanquantile(x, q, axis=-1)
    else:
        u = np.broadcast_to(u_in, x.shape[:-1]).astype(float)
    peaks = _decluster_kernel(x, u, run_length)
    years = np.isfinite(x).sum(axis=-1) / spy
    with np.errstate(divide='ignore', invalid='ignore'):
        rate = np.isfinite(peaks).sum(axis=-1) / years
    out = _fit_kernel(peaks, 'gpd', method, min_n, rate=rate, probs=probs, n_boot=n_boot, ci=ci, seed=seed)
    return np.concatenate([out, u[..., None], years[..., None]], axis=-1)


def _pot_apply(da, threshold, run_length, tail, method, min_n, probs=None, n_boot=0, ci=0.9, seed=0):
    """Runs _pot_kernel over a time-contiguous DataArray; returns (raw, threshold, years)."""
    sign = 1.0 if tail == 'upper' else -1.0
    q = None
    u_in = xr.zeros_like(da.isel(time=0, drop=True), dtype=float)
    if isinstance(threshold, str):
        if not threshold.startswith('q'):
            raise ValueError("A string threshold must read 'q<p>', e.g. 'q0.95'.")
        q = float(threshold[1:])
        if not 0.0 < q < 1.0:
            raise ValueError(f"Quantile {q} outside (0, 1).")
        q = q if tail == 'upper' else 1.0 - q
    else:
        u_in = sign * _resolve_threshold(da, threshold)
    nrp = 0 if probs is None else len(probs)
    width = 4 + (2 if n_boot > 0 else 0) + nrp * (3 if n_boot > 0 else 1) + 2
    spy = float(_steps_per_year(da))  # computed here: the closure must not capture da
    func = lambda x, u: _pot_kernel(x, u, spy, q, int(run_length), method,  # noqa: E731
                                    int(min_n), probs, int(n_boot), ci, seed)
    x = da if sign > 0 else -da  # no copy of the series for the upper tail
    raw = xr.apply_ufunc(func, x, u_in, input_core_dims=[['time'], []],
                         output_core_dims=[['param']], dask='parallelized', output_dtypes=[float],
                         dask_gufunc_kwargs={'output_sizes': {'param': width}})
    u = sign * raw.isel(param=width - 2, drop=True)
    years = raw.isel(param=width - 1, drop=True)
    return raw.isel(param=slice(0, width - 2)), u, years


def _resolve_threshold(x, threshold, dim='time'):
    """
    Threshold as a DataArray: a number, a DataArray on the grid, or 'q<p>' for the per-cell
    p-quantile of the whole series (e.g. 'q0.95' or, for the lower tail, 'q0.05').
    """
    if isinstance(threshold, str):
        if not threshold.startswith('q'):
            raise ValueError("A string threshold must read 'q<p>', e.g. 'q0.95'.")
        p = float(threshold[1:])
        if not 0.0 < p < 1.0:
            raise ValueError(f"Quantile {p} outside (0, 1).")
        return x.quantile(p, dim=dim, skipna=True).drop_vars('quantile')
    if isinstance(threshold, xr.DataArray):
        return threshold
    return xr.full_like(x.isel({dim: 0}, drop=True), float(threshold))


# --------------------------------------------------------------------------------
# Public API: sampling
# --------------------------------------------------------------------------------
def block_extremes(
    var,
    var_name=None,
    block='year',
    fun='max',
    months=None,
    year_start=1,
    min_coverage=0.9,
    verbose=False,
):
    """
    One value per block (year or month) of a gridded time series, the input of fit_gev.

    Blocks whose time axis is shorter than a complete block (a partial first or last year)
    and cells with less than min_coverage valid steps in a block are set to NaN, since a
    maximum over a partial block is biased.

    :param var: xarray DataArray or Dataset with a time dimension, or a NetCDF path or glob
    :param var_name: string, variable name when var is a Dataset with several variables or a path
    :param block: string, 'year' (default) or 'month'
    :param fun: string, 'max' (default), 'min', 'sum' or 'mean'
    :param months: list of integers or None, calendar months kept before blocking (e.g.
        [6, 7, 8] for summer maxima)
    :param year_start: integer 1-12, first month of the block year (e.g. 10 for a water year
        starting in October, 12 with months=[12, 1, 2] for winters); the block is labelled
        by the year in which it ends. Only used with block='year'
    :param min_coverage: float in (0, 1], minimum share of valid steps per block and cell
    :param verbose: boolean, if True prints the number of blocks kept and dropped
    :return: xarray DataArray with a 'time' dimension holding the first time step of each block
    """
    if block not in ('year', 'month'):
        raise ValueError("block must be 'year' or 'month'.")
    if fun not in ('max', 'min', 'sum', 'mean'):
        raise ValueError("fun must be 'max', 'min', 'sum' or 'mean'.")
    if not 1 <= int(year_start) <= 12:
        raise ValueError("year_start must be a month number 1-12.")
    da = _as_dataarray(var, var_name)
    # Processing...
    if months is not None:
        da = da.sel(time=da.time.dt.month.isin(list(months)))
    year = da.time.dt.year
    month = da.time.dt.month
    if block == 'year':
        if year_start > 1:
            year = year + (month >= year_start)
        key = year.rename('block')
        label = xr.zeros_like(key)
    else:
        key = (year * 100 + month).rename('block')
        label = month.rename('block')
    reduced = getattr(da.groupby(key), fun)(skipna=True)
    nvalid = da.notnull().groupby(key).sum()
    nsteps = xr.ones_like(da.time, dtype=int).groupby(key).sum()
    first = da.time.groupby(key).min()
    blabel = label.groupby(key).first()
    expected = nsteps.groupby(blabel).max().sel({'block': blabel}).drop_vars('block', errors='ignore')
    expected = xr.DataArray(np.asarray(expected), dims='block', coords={'block': nsteps.block})
    complete = nsteps >= min_coverage * expected
    out = reduced.where((nvalid >= min_coverage * expected) & complete)
    out = out.sel(block=complete.values)
    out = out.assign_coords(block=first.values[complete.values]).rename(block='time')
    out.attrs = dict(da.attrs)
    out.attrs.update({'block': block, 'block_function': fun, 'block_year_start': int(year_start),
                      'block_months': 'all' if months is None else ','.join(str(m) for m in months),
                      'block_min_coverage': float(min_coverage)})
    out.name = da.name
    if verbose:
        print(f'  ... {int(complete.sum())} complete {block} blocks kept, {int((~complete).sum())} partial dropped')
    return out


def decluster(
    var,
    threshold,
    run_length=1,
    tail='upper',
    var_name=None,
):
    """
    Peaks over threshold with runs declustering: one excess per cluster, at its maximum.

    A cluster is a run of exceedances that ends after run_length consecutive non-exceedances
    (missing steps count as non-exceedances). For tail='lower' the excesses are deficits
    u - x below the threshold and the cluster keeps its deepest value.

    :param var: xarray DataArray or Dataset with a time dimension, or a NetCDF path or glob
    :param threshold: number, DataArray on the grid, or 'q<p>' for a per-cell quantile of the
        series (e.g. 'q0.95'; for the lower tail e.g. 'q0.05')
    :param run_length: integer >= 0, number of consecutive non-exceedances that close a
        cluster; 0 keeps every exceedance (no declustering)
    :param tail: string, 'upper' (default) or 'lower'
    :param var_name: string, variable name when var is a Dataset or a path
    :return: xarray DataArray on the input time axis holding the excess (positive) at each
        cluster peak and NaN elsewhere, with the threshold in attrs or as coordinate 'threshold'
    """
    _check(tail, 'lmom')
    if int(run_length) < 0:
        raise ValueError('run_length must be >= 0.')
    da = _time_chunked(_as_dataarray(var, var_name))
    u = _resolve_threshold(da, threshold)
    sign = 1.0 if tail == 'upper' else -1.0
    # Processing...
    peaks = xr.apply_ufunc(
        _decluster_kernel, sign * da, sign * u, int(run_length),
        input_core_dims=[['time'], [], []], output_core_dims=[['time']],
        dask='parallelized', output_dtypes=[float],
    ).transpose(*da.dims)
    peaks.name = 'excess'
    peaks.attrs = {'long_name': f"{'excess over' if tail == 'upper' else 'deficit below'} threshold at cluster peaks",
                   'units': da.attrs.get('units', ''), 'tail': tail, 'run_length': int(run_length),
                   'threshold': str(threshold)}
    return peaks.assign_coords(threshold=u)


# --------------------------------------------------------------------------------
# Public API: fitting and return levels
# --------------------------------------------------------------------------------
def _params_dataset(raw, names, template, attrs):
    ds = xr.Dataset({nm: raw.isel(param=i, drop=True) for i, nm in enumerate(names)})
    ds['status'] = ds['status'].astype('int8') if raw.chunks is None else ds['status']
    for k in ds.data_vars:
        ds[k].attrs = {}
    ds.attrs.update(attrs)
    return ds


def fit_gev(
    block_values,
    tail='upper',
    method='lmom',
    min_years=20,
    var_name=None,
):
    """
    Stationary GEV fitted per cell to block extremes (e.g. annual maxima from block_extremes).

    :param block_values: xarray DataArray (or Dataset, or path) with one value per block
        along 'time'
    :param tail: string, 'upper' (block maxima, default) or 'lower' (block minima, fitted as
        the GEV of the negated values)
    :param method: string, 'lmom' (L-moments, default; fast and robust for short records,
        vectorised over cells) or 'mle' (maximum likelihood with scipy, started from the
        L-moment estimates; one optimisation per cell, much slower)
    :param min_years: integer, minimum number of valid blocks for a fit
    :param var_name: string, variable name when block_values is a Dataset or a path
    :return: xarray Dataset with 'location', 'scale', 'shape' (xi), 'n' and 'status'; for
        tail='lower' the parameters describe the GEV of -x
    """
    _check(tail, method)
    da = _time_chunked(_as_dataarray(block_values, var_name))
    sign = 1.0 if tail == 'upper' else -1.0
    names = ['location', 'scale', 'shape', 'n', 'status']
    raw = xr.apply_ufunc(
        _fit_kernel, sign * da, 'gev', method, int(min_years),
        input_core_dims=[['time'], [], [], []], output_core_dims=[['param']],
        dask='parallelized', output_dtypes=[float],
        dask_gufunc_kwargs={'output_sizes': {'param': len(names)}},
    )
    return _params_dataset(raw, names, da, {'distribution': 'GEV', 'tail': tail, 'method': method,
                                            'min_years': int(min_years)})


def gev_return_levels(params, return_periods):
    """
    Return levels from fit_gev parameters.

    The return level for return period T (in blocks, i.e. years for annual extremes) is the
    GEV quantile at non-exceedance probability 1 - 1/T (of -x for the lower tail).

    :param params: xarray Dataset from fit_gev
    :param return_periods: list of return periods in blocks, each > 1
    :return: xarray DataArray with a 'return_period' dimension, in the units of the data
    """
    rp = np.atleast_1d(np.asarray(return_periods, dtype=float))
    if np.any(rp <= 1):
        raise ValueError('Return periods must be > 1.')
    sign = -1.0 if params.attrs.get('tail', 'upper') == 'lower' else 1.0
    rpd = xr.DataArray(rp, dims='return_period', coords={'return_period': rp})
    rl = sign * xr.apply_ufunc(_gev_quantile, 1.0 - 1.0 / rpd, params['location'], params['scale'],
                               params['shape'], dask='allowed')
    rl.name = 'return_level'
    return rl


def fit_gpd(
    var,
    threshold='q0.95',
    run_length=1,
    tail='upper',
    method='lmom',
    min_excesses=30,
    var_name=None,
):
    """
    Peaks-over-threshold GPD fitted per cell to declustered excesses, with the cluster rate.

    :param var: xarray DataArray or Dataset with a time dimension, or a NetCDF path or glob
        (the full series, not block extremes)
    :param threshold: number, DataArray on the grid, or 'q<p>' for a per-cell quantile of the
        series (default 'q0.95'; for the lower tail use a low quantile, e.g. 'q0.05')
    :param run_length: integer >= 0, see decluster
    :param tail: string, 'upper' (default) or 'lower' (deficits below the threshold)
    :param method: string, 'lmom' (default) or 'mle', see fit_gev
    :param min_excesses: integer, minimum number of cluster peaks for a fit
    :param var_name: string, variable name when var is a Dataset or a path
    :return: xarray Dataset with 'threshold', 'scale', 'shape' (xi), 'n' (cluster peaks),
        'rate' (clusters per year), 'years' (effective record length) and 'status'
    """
    _check(tail, method)
    da = _time_chunked(_as_dataarray(var, var_name))
    raw, u, years = _pot_apply(da, threshold, run_length, tail, method, min_excesses)
    names = ['scale', 'shape', 'n', 'status']
    ds = _params_dataset(raw, names, da, {'distribution': 'GPD', 'tail': tail, 'method': method,
                                          'run_length': int(run_length), 'threshold_spec': str(threshold),
                                          'min_excesses': int(min_excesses)})
    ds['threshold'] = u
    ds['years'] = years
    ds['rate'] = (ds['n'] / years).where(ds['status'] == 0)
    return ds


def gpd_return_levels(params, return_periods):
    """
    Return levels from fit_gpd parameters.

    With lambda clusters per year, the T-year return level is u + y_p, where y_p is the GPD
    excess quantile at non-exceedance probability 1 - 1/(lambda T); for the lower tail it is
    u - y_p. It is NaN where lambda T <= 1 (events rarer than once per T years on average).

    :param params: xarray Dataset from fit_gpd
    :param return_periods: list of return periods in years, each > 0
    :return: xarray DataArray with a 'return_period' dimension, in the units of the data
    """
    rp = np.atleast_1d(np.asarray(return_periods, dtype=float))
    if np.any(rp <= 0):
        raise ValueError('Return periods must be > 0.')
    sign = -1.0 if params.attrs.get('tail', 'upper') == 'lower' else 1.0
    rpd = xr.DataArray(rp, dims='return_period', coords={'return_period': rp})
    pe = 1.0 - 1.0 / (params['rate'] * rpd)
    pe = pe.where(pe > 0)
    y = xr.apply_ufunc(_gpd_quantile, pe, params['scale'], params['shape'], dask='allowed')
    rl = params['threshold'] + sign * y
    rl.name = 'return_level'
    return rl


def threshold_stability(
    var,
    thresholds,
    run_length=1,
    tail='upper',
    var_name=None,
):
    """
    GPD parameter stability across candidate thresholds, to choose the POT threshold.

    Above a threshold where the GPD holds, the shape and the modified scale
    sigma* = sigma - xi u (for the lower tail, sigma - xi (-u)) stay roughly constant and the
    mean excess is linear in u. L-moment fits; no minimum on the number of peaks.

    :param var: xarray DataArray or Dataset with a time dimension, or a NetCDF path or glob
    :param thresholds: list of thresholds, all numbers or all 'q<p>' strings
    :param run_length: integer >= 0, see decluster
    :param tail: string, 'upper' (default) or 'lower'
    :param var_name: string, variable name when var is a Dataset or a path
    :return: xarray Dataset with a 'candidate' dimension and 'threshold', 'shape',
        'modified_scale', 'mean_excess' and 'n'
    """
    da = _time_chunked(_as_dataarray(var, var_name))
    sign = 1.0 if tail == 'upper' else -1.0
    out = []
    for th in thresholds:
        p = fit_gpd(da, th, run_length=run_length, tail=tail, method='lmom', min_excesses=2)
        peaks = decluster(da, th, run_length=run_length, tail=tail)
        out.append(xr.Dataset({
            'threshold': p['threshold'], 'shape': p['shape'], 'n': p['n'],
            'modified_scale': p['scale'] - p['shape'] * sign * p['threshold'],
            'mean_excess': peaks.drop_vars('threshold').mean('time', skipna=True),
        }))
    ds = xr.concat(out, dim='candidate')
    ds = ds.assign_coords(candidate=[str(t) for t in thresholds])
    ds.attrs.update({'tail': tail, 'run_length': int(run_length)})
    return ds


_MEMORY_FACTOR = 10.0  # measured ~7.4 x the band input (float32) for POT on ERA5, plus a margin
_RL_ARGS = ('return_periods', 'approach', 'tail', 'method', 'block', 'block_fun', 'months', 'year_start',
            'min_coverage', 'min_years', 'threshold', 'run_length', 'min_excesses', 'n_boot', 'ci', 'seed',
            'bounds', 'chunks', 'ncores', 'scheduler', 'out_file', 'overwrite', 'verbose')


def _plan_lat_bands(da, max_memory_gb, n_blocks, verbose=False):
    """
    Splits the latitude axis of da into bands of contiguous indices: n_blocks bands, or the
    fewest for which _MEMORY_FACTOR x (time x lat x lon x 4 bytes of one band) <= max_memory_gb.
    """
    nlat = da.sizes['lat']
    if n_blocks is None:
        gb = da.size * 4 / 1e9
        n_blocks = int(np.ceil(_MEMORY_FACTOR * gb / float(max_memory_gb)))
        if verbose:
            print(f'  ... input of ~{gb:.2f} GB, estimated peak ~{_MEMORY_FACTOR * gb:.1f} GB: '
                  f'{max(1, n_blocks)} latitude band(s) for a budget of {max_memory_gb} GB')
    n_blocks = max(1, min(int(n_blocks), nlat))
    return [idx for idx in np.array_split(np.arange(nlat), n_blocks)]


def _tiled_return_levels(da, args, bands, verbose=False):
    """
    Runs return_levels on each latitude band of da. With out_file, each band is written to
    <out_file stem>_blocks/ (a '.done' marker makes reruns skip finished bands), then the bands
    are merged into out_file and the folder is removed. Without out_file, they are joined in memory.
    """
    import os
    import shutil
    out_file = args['out_file']
    base = dict(args, out_file=None, overwrite=False, _in_block=True)
    thr = args['threshold']

    def band_args(idx):
        a = dict(base, var=da.isel(lat=idx))
        if isinstance(thr, xr.DataArray) and 'lat' in thr.dims:
            a['threshold'] = thr.sel(lat=da['lat'].values[idx])
        return a

    if out_file is None:
        parts = []
        for b, idx in enumerate(bands):
            if verbose:
                print(f'Latitude band {b + 1}/{len(bands)}: {idx.size} rows')
            parts.append(return_levels(**band_args(idx)))
            gc.collect()
        return _join_bands(parts)
    if os.path.exists(out_file) and not args['overwrite']:
        raise FileExistsError(f"'{out_file}' already exists. Pass overwrite=True to replace it.")
    tmp = os.path.splitext(out_file)[0] + '_blocks'
    os.makedirs(tmp, exist_ok=True)
    files = []
    for b, idx in enumerate(bands):
        f = os.path.join(tmp, f'block{b:04d}.nc')
        files.append(f)
        if os.path.exists(f + '.done'):
            if verbose:
                print(f'Latitude band {b + 1}/{len(bands)}: already done, skipped')
            continue
        if verbose:
            print(f'Latitude band {b + 1}/{len(bands)}: {idx.size} rows')
        return_levels(**dict(band_args(idx), out_file=f, overwrite=True))
        open(f + '.done', 'w').close()
        gc.collect()
    parts = [xr.open_dataset(f) for f in files]
    try:
        ds = _join_bands(parts).load()
    finally:
        for p in parts:
            p.close()
    if verbose:
        print('  ... merging the bands into ' + out_file)
    write_nc_xr(ds, out_file, complevel=5, dtype='float32', overwrite=args['overwrite'])
    shutil.rmtree(tmp)
    return ds


def _join_bands(parts):
    """Concatenates per-band results along lat, keeping integer flags and the first band's attributes."""
    ds = xr.concat(parts, dim='lat', data_vars='all', coords='minimal', compat='override', combine_attrs='override')
    ds = xr.Dataset({v: ds[v].transpose(*parts[0][v].dims) for v in ds.data_vars}, attrs=ds.attrs)
    for v in ('status', 'clamped'):
        if v in ds:
            ds[v] = ds[v].astype('int8')
    if 'n' in ds:
        ds['n'] = ds['n'].astype('int32')
    return ds


def return_levels(
    var=None,
    return_periods=(10, 20, 50, 100),
    approach='gev',
    tail='upper',
    method='lmom',
    var_name=None,
    block='year',
    block_fun=None,
    months=None,
    year_start=1,
    min_coverage=0.9,
    min_years=20,
    threshold='q0.95',
    run_length=1,
    min_excesses=30,
    n_boot=0,
    ci=0.9,
    seed=0,
    bounds=None,
    bbox=None,
    tbox=None,
    chunks=None,
    ncores=None,
    scheduler='auto',
    centred=None,
    max_memory_gb=None,
    n_blocks=None,
    out_file=None,
    overwrite=False,
    verbose=False,
    _in_block=False,
):
    """
    Per-cell return levels from a gridded time series by block maxima (GEV) or peaks over
    threshold (GPD), with fitted parameters, diagnostics and optional bootstrap intervals.

    :param var: xarray DataArray or Dataset with a time dimension, or a NetCDF path or glob
    :param return_periods: list of return periods, in years (in months for block='month')
    :param approach: string, 'gev' (block extremes, default) or 'gpd' (peaks over threshold)
    :param tail: string, 'upper' (maxima, excesses; default) or 'lower' (minima, deficits)
    :param method: string, 'lmom' (default) or 'mle'
    :param var_name: string, variable name when var is a Dataset with several variables or a path
    :param block: string or None, 'year' (default) or 'month' for approach='gev'; None when
        var already holds one value per block
    :param block_fun: string or None, block statistic; default 'max' for the upper tail and
        'min' for the lower tail (use 'sum' or 'mean' e.g. for annual totals)
    :param months: list of integers or None, see block_extremes
    :param year_start: integer 1-12, see block_extremes
    :param min_coverage: float, see block_extremes
    :param min_years: integer, minimum valid blocks for a GEV fit
    :param threshold: number, DataArray or 'q<p>', POT threshold (approach='gpd')
    :param run_length: integer >= 0, POT declustering run length (approach='gpd')
    :param min_excesses: integer, minimum cluster peaks for a GPD fit
    :param n_boot: integer, nonparametric bootstrap replicates for the intervals of the return
        levels and of the shape (0, default, gives none). For approach='gpd' the cluster peaks
        are resampled with the rate held fixed. With method='mle' each replicate is a full
        optimisation per cell, so keep n_boot small or use 'lmom'
    :param ci: float, central coverage of the bootstrap intervals (default 0.9)
    :param seed: integer, random seed of the bootstrap
    :param bounds: list [lower, upper] or None, physical bounds of the variable (e.g. [0, None]
        for precipitation, [0, 100] for a percentage); return levels and their intervals are
        clamped to them and the clamped cells flagged in 'clamped'. Use None for an open side
    :param bbox: list [lon_min, lon_max, lat_min, lat_max] or None, spatial subset
    :param tbox: list [start, end] of dates or None, time subset (e.g. ['1981-01-01', '2020-12-31'])
    :param chunks: dict or None, dask chunks; by default space is split into tiles for ncores
        workers with the whole time axis in each chunk
    :param ncores: integer or None, number of local worker processes (see spi)
    :param scheduler: string, 'auto', 'local' or 'distributed' (see spi)
    :param centred: string or None, 'atlantic' (-180..180) or 'pacific' (0..360) longitudes
        when reading from files (see spi); bbox is given in the chosen convention
    :param max_memory_gb: optional float; split the domain into latitude bands processed one
        after the other so that the estimated peak memory of each band (about
        _MEMORY_FACTOR times its input as float32) stays within this budget. Mainly useful
        for approach='gpd', which holds the whole series of a band in memory
    :param n_blocks: optional integer; number of latitude bands (overrides max_memory_gb).
        Cells are independent, so results equal a single-piece run. With out_file, bands are
        written to <out_file stem>_blocks/ with '.done' markers so that a rerun resumes
    :param out_file: string or None, NetCDF output path
    :param overwrite: boolean, overwrite out_file if it exists
    :param verbose: boolean, if True prints progress
    :return: xarray Dataset with 'return_level' (return_period, ...), the fitted parameters,
        'n', 'status' and, with n_boot > 0, 'return_level_lower', 'return_level_upper',
        'shape_lower' and 'shape_upper'
    """
    from .indices import _resolve_scheduler, _default_chunks, _n_workers

    _loc = dict(locals())
    args = {k: _loc[k] for k in _RL_ARGS}
    if approach not in ('gev', 'gpd'):
        raise ValueError("approach must be 'gev' or 'gpd'.")
    _check(tail, method)
    rp = np.atleast_1d(np.asarray(return_periods, dtype=float))
    if np.any(rp <= 1):
        raise ValueError('Return periods must be > 1.')
    # Reading...
    da = _as_dataarray(var, var_name, bbox=bbox, tbox=tbox, centred=centred)
    if isinstance(var, (xr.DataArray, xr.Dataset)) and (bbox is not None or tbox is not None or centred is not None):
        from .indices import _load_var_data
        da = _load_var_data(da, bbox=bbox, tbox=tbox, centred=centred)
    # Processing the domain in latitude bands when a memory budget or a band count is given
    if not _in_block and (n_blocks is not None or max_memory_gb is not None):
        bands = _plan_lat_bands(da, max_memory_gb, n_blocks, verbose)
        if len(bands) > 1:
            return _tiled_return_levels(da, args, bands, verbose)
    sign = 1.0 if tail == 'upper' else -1.0
    ctx = _resolve_scheduler(scheduler, ncores, verbose=verbose)
    with ctx:
        # Processing...
        if approach == 'gev':
            if block is not None:
                bf = block_fun or ('max' if tail == 'upper' else 'min')
                da = block_extremes(da, block=block, fun=bf, months=months, year_start=year_start,
                                    min_coverage=min_coverage, verbose=verbose)
            sample, kind, min_n, rate = sign * da, 'gev', int(min_years), None
            probs = 1.0 - 1.0 / rp
            pnames = ['location', 'scale', 'shape']
        else:
            # The whole daily series is needed per cell: read it once, as float32, so that the
            # tiles are cut from memory rather than re-read for each step of the graph
            if da.chunks is not None:
                if verbose:
                    print(f'  ... reading {da.size * 4 / 1e9:.1f} GB into memory')
                da = da.astype('float32').load()
            sample, kind, min_n = da, 'gpd', int(min_excesses)
            probs = rp
            pnames = ['scale', 'shape']
        if chunks is None:
            chunks = _default_chunks(sample, min_tiles=2 * _n_workers(ncores))
        sample = sample.chunk(chunks).chunk({'time': -1})
        nrp = len(rp)
        names = pnames + ['n', 'status'] + (['shape_lower', 'shape_upper'] if n_boot > 0 else [])
        if kind == 'gpd':
            raw, u, years = _pot_apply(sample, threshold, run_length, tail, method, min_n, probs=probs,
                                       n_boot=n_boot, ci=ci, seed=seed)
            tmp = xr.Dataset({'raw': raw, 'u': u, 'years': years}).compute()
            raw, u, years = tmp['raw'], tmp['u'], tmp['years']
        else:
            width = len(names) + nrp * (3 if n_boot > 0 else 1)
            func = lambda x: _fit_kernel(x, kind, method, min_n, probs=probs,  # noqa: E731
                                         n_boot=int(n_boot), ci=ci, seed=seed)
            raw = xr.apply_ufunc(func, sample, input_core_dims=[['time']], output_core_dims=[['param']],
                                 dask='parallelized', output_dtypes=[float],
                                 dask_gufunc_kwargs={'output_sizes': {'param': width}})
            raw = raw.compute()
    # Assembling...
    ds = xr.Dataset({nm: raw.isel(param=i, drop=True) for i, nm in enumerate(names)})
    rpc = {'return_period': rp}

    def block_of(j):
        a = raw.isel(param=slice(len(names) + j * nrp, len(names) + (j + 1) * nrp))
        return sign * a.rename(param='return_period').assign_coords(rpc)

    if kind == 'gpd':
        ds['threshold'] = u
        ds['years'] = years
        ds['rate'] = (ds['n'] / ds['years']).where(ds['status'] == 0)
        ds['return_level'] = ds['threshold'] + block_of(0)
        if n_boot > 0:
            lo, hi = ds['threshold'] + block_of(1), ds['threshold'] + block_of(2)
    else:
        ds['return_level'] = block_of(0)
        if n_boot > 0:
            lo, hi = block_of(1), block_of(2)
    if n_boot > 0:
        if sign < 0:
            lo, hi = hi, lo
        ds['return_level_lower'] = lo
        ds['return_level_upper'] = hi
    if bounds is not None:
        lb, ub = bounds
        rlv = [v for v in ('return_level', 'return_level_lower', 'return_level_upper') if v in ds]
        hit = xr.zeros_like(ds['status'], dtype=bool)
        for v in rlv:
            if lb is not None:
                hit = hit | (ds[v] < lb).any('return_period')
                ds[v] = ds[v].where(~(ds[v] < lb), lb)
            if ub is not None:
                hit = hit | (ds[v] > ub).any('return_period')
                ds[v] = ds[v].where(~(ds[v] > ub), ub)
        ds['clamped'] = hit.where(ds['status'] == 0).fillna(0).astype('int8')
        ds['clamped'].attrs = {'long_name': '1 where a return level or bound was clamped to the physical bounds'}
    ds = ds.transpose('return_period', ...)
    ds['status'] = ds['status'].astype('int8')
    ds['n'] = ds['n'].astype('int32')
    units = da.attrs.get('units', '')
    rp_units = 'months' if (approach == 'gev' and block == 'month') else 'years'
    ds['return_period'].attrs = {'long_name': 'return period', 'units': rp_units}
    ds['return_level'].attrs = {'long_name': f'{rp_units[:-1]}ly return level ({tail} tail)', 'units': units}
    ds['shape'].attrs = {'long_name': 'shape parameter xi (positive: heavy upper tail of the fitted variable)'}
    ds['status'].attrs = {'long_name': 'fit status', 'flag_values': '0 1 2 3',
                          'flag_meanings': 'fitted too_few_values constant_sample fit_failed'}
    ds['n'].attrs = {'long_name': 'number of block extremes' if kind == 'gev' else 'number of cluster peaks'}
    ds.attrs = {
        'title': f"Return levels by {'block extremes and GEV' if kind == 'gev' else 'peaks over threshold and GPD'}",
        'distribution': kind.upper(), 'tail': tail, 'method': method, 'stationary': 'yes',
        'note': ('Stationary fit assuming independent, identically distributed extremes. Return levels well '
                 'beyond the record length are extrapolations driven by the shape parameter.'),
    }
    if kind == 'gev':
        ds.attrs.update({'block': str(block), 'block_function': str(block_fun or ('max' if tail == 'upper' else 'min')),
                         'block_year_start': int(year_start), 'min_years': int(min_years),
                         'location_scale_shape_of': 'x' if tail == 'upper' else '-x (negated block minima)'})
    else:
        ds.attrs.update({'threshold_spec': str(threshold), 'run_length': int(run_length),
                         'min_excesses': int(min_excesses),
                         'excess_definition': 'x - threshold' if tail == 'upper' else 'threshold - x'})
    if n_boot > 0:
        ds.attrs.update({'bootstrap_replicates': int(n_boot), 'bootstrap_coverage': float(ci), 'bootstrap_seed': int(seed)})
    if verbose:
        ok = int((ds['status'] == 0).sum())
        print(f'  ... fitted {ok} of {ds["status"].size} cells')
    # Writing...
    if out_file is not None:
        write_nc_xr(ds, out_file, complevel=5, dtype='float32', overwrite=overwrite)
    return ds
