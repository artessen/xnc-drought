# Module for computing standardised drought indicators (SPI, SPEI, SSMI, SQI, etc.)
# from NetCDF files or in-memory xarray DataArrays. Part of xnc-drought.
#
# Importing the required dependencies
import os, datetime, gc, warnings
import numpy as np
import pandas as pd
import xarray as xr
import dask
import distributed
from scipy import stats
from lmoments3 import distr, lmom_ratios

# Reading, dekad and writing helpers from xnc-tools
from xnc_tools import read_nc_xr, id_dekad, write_nc_xr
from xnc_tools.readnc import resolve_centred

# Default author/contact for output NetCDF metadata (None: attribute omitted)
_DEFAULT_AUTHOR = None
_DEFAULT_CONTACT = None

# Default configuration parameters
_VALID_AGG_FUNS = ('count', 'sum', 'mean', 'median', 'min', 'max', 'std', 'var')
_VALID_PZERO_METHODS = ("empirical", "centre_of_mass")
_VALID_PERIODICITIES = ('daily', 'dekadal', 'monthly')
_VALID_SCHEDULERS = ('auto', 'local', 'distributed')
_SKGOF_AVAILABLE = None

# Default target chunk size in megabytes for adaptive chunking.
# Tuned for SLURM workers with ~4 GB+ per core. Override per-call via the
# target_chunk_mb keyword on the engine entry points, or globally by
# assigning to this constant before the first call.
_DEFAULT_TARGET_CHUNK_MB = 1024

# Driver-side memory warning threshold (GB) for the in-memory return path.
# Set to 4x the default chunk size in GB, matching the dask rule of thumb
# that workers reserve ~4x chunk memory for intermediates and shuffles.
_DRIVER_MEMORY_WARN_GB = max(4.0, 4.0 * _DEFAULT_TARGET_CHUNK_MB / 1024.0)

# --------------------------------------------------------------------------------
# Main Functions: Distribution Fitting Routine
# --------------------------------------------------------------------------------
# Function to compute the fitted parameters of a distribution function
def fit_dist_params(
    var=None,
    var_name=None,
    distribution=None,
    method=None,
    reference_period=None,
    periodicity=None,
    agg_period=None,
    agg_fun=None,
    no_negative_values=False,
    compute_pzero=False,
    remove_zeros_fit=False,
    min_value=-9999,
    min_obs_points=20,
    goodness_of_fit=False,
    bbox=None,
    centred=None,
    centered=None,
    par_file=None,
    overwrite=False,
    chunks=None,
    target_chunk_mb=None,
    ncores=None,
    scheduler='auto',
    _scheduler_ctx=None,
    author=None,
    contact=None,
    max_memory_gb=None,
    n_blocks=None,
    verbose=False,
    _in_block=False,
):
    """
    Computes the fitted distribution parameters per calendar position and pixel.
    :param var: file path | list of paths | xr.DataArray | xr.Dataset.
    :param var_name: string of the name of the array (variable) of var
    :param distribution: string for scipy.stats distribution name for the fitting/transform computation
    :param method: string for fitting method, default is 'lmom', other options are 'MLE' (Maximum Likelihood Estimate); 'MM' (Method of Moments)
    :param reference_period: list of numeric values for the tentative initial and final years for calibration [iyear,fyear]
    :param periodicity: string for the periodicity in which agg_period operates, valid values are 'monthly', 'dekadal', or 'daily'
    :param agg_period: list of numeric values for which each sliding roll operator will perform, if None then not used
    :param agg_fun: string for specifying the function in which to aggregate the data in agg_period
    :param no_negative_values: boolean for removing negative values from var
    :param compute_pzero: boolean for computing zero-related probability
    :param remove_zeros_fit: boolean for first removing zeros during the fit procedure
    :param min_value: numeric for setting a minimum value for fitting a distribution function over scale accumulations
    :param min_obs_points: integer for minimum number of (non-zero) observation points in the reference period to calculate the fitting parameters
    :param goodness_of_fit: boolean, if True will add goodness_of_fit metrics to the results
    :param bbox: list of numeric value for setting the bounding box area of interest, as in [lon1, lon2, lat1, lat2]
    :param centred: None, 'atlantic' (-180..180) or 'pacific' (0..360): re-centres the longitudes of the input before bbox is applied, as in xnc_tools.read_nc_xr, so that e.g. a domain crossing Greenwich can be selected from 0..360 data; outputs use the re-centred convention
    :param centered: alias of centred
    :param par_file: string specifying the name of the output NetCDF file to be generated, if None returns the results as arrays
    :param overwrite: boolean; if False (default) an existing par_file raises FileExistsError instead of being replaced
    :param chunks: dict for dask chunking; applied only to numpy-backed inputs; None value triggers adaptive chunking via target_chunk_mb (see below). For dask-backed inputs, the existing chunks are preserved unless explicitly overridden.
    :param target_chunk_mb: target chunk size in MB for the adaptive chunking heuristic (used only when chunks is None). Defaults to _DEFAULT_TARGET_CHUNK_MB (1024 MB).
    :param ncores: integer setting the dask worker count for the local processes scheduler (via dask.config.set). Ignored when a global dask.distributed.Client is active or when scheduler='distributed'.
    :param scheduler: 'auto' (default; defer to a global distributed.Client if one is active, otherwise use a local processes scheduler with ncores workers), 
                      'local' (force the local processes scheduler), or 
                      'distributed' (require a global distributed.Client).
    :param author: optional string written as the 'author' global attribute of the output (default None: omitted)
    :param contact: optional string written as the 'contact' global attribute of the output (default None: omitted)
    :param max_memory_gb: optional float; split the domain into latitude bands processed one after the other so that the
                          estimated peak memory stays below this value (about 13 times the input size of a band)
    :param n_blocks: optional integer; number of latitude bands to process one after the other (overrides max_memory_gb)
    :param verbose: boolean to control verbosity of informative output
    :return: if par_file is None: (pzero_da, fit_da, ref_period) where pzero_da
             has dims (cal_position, lat, lon, agg_period) and carries the number of
             valid reference values as its coordinate 'n_ref', and fit_da has dims
             (cal_position, param, lat, lon, agg_period). Both are xr.DataArrays.
             If par_file is given: writes to disk and returns None.
    """
    _args = dict(locals())
    if var is None:
        raise ValueError("fit_dist_params: `var` must be provided.")
    centred = resolve_centred(centred, centered)
    if author is None: author = _DEFAULT_AUTHOR
    if contact is None: contact = _DEFAULT_CONTACT

    if verbose: print('Computing ' + distribution + ' parameters')

    if agg_fun is not None and agg_fun not in _VALID_AGG_FUNS:
        raise ValueError(
            f"agg_fun='{agg_fun}' is not supported. Valid values: {_VALID_AGG_FUNS}."
        )

    # Inspect time axis and infer periodicity if needed
    time_da = _get_time_axis(var)
    agg_check = True
    if agg_period is None:
        agg_period = [1]; agg_check = False; agg_fun = None
    if periodicity is not None and agg_fun is None and agg_period != [1]:
        raise ValueError(
            "fit_dist_params: periodicity is set and agg_period > 1, but "
            "agg_fun is None. Please provide an agg_fun (e.g. 'sum')."
        )
    if periodicity is None:
        if verbose: print('  ... guessing periodicity from the provided data...')
        periodicity = _infer_periodicity(time_da, verbose=verbose)
    if periodicity not in _VALID_PERIODICITIES:
        raise ValueError(
            f"periodicity='{periodicity}' is not supported. "
            f"Valid values: {_VALID_PERIODICITIES}."
        )
    res_t = _mean_diff_days(time_da.values)
    if res_t == 1  and periodicity == 'daily'   and agg_period == [1]: agg_check = False
    if 8 <= res_t <= 12 and periodicity == 'dekadal' and agg_period == [1]: agg_check = False
    if 28 <= res_t <= 32 and periodicity == 'monthly' and agg_period == [1]: agg_check = False

    if reference_period is None:
        if verbose: print('  ... reference_period not specified, using all provided data...')
        reference_period = [_date_to_year(time_da.values[0]),
                            _date_to_year(time_da.values[-1])]
    _, _, ref_dates = check_period_validity(var, agg_period, reference_period)
    _, agg_freq = _periodicity_metadata(periodicity)

    # Processing the domain in latitude bands when a memory budget or a block count is given
    if not _in_block and (n_blocks is not None or max_memory_gb is not None):
        bands = _plan_blocks(var, var_name, bbox, centred, ref_dates, max_memory_gb, n_blocks, verbose)
        if len(bands) > 1:
            return _tiled_fit(_args, bands, verbose)

    # Resolve the scheduler context. When _scheduler_ctx is provided by an
    # internal caller (e.g. compute_standardized_indicator, which is already
    # inside its own with scheduler_ctx block), use it directly as a no-op
    # so no redundant nested scheduler is created and no spurious log message
    # is printed. For external calls, resolve normally via _resolve_scheduler.
    if _scheduler_ctx is not None:
        scheduler_ctx = _scheduler_ctx
    else:
        scheduler_ctx = _resolve_scheduler(scheduler, ncores, verbose=verbose)

    dist, pars = get_dist(distribution, method)
    fit_pars = pars + (['ks_statistic', 'ks_pvalue', 'ad_statistic', 'ad_pvalue'] if goodness_of_fit else [])

    floc = None; fscale = None
    if distribution == 'gamma': floc = 0
    if distribution == 'beta':  floc = 0; fscale = 1

    # Run within a dask scheduler context
    with scheduler_ctx:
        # Load the data inside the scheduler context so the parallel read
        # executes under the same scheduler that drives the fit. load is forced
        # to True: keeping the data dask-backed through _fit_all_groups causes
        # the processes scheduler to pickle distribution objects and file handles
        # across worker boundaries, which silently produces all-NaN parameters.
        _var_is_path = _is_path_like(var)
        if verbose and _var_is_path: print('  ... loading the data into memory (parallel under scheduler)...')
        var_data = _load_var_data(
            var, var_name=var_name, load=False,
            bbox=bbox, centred=centred, tbox=ref_dates,
            agg_freq=agg_freq, agg_fun=agg_fun,
        )

        # Apply user-supplied chunking; compute adaptive sizes when chunks is None.
        if chunks is None:
            chunks = _default_chunks(var_data, target_mb=target_chunk_mb, min_tiles=2 * _n_workers(ncores))
            if verbose and _var_is_path:
                mb_per_chunk = (chunks['lat'] * chunks['lon'] * len(var_data.time)
                                * np.dtype(var_data.dtype).itemsize) / (1024 * 1024)
                print(f'  ... using adaptive chunks {chunks} '
                      f'(~{mb_per_chunk:.0f} MB per chunk)')
        actual_chunks = {dim: size for dim, size in chunks.items() if dim in var_data.dims}
        if actual_chunks:
            var_data = var_data.chunk(actual_chunks)

        # Load the data in parallel under the active scheduler context.
        # After this point var_data is numpy-backed and safe to pass through
        # groupby.map / map_blocks without cross-process pickling issues.
        var_data = var_data.load()

        if no_negative_values:
            if verbose: print('  ... replacing negative values with zeros...')
            _v = var_data.values
            if not _v.flags.owndata:          # never modify the caller's array in place
                _v = _v.copy(); var_data = var_data.copy(data=_v)
            np.maximum(_v, 0, out=_v, where=~np.isnan(_v))  # negatives -> 0, missing stays missing

        pzero_per_agg = []
        fit_per_agg = []
        for agg_prd in agg_period:
            if verbose: print('  ... processing ' + periodicity + ' aggregation period ' +
                              str(agg_prd).zfill(2) + '...')
            _, cal_date, ref_date = check_period_validity(var, [agg_prd], reference_period)
            var_agg = var_data.sel(time=slice(ref_date[0], ref_date[1]))
            if agg_check:
                if verbose: print('    ... computing the rolling ' + agg_fun + ' over ' + str(agg_prd).zfill(2) + '...')
                var_roll = _rolling_agg(var_agg, agg_prd, agg_fun)
                var_roll = var_roll.sel(time=slice(cal_date[0], cal_date[1]))
            else:
                # No accumulation: still trim the lead-in step that ref_date adds for rolling
                var_roll = var_agg.sel(time=slice(cal_date[0], cal_date[1]))

            # Compute pzero (probability of zero per calendar position)
            if compute_pzero:
                if verbose: print('    ... computing probability of zero...')
                pzero_da = _compute_pzero(var_roll, periodicity, min_value)
            else:
                # Build an all-zeros pzero with the right shape
                pzero_da = xr.zeros_like(_compute_pzero(var_roll, periodicity, min_value))

            # Remove zeros from the fit if requested
            if remove_zeros_fit:
                if verbose: print('    ... removing values <= min_value before fitting...')
                var_for_fit = var_roll.where(var_roll > min_value)
            else:
                var_for_fit = var_roll

            # Fit
            if verbose:
                method_lib = 'lmoments3' if method in ('lmom', 'lmom_ratios') else 'scipy.stats'
                print('    ... fitting via apply_ufunc (' + method_lib + ', method=' + method + ')...')

            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fit_da = _fit_all_groups(
                    var_for_fit, periodicity, dist, pars, fit_pars,
                    method, min_obs_points, floc, fscale, goodness_of_fit,
                    spatial_chunks={d: chunks[d] for d in ('lat', 'lon') if d in chunks},
                )

            pzero_per_agg.append(pzero_da)
            fit_per_agg.append(fit_da)
            del var_agg, var_roll, var_for_fit; gc.collect()

        # Stack along an agg_period axis
        pzero_out = xr.concat(
            pzero_per_agg, dim=pd.Index(agg_period, name='agg_period'), coords=['n_ref']
        )
        fit_out = xr.concat(
            fit_per_agg, dim=pd.Index(agg_period, name='agg_period')
        )

        # Compute the lazy fit graphs under the active scheduler
        if verbose: print('  ... computing fit arrays under the active scheduler...')
        pzero_out, fit_out = dask.compute(pzero_out, fit_out)

        if par_file is None:
            expected_gb = (pzero_out.nbytes + fit_out.nbytes) / (1024 ** 3)
            if verbose and expected_gb > _DRIVER_MEMORY_WARN_GB:
                print(f'  ... WARNING: in-memory return will load '
                      f'~{expected_gb:.1f} GB in the driver. Consider passing '
                      f'par_file=... to stream the output chunk-by-chunk.')
        else:
            if verbose: print('  ... saving the results to ' + par_file)
            _fit_params_to_ncdf(
                var_data, distribution, method, reference_period,
                agg_period, periodicity, pzero_out, fit_out, fit_pars,
                par_file, compute_pzero=compute_pzero, min_value=min_value, author=author, contact=contact, overwrite=overwrite, verbose=verbose,
            )

    if verbose: print('Done computing the ' + distribution + ' parameters')

    if par_file is None:
        ref_period_str = str(reference_period[0]) + '-' + str(reference_period[1])
        return pzero_out, fit_out, ref_period_str
    return None

# Function to convert distribution function parameters to a NetCDF file
def _fit_params_to_ncdf(var, distribution, method, reference_period,
                        agg_period, periodicity, pzero_da, fit_da, fit_pars,
                        par_file, author, contact, compute_pzero=False, min_value=None,
                        overwrite=False, verbose=False):
    """Writes the fitted parameters and pzero to a NetCDF file."""
    if verbose: print('Creating a NetCDF file of the fitted ' + distribution + ' parameters')
    ref_period = str(reference_period[0]) + '-' + str(reference_period[1])

    # Build the output Dataset: pzero + one variable per parameter name
    ds = xr.Dataset()

    # Standardise dimension names
    pzero_renamed = pzero_da.rename({'cal_position': 'time'})
    pzero_renamed.attrs['long_name'] = 'probability of zero'
    pzero_renamed.attrs['units'] = '-'
    pzero_renamed.attrs['cell_methods'] = '-'
    ds['pzero'] = pzero_renamed.drop_vars('n_ref')
    ds['n_ref'] = pzero_renamed['n_ref'].drop_vars('n_ref')
    ds['n_ref'].attrs = {'long_name': 'number of valid values in the reference period', 'units': '1'}

    for pkey in fit_pars:
        ptmp = fit_da.sel(param=pkey).rename({'cal_position': 'time'}).drop_vars('param')
        ptxt = 'distribution fitting parameter'
        if pkey in ('ks_statistic', 'ks_pvalue'):
            ptxt = 'Kolmogorov-Smirnov test for goodness of fit'
        if pkey in ('ad_statistic', 'ad_pvalue'):
            ptxt = 'Anderson-Darling test for goodness of fit'
        ptmp.attrs['long_name'] = distribution + ' ' + ptxt + ' ' + pkey
        ptmp.attrs['units'] = '-'
        ptmp.attrs['cell_methods'] = '-'
        ds[pkey] = ptmp

    ds.attrs['title'] = 'Fitted ' + distribution + ' distribution parameters'
    ds.attrs['frequency'] = periodicity
    ds.attrs['reference_period'] = ref_period
    ds.attrs['agg_period'] = str(agg_period)
    ds.attrs['distribution'] = distribution
    ds.attrs['method'] = method
    ds.attrs['compute_pzero'] = str(bool(compute_pzero))
    ds.attrs['min_value'] = float(min_value)
    if author is not None: ds.attrs['author'] = author
    if contact is not None: ds.attrs['contact'] = contact
    ds.attrs['observation'] = ('Distribution fitting computed using Python scipy.stats / '
                               'lmoments3 with method ' + method)
    from . import __version__
    ds.attrs['source'] = 'xnc-drought ' + __version__

    # Writing with xnc-tools: zlib level 5, float32, CF coordinate attributes, history line
    if verbose: print('  ... writing to disk...')
    write_nc_xr(ds, par_file, complevel=5, dtype='float32', overwrite=overwrite)
    if verbose: print('NetCDF file "' + par_file + '" saved to disk')
    ds.close()

# Function to compute a generic standardized indicator, such as SPI or SPEI, over a rolling sum agg_period
def compute_standardized_indicator(
    var=None,
    var_name=None,
    distribution=None,
    method=None,
    computation_period=None,
    periodicity=None,
    agg_period=None,
    agg_fun=None,
    bound_extremes=False,
    no_negative_values=False,
    compute_pzero=False,
    remove_zeros_fit=False,
    min_value=-9999,
    min_obs_points=20,
    goodness_of_fit=False,
    bbox=None,
    centred=None,
    centered=None,
    par_file=None,
    reference_period=None,
    indicator_varname=None,
    indicator_longname=None,
    out_file=None,
    overwrite=False,
    chunks=None,
    target_chunk_mb=None,
    ncores=None,
    scheduler='auto',
    author=None,
    contact=None,
    return_params=False,
    max_memory_gb=None,
    n_blocks=None,
    verbose=False,
    pzero_method='empirical',
    _in_block=False,
):
    """
    Generic engine for standardised drought indicators (SPI, SPEI, SSMI, SQI).
    :param var: file path | list of paths | xr.DataArray | xr.Dataset.
    :param var_name: string of the name of the array (variable) of var_file
    :param distribution: string for scipy.stats distribution name for the fitting/transform computation
    :param method: string for fitting method, default is 'lmom', other options are 'MLE' (Maximum Likelihood Estimate); 'MM' (Method of Moments)
    :param computation_period: list of numeric values for the initial and final years for computation of the standardized index [iyear,fyear]
    :param periodicity: string for the periodicity in which agg_period operates, valid values are 'monthly', 'dekadal', or 'daily'
    :param agg_period: list of numeric values for which each sliding roll operator will perform, if None then not used
    :param agg_fun: string for specifying the function in which to aggregate the data in agg_period
    :param bound_extremes: numeric specifying if the final normalized results should be bounded between -bound_extremes and +bound_extremes, if False not applied
    :param no_negative_values: boolean for removing negative values from var_file
    :param compute_pzero: boolean for computing zero-related probability
    :param remove_zeros_fit: boolean for first removing zeros during the fit procedure
    :param min_value: numeric for setting a minimum value for fitting a distribution function over scale accumulations
    :param min_obs_points: integer for minimum number of (non-zero) observation points in the reference period to calculate the fitting parameters
    :param goodness_of_fit: boolean, if True will add goodness_of_fit metrics to the results
    :param bbox: list of numeric value for setting the bounding box area of interest, as in [lon1, lon2, lat1, lat2]
    :param centred: None, 'atlantic' (-180..180) or 'pacific' (0..360): re-centres the longitudes of the input before bbox is applied, as in xnc_tools.read_nc_xr, so that e.g. a domain crossing Greenwich can be selected from 0..360 data; outputs use the re-centred convention
    :param centered: alias of centred
    :param par_file: string; path of a parameter file written by fit_dist_params, read instead of fitting the distribution (reference_period is then taken from the file); if None the parameters are fitted on reference_period during the call
    :param reference_period: list of numeric values for the initial and final years that are desired for calibration of the fitting procedure [iyear,fyear]
    :param indicator_varname: string for the output variable name of the computed standardized index
    :param indicator_longname: string for the output longname of the computed standardized index
    :param out_file: string specifying the name of the output NetCDF file to be generated, if None returns a tuple object;
                     one file per agg_period is written, named by inserting '_<indicator_varname><agg_period:02d>' before '.nc'
    :param overwrite: boolean; if False (default) an existing output file raises FileExistsError instead of being replaced
    :param chunks: dict for dask chunking; applied only to numpy-backed inputs; None value triggers adaptive chunking via target_chunk_mb (see below). For dask-backed inputs, the existing chunks are preserved unless explicitly overridden.
    :param target_chunk_mb: target chunk size in MB for the adaptive chunking heuristic (used only when chunks is None). Defaults to _DEFAULT_TARGET_CHUNK_MB (1024 MB).
    :param ncores: integer setting the dask worker count for the local processes scheduler (via dask.config.set). Ignored when a global dask.distributed.Client is active or when scheduler='distributed'.
    :param scheduler: 'auto' (default; defer to a global distributed.Client if one is active, otherwise use a local processes scheduler with ncores workers), 
                      'local' (force the local processes scheduler), or 
                      'distributed' (require a global distributed.Client).
    :param author: optional string written as the 'author' global attribute of the output (default None: omitted)
    :param contact: optional string written as the 'contact' global attribute of the output (default None: omitted)
    :param return_params: if True, return (si_tuple, params_tuple) where each params element is a dict {'pzero': xr.DataArray, 'dist_fit': xr.DataArray, 'ref_period': str}
    :param max_memory_gb: optional float; split the domain into latitude bands processed one after the other so that the
                          estimated peak memory stays below this value (about 13 times the input size of a band)
    :param n_blocks: optional integer; number of latitude bands to process one after the other (overrides max_memory_gb)
    :param verbose: boolean to control verbosity of informative output
    :param pzero_method: string; probability given to totals <= min_value when compute_pzero=True. 'empirical' (default) gives them the
                         probability of zero p0, the upper edge of the zero class, and -inf where the reference period has no zero.
                         'centre_of_mass' gives them min((n0 + 1) / (2 * (n + 1)), H(min_value)), with n0 zeros in n valid reference
                         values and H the mixed distribution: the centre of the zero class, capped so that a zero never ranks above
                         a non-zero total. Non-zero totals are the same with both methods
    :return: if out_file is None return the xr.DataArrays of the computed standardized index.
             If out_file is given: writes to disk and returns None.
    """
    _args = dict(locals())
    if var is None:
        raise ValueError("compute_standardized_indicator: `var` must be provided.")
    centred = resolve_centred(centred, centered)
    if author is None: author = _DEFAULT_AUTHOR
    if contact is None: contact = _DEFAULT_CONTACT
    if indicator_varname is None: indicator_varname = 'si_' + (var_name or 'var')
    if indicator_longname is None: indicator_longname = 'Standardized Index_' + (var_name or 'var')

    if verbose: print('Computing the ' + indicator_longname)

    if agg_fun is not None and agg_fun not in _VALID_AGG_FUNS:
        raise ValueError(
            f"agg_fun='{agg_fun}' is not supported. Valid values: {_VALID_AGG_FUNS}."
        )

    if pzero_method not in _VALID_PZERO_METHODS:
        raise ValueError(
            f"pzero_method='{pzero_method}' is not supported. Valid values: {_VALID_PZERO_METHODS}."
        )
    if pzero_method == 'centre_of_mass' and not compute_pzero:
        raise ValueError("pzero_method='centre_of_mass' needs compute_pzero=True: without it there is no zero class to place.")

    dist, pars = get_dist(distribution, method)

    time_da = _get_time_axis(var)
    agg_check = True
    if agg_period is None:
        agg_period = [1]; agg_check = False; agg_fun = None
    if periodicity is not None and agg_fun is None and agg_period != [1]:
        raise ValueError(
            "compute_standardized_indicator: periodicity is set and agg_period > 1, "
            "but agg_fun is None. Please provide an agg_fun (e.g. 'sum')."
        )
    if periodicity is None:
        if verbose: print('  ... guessing periodicity from the provided data...')
        periodicity = _infer_periodicity(time_da, verbose=verbose)
    if periodicity not in _VALID_PERIODICITIES:
        raise ValueError(
            f"periodicity='{periodicity}' is not supported. "
            f"Valid values: {_VALID_PERIODICITIES}."
        )
    res_t = _mean_diff_days(time_da.values)
    if res_t == 1  and periodicity == 'daily'   and agg_period == [1]: agg_check = False
    if 8 <= res_t <= 12 and periodicity == 'dekadal' and agg_period == [1]: agg_check = False
    if 28 <= res_t <= 32 and periodicity == 'monthly' and agg_period == [1]: agg_check = False

    if computation_period is None:
        if verbose: print('  ... computation_period not specified, using all provided data...')
        computation_period = [_date_to_year(time_da.values[0]),
                              _date_to_year(time_da.values[-1])]
    # Auto-detect reference_period as well
    if reference_period is None:
        reference_period = [_date_to_year(time_da.values[0]),
                            _date_to_year(time_da.values[-1])]
    _, _, ref_dates = check_period_validity(var, agg_period, computation_period)
    _, agg_freq = _periodicity_metadata(periodicity)
    # When fitting in this call, load the reference period too (it may extend
    # beyond the computation period); ISO date strings compare chronologically
    load_dates = list(ref_dates)
    if par_file is None:
        _, _, fit_dates = check_period_validity(var, agg_period, reference_period)
        load_dates = [min(ref_dates[0], fit_dates[0]), max(ref_dates[1], fit_dates[1])]

    # Processing the domain in latitude bands when a memory budget or a block count is given
    if not _in_block and (n_blocks is not None or max_memory_gb is not None):
        bands = _plan_blocks(var, var_name, bbox, centred, load_dates, max_memory_gb, n_blocks, verbose)
        if len(bands) > 1:
            return _tiled_compute(_args, bands, indicator_varname, verbose)

    # Resolve the scheduler context: defer to a global distributed.Client when
    # present (scheduler='auto'); otherwise use a local processes scheduler
    # with ncores workers. Raises if scheduler='distributed' but no client.
    scheduler_ctx = _resolve_scheduler(scheduler, ncores, verbose=verbose)

    si_results = []
    params_results = []

    # Run within a dask scheduler context if ncores is requested
    with scheduler_ctx:
        # Load the data inside the scheduler context so the parallel read
        # executes under the same scheduler that drives the transform. load is
        # forced to True for the same reason as in fit_dist_params: keeping
        # the data dask-backed causes the processes scheduler to pickle file
        # handles across worker boundaries, silently producing all-NaN output.
        if verbose: print('  ... loading the data into memory (parallel under scheduler)...')
        var_data = _load_var_data(
            var, var_name=var_name, load=False,
            bbox=bbox, centred=centred, tbox=load_dates,
            agg_freq=agg_freq, agg_fun=agg_fun,
        )

        # Apply user-supplied chunking; compute adaptive sizes when chunks is None.
        if chunks is None:
            chunks = _default_chunks(var_data, target_mb=target_chunk_mb)
            if verbose:
                mb_per_chunk = (chunks['lat'] * chunks['lon'] * len(var_data.time)
                                * np.dtype(var_data.dtype).itemsize) / (1024 * 1024)
                print(f'  ... using adaptive chunks {chunks} '
                      f'(~{mb_per_chunk:.0f} MB per chunk)')
        actual_chunks = {dim: size for dim, size in chunks.items() if dim in var_data.dims}
        if actual_chunks:
            var_data = var_data.chunk(actual_chunks)

        # Load in parallel under the active scheduler context.
        var_data = var_data.load()

        if no_negative_values:
            _v = var_data.values
            if not _v.flags.owndata:          # never modify the caller's array in place
                _v = _v.copy(); var_data = var_data.copy(data=_v)
            np.maximum(_v, 0, out=_v, where=~np.isnan(_v))  # negatives -> 0, missing stays missing

        for agg_prd in agg_period:
            # Obtain fitted parameters: either from disk or by computing now
            if par_file is None:
                if verbose: print('  ... computing the fitted ' + distribution + ' parameters')
                reference_period_r, _, _ = check_period_validity(var_data, [agg_prd], reference_period)
                pzero_da, fit_da, ref_period = fit_dist_params(
                    var=var_data, var_name=var_name,
                    distribution=distribution, method=method,
                    reference_period=reference_period_r,
                    periodicity=periodicity, agg_period=[agg_prd],
                    agg_fun=agg_fun,    # rolling accumulation over agg_prd; var_data is already at the periodicity
                    no_negative_values=False,   # already applied to var_data above
                    compute_pzero=compute_pzero,
                    remove_zeros_fit=remove_zeros_fit,
                    min_value=min_value, min_obs_points=min_obs_points,
                    goodness_of_fit=goodness_of_fit,
                    bbox=None,          # var_data already spatially sliced
                    par_file=par_file,
                    overwrite=overwrite,
                    chunks=None,        # var_data already chunked/loaded
                    target_chunk_mb=None,
                    ncores=ncores, scheduler=scheduler,
                    _scheduler_ctx=_noop_ctx(),  # scheduler already active in caller
                    author=author, contact=contact, verbose=verbose,
                )
                # Squeeze out the trailing agg_period axis
                pzero_da = pzero_da.isel(agg_period=0, drop=True)
                fit_da = fit_da.isel(agg_period=0, drop=True)
            else:
                if verbose: print('  ... reading the pre-computed fitted ' + distribution +' parameters from file ' + par_file)
                pars_ds = read_nc_xr(par_file, bbox=bbox, centred=centred, decode_time=True, load=True, engine='h5netcdf')
                # Rebuild pzero_da and fit_da from the on-disk variables
                pzero_da = pars_ds['pzero'].sel(agg_period=agg_prd, drop=True).rename({'time': 'cal_position'})
                fit_arrays = [pars_ds[p].sel(agg_period=agg_prd, drop=True).rename({'time': 'cal_position'}).expand_dims(param=[p])
                              for p in pars if p in pars_ds.data_vars]
                fit_da = xr.concat(fit_arrays, dim='param')
                ref_period = pars_ds.attrs['reference_period']
                if 'n_ref' in pars_ds:
                    pzero_da = pzero_da.assign_coords(
                        n_ref=pars_ds['n_ref'].sel(agg_period=agg_prd, drop=True).rename({'time': 'cal_position'}))
                if pzero_method == 'centre_of_mass':
                    _check_par_file_zeros(pars_ds, par_file, min_value)
                pars_ds.close()

            # Restrict the computation to the requested computation_period
            if verbose: print('  ... processing aggregation period ' + str(agg_prd).zfill(2) +
                              ' ' + periodicity + '...')
            _, cal_date, ref_date = check_period_validity(var, [agg_prd], computation_period)
            var_agg = var_data.sel(time=slice(ref_date[0], ref_date[1]))
            if agg_check:
                if verbose: print('    ... computing the rolling ' + agg_fun +
                                  ' over ' + str(agg_prd).zfill(2) + '...')
                var_roll = _rolling_agg(var_agg, agg_prd, agg_fun)
                var_roll = var_roll.sel(time=slice(cal_date[0], cal_date[1]))
            else:
                # No accumulation: still trim the lead-in step that ref_date adds for rolling
                var_roll = var_agg.sel(time=slice(cal_date[0], cal_date[1]))

            # Align params to var_roll's time axis using the calendar coordinate
            var_roll_cal = _attach_cal_position(var_roll, periodicity)
            # fit_da_for_cdf: drop the GoF rows so dist.cdf doesn't see unexpected kwargs
            fit_da_for_cdf = fit_da.sel(param=[p for p in pars if p in fit_da.param.values])

            # The .sel() with a per-timestep cal_position coordinate is a
            # pointwise index that expands the compact
            # (cal_position<=366, param, lat, lon) parameter array up to the
            # full (time, param, lat, lon) computation-period length. For a
            # global multi-decade run that single array is hundreds of GB.
            # On numpy-backed inputs .sel() materialises it eagerly -> OOM.
            # Chunk the COMPACT arrays spatially BEFORE the .sel() so the
            # time-expansion is a lazy dask operation; apply_ufunc then streams
            # over spatial tiles, with peak memory bounded by one tile.
            zc_chunks = _default_chunks(var_roll, target_mb=target_chunk_mb, min_tiles=2 * _n_workers(ncores))
            spatial_chunks = {'lat': zc_chunks['lat'], 'lon': zc_chunks['lon']}
            fit_da_chunked = fit_da_for_cdf.chunk({'param': -1, **spatial_chunks})
            pzero_da_chunked = pzero_da.drop_vars('n_ref', errors='ignore').chunk(spatial_chunks)

            # Pointwise reindex along time using cal_position as the key.
            # Operands are dask-backed, so the expansion stays lazy.
            params_aligned = fit_da_chunked.sel(
                cal_position=var_roll_cal.cal_position).chunk({'time': -1})
            pzero_aligned = pzero_da_chunked.sel(
                cal_position=var_roll_cal.cal_position).chunk({'time': -1})
            var_roll_c = var_roll.chunk({'time': -1, **spatial_chunks})
            # Centre of the zero class, aligned like pzero (None: zeros take pzero)
            zero_centre = None
            if pzero_method == 'centre_of_mass':
                zero_centre = _zero_class_centre(pzero_da).chunk(spatial_chunks).sel(
                    cal_position=var_roll_cal.cal_position).chunk({'time': -1})
            if verbose:
                mb = (zc_chunks['lat'] * zc_chunks['lon'] * len(var_roll.time)
                      * 4) / (1024 * 1024)
                print(f'    ... z-score streaming over spatial chunks '
                      f'{spatial_chunks} (~{mb:.0f} MB per chunk)')

            # Compute z-scores
            if verbose: print('    ... computing the '+indicator_varname+' '+str(agg_prd).zfill(2)+' via apply_ufunc...')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                si_da = _cdf_to_zscore(
                    var_roll_c, params_aligned, pzero_aligned,
                    dist, distribution, list(fit_da_for_cdf.param.values),
                    compute_pzero, bound_extremes,
                    zero_centre=zero_centre, min_value=min_value,
                )
                if verbose: print('    ... triggering dask computation...')
                si_da = si_da.compute()

            # Build the output Dataset
            with xr.set_options(keep_attrs=True):
                si_da = si_da.rename(indicator_varname)
                si_da.attrs['units'] = '-'
                si_da.attrs['long_name'] = (
                    indicator_longname + ' - ' + periodicity + ' ' + str(agg_prd).zfill(2)
                )
                si_ds = si_da.to_dataset(name=indicator_varname)

            si_ds.attrs['title'] = (indicator_varname+' '+str(agg_prd).zfill(2)+' - Computed from fitted '+distribution+' distribution parameters, method '+method)
            si_ds.attrs['frequency'] = periodicity
            si_ds.attrs['reference_period'] = ref_period
            si_ds.attrs['agg_prd'] = str(agg_prd).zfill(2)
            si_ds.attrs['distribution'] = distribution
            si_ds.attrs['method'] = method
            if compute_pzero: si_ds.attrs['pzero_method'] = pzero_method
            if author is not None: si_ds.attrs['author'] = author
            if contact is not None: si_ds.attrs['contact'] = contact
            si_ds.attrs['observation'] = 'Standardization procedure computed using xr.apply_ufunc + dask'
            from . import __version__
            si_ds.attrs['source'] = 'xnc-drought ' + __version__

            if out_file is None:
                si_results.append(si_ds)
                if return_params:
                    params_results.append({'pzero': pzero_da, 'dist_fit': fit_da, 'ref_period': ref_period})
            else:
                si_ds['time'] = si_ds['time'].dt.round('s')
                si_ds['time'].attrs['standard_name'] = 'time'
                si_ds['time'].attrs['long_name'] = 'time'
                si_ds['time'].attrs['axis'] = 'T'
                # Drop cal_position so it does not leak into the output file
                si_ds = si_ds.drop_vars('cal_position', errors='ignore')
                # Ensure lon/lat carry full CF attributes required by CDO remapping.
                if 'lon' in si_ds.coords:
                    si_ds['lon'].attrs.update({'standard_name': 'longitude', 'units': 'degrees_east', 'axis': 'X'})
                if 'lat' in si_ds.coords:
                    si_ds['lat'].attrs.update({'standard_name': 'latitude', 'units': 'degrees_north', 'axis': 'Y'})
                out_file_name = _out_name(out_file, indicator_varname, agg_prd)
                if verbose: print('    ... saving the results to disk...')
                # Writing with xnc-tools: zlib level 5, float32, int64 seconds since 1970 on the time axis
                write_nc_xr(si_ds, out_file_name, complevel=5, dtype='float32',
                            time_units='seconds since 1970-01-01 00:00:00', overwrite=overwrite)
                if verbose: print('NetCDF file "' + out_file_name + '" saved to disk')
                del si_ds
            del var_agg, var_roll, var_roll_c, params_aligned, pzero_aligned, si_da; gc.collect()

    if out_file is None:
        if return_params:
            return tuple(si_results), tuple(params_results)
        return tuple(si_results)
    return None

# --------------------------------------------------------------------------------
# Processing in latitude bands (bounded memory)
# --------------------------------------------------------------------------------
# Measured peak memory (driver and workers) per byte of float32 input in the load window
_MEMORY_FACTOR = 13.0

# Function to split the domain into latitude bands
def _plan_blocks(var, var_name, bbox, centred, tbox, max_memory_gb, n_blocks, verbose=False):
    """
    Returns a list of [lon1, lon2, lat1, lat2] bounding boxes, one per latitude band,
    covering the cells of the (bbox-subset, re-centred) domain exactly once.
    The number of bands is n_blocks, or the smallest number for which
    _MEMORY_FACTOR x (time x lat x lon x 4 bytes of one band) <= max_memory_gb.
    """
    da = _load_var_data(var, var_name=var_name, load=False, bbox=bbox, tbox=tbox, centred=centred)
    lat = np.sort(np.asarray(da['lat'].values, dtype='float64'))
    lon = np.asarray(da['lon'].values, dtype='float64')
    if n_blocks is None:
        gb = da.sizes['time'] * lat.size * lon.size * 4 / 1e9
        n_blocks = int(np.ceil(_MEMORY_FACTOR * gb / float(max_memory_gb)))
        if verbose: print(f'  ... input of ~{gb:.2f} GB, estimated peak ~{_MEMORY_FACTOR * gb:.1f} GB: '
                          f'{max(1, n_blocks)} latitude band(s) for a budget of {max_memory_gb} GB')
    n_blocks = max(1, min(int(n_blocks), lat.size))
    lon_bounds = [float(bbox[0]), float(bbox[1])] if bbox is not None else [float(lon.min()), float(lon.max())]
    eps = 1e-6
    return [lon_bounds + [float(lat[idx[0]]) - eps, float(lat[idx[-1]]) + eps]
            for idx in np.array_split(np.arange(lat.size), n_blocks)]

# Function to name the output file of one accumulation period
def _out_name(out_file, varname, agg_prd):
    """'<dir>/spi.nc' -> '<dir>/spi_spi03.nc': only the file extension is replaced."""
    root, ext = os.path.splitext(out_file)
    return root + '_' + varname + str(agg_prd).zfill(2) + (ext or '.nc')

# Function to run compute_standardized_indicator band by band
def _tiled_compute(args, bands, indicator_varname, verbose=False):
    """
    Runs compute_standardized_indicator on each latitude band. With out_file, each
    band is written to <out_file stem>_blocks/ (a '.done' marker makes reruns skip
    finished bands) and the bands are merged into the final files, then the
    block folder is removed. Without out_file, the bands are joined in memory.
    """
    import shutil
    agg_period = args['agg_period'] or [1]
    out_file = args['out_file']
    base = dict(args, n_blocks=None, max_memory_gb=None, _in_block=True)
    if out_file is None:
        parts = []
        for b, band in enumerate(bands):
            if verbose: print(f'Latitude band {b + 1}/{len(bands)}: {band}')
            parts.append(compute_standardized_indicator(**dict(base, bbox=band)))
            gc.collect()
        if args['return_params']:
            si = tuple(xr.concat([p[0][i] for p in parts], dim='lat') for i in range(len(agg_period)))
            pr = tuple({'pzero': xr.concat([p[1][i]['pzero'] for p in parts], dim='lat'),
                        'dist_fit': xr.concat([p[1][i]['dist_fit'] for p in parts], dim='lat'),
                        'ref_period': parts[0][1][i]['ref_period']} for i in range(len(agg_period)))
            return si, pr
        return tuple(xr.concat([p[i] for p in parts], dim='lat') for i in range(len(agg_period)))
    finals = [_out_name(out_file, indicator_varname, k) for k in agg_period]
    if not args['overwrite']:
        for f in finals:
            if os.path.exists(f):
                raise FileExistsError(f"'{f}' already exists. Pass overwrite=True to replace it.")
    tmp = os.path.splitext(out_file)[0] + '_blocks'
    os.makedirs(tmp, exist_ok=True)
    for b, band in enumerate(bands):
        stem = os.path.join(tmp, f'block{b:04d}.nc')
        if os.path.exists(stem + '.done'):
            if verbose: print(f'Latitude band {b + 1}/{len(bands)}: already done, skipped')
            continue
        if verbose: print(f'Latitude band {b + 1}/{len(bands)}: {band}')
        compute_standardized_indicator(**dict(base, bbox=band, out_file=stem, overwrite=True, return_params=False))
        open(stem + '.done', 'w').close()
        gc.collect()
    for k, final in zip(agg_period, finals):
        files = [_out_name(os.path.join(tmp, f'block{b:04d}.nc'), indicator_varname, k) for b in range(len(bands))]
        with xr.open_mfdataset(files, combine='nested', concat_dim='lat', engine='h5netcdf') as ds:
            if verbose: print('  ... merging the bands into ' + final)
            write_nc_xr(ds, final, complevel=5, dtype='float32', time_units='seconds since 1970-01-01 00:00:00',
                        overwrite=args['overwrite'], history=False)
    shutil.rmtree(tmp)
    return None

# Function to run fit_dist_params band by band
def _tiled_fit(args, bands, verbose=False):
    """
    Runs fit_dist_params on each latitude band and joins the parameters, in memory
    or, with par_file, through per-band files in <par_file stem>_blocks/ merged at the end.
    """
    import shutil
    par_file = args['par_file']
    base = dict(args, n_blocks=None, max_memory_gb=None, _in_block=True)
    if par_file is None:
        parts = []
        for b, band in enumerate(bands):
            if verbose: print(f'Latitude band {b + 1}/{len(bands)}: {band}')
            parts.append(fit_dist_params(**dict(base, bbox=band)))
        return (xr.concat([p[0] for p in parts], dim='lat'),
                xr.concat([p[1] for p in parts], dim='lat'), parts[0][2])
    if os.path.exists(par_file) and not args['overwrite']:
        raise FileExistsError(f"'{par_file}' already exists. Pass overwrite=True to replace it.")
    tmp = os.path.splitext(par_file)[0] + '_blocks'
    os.makedirs(tmp, exist_ok=True)
    files = []
    for b, band in enumerate(bands):
        f = os.path.join(tmp, f'block{b:04d}.nc'); files.append(f)
        if os.path.exists(f + '.done'):
            continue
        if verbose: print(f'Latitude band {b + 1}/{len(bands)}: {band}')
        fit_dist_params(**dict(base, bbox=band, par_file=f, overwrite=True))
        open(f + '.done', 'w').close()
    with xr.open_mfdataset(files, combine='nested', concat_dim='lat', engine='h5netcdf') as ds:
        write_nc_xr(ds, par_file, complevel=5, dtype='float32', overwrite=args['overwrite'], history=False)
    shutil.rmtree(tmp)
    return None

# --------------------------------------------------------------------------------
# HPC / multi-node scheduler helpers
# --------------------------------------------------------------------------------
def _has_active_distributed_client():
    """
    Returns True if a global dask.distributed.Client is currently active.

    Used to gate the streaming-write path (to_netcdf(compute=False)) on the
    scheduler type. The local 'processes' scheduler cannot pickle netCDF4
    file handles across worker processes, so streaming writes only work
    when a distributed.Client is in charge of the graph execution. Under
    any non-distributed scheduler the caller must load the array
    in the driver first and use the eager to_netcdf path.
    """
    try:
        distributed.get_client()
        return True
    except ValueError:
        return False

def _resolve_scheduler(scheduler, ncores, verbose=False):
    """
    Resolves the (scheduler, ncores) pair into a dask scheduler context.

    :param scheduler: string, one of 'auto', 'local', 'distributed' (see _VALID_SCHEDULERS).
        'auto' defers to a global distributed.Client if one exists, otherwise uses a local
        processes scheduler with ncores workers; 'local' forces a local processes scheduler
        even if a global distributed.Client is active (meant for deterministic tests);
        'distributed' requires a global distributed.Client and raises if absent
    :param ncores: integer or None, number of processes for the local scheduler; ignored when
        a global distributed client is in use
    :param verbose: boolean, if True prints which scheduler path was taken
    :return: a context manager (dask.config.set(...) or _noop_ctx())
    """
    if scheduler not in _VALID_SCHEDULERS:
        raise ValueError(
            f"scheduler={scheduler!r} is not supported. "
            f"Valid values: {_VALID_SCHEDULERS}."
        )

    # Detect whether a global distributed.Client is active
    try:
        distributed.get_client()
        has_global_client = True
    except ValueError:
        has_global_client = False

    if scheduler == 'auto':
        if has_global_client:
            if ncores is not None:
                warnings.warn(
                    "A global dask.distributed.Client is active but ncores was "
                    "also passed. The global client will be used and ncores is "
                    "ignored. To silence this warning, pass ncores=None (or use "
                    "scheduler='distributed' explicitly).",
                    DeprecationWarning, stacklevel=3,
                )
            if verbose: print('  ... using the active global distributed.Client')
            return _noop_ctx()
        if verbose: print(f'  ... using a local processes scheduler with ncores={ncores or 1}')
        return get_dask_client(ncores=ncores, cluster_type='local')

    if scheduler == 'distributed':
        if not has_global_client:
            raise RuntimeError(
                "scheduler='distributed' requires an active global "
                "dask.distributed.Client. None was detected. Either start one "
                "before the call (e.g. via dask_jobqueue, dask-mpi, or "
                "get_dask_client(cluster_type='slurm', ...)), or use "
                "scheduler='auto'."
            )
        if verbose: print('  ... using the active global distributed.Client (scheduler=\'distributed\')')
        return _noop_ctx()

    # scheduler == 'local'
    if has_global_client and verbose:
        print('  ... WARNING: scheduler=\'local\' forces a local processes scheduler '
              'even though a global distributed.Client is active.')
    return get_dask_client(ncores=ncores, cluster_type='local')

def get_dask_client(ncores=None, cluster_type='local', **cluster_kwargs):
    """
    Returns a dask scheduler context for local or HPC execution.

    Auto-detection: if a global ``dask.distributed.Client`` is already active (created by the
    user, by dask-jobqueue, or by dask-mpi), this function returns a no-op
    context manager regardless of ``cluster_type`` or ``ncores`` -- the
    existing client is never overridden. This protects against silently
    bypassing a distributed scheduler when the engine is called with
    ``ncores=<int>`` after the user has already set up a cluster.

    :param ncores: integer or None, number of processes for the local scheduler; ignored when a
        global distributed client is detected, or when cluster_type != 'local'
    :param cluster_type: string; 'local' (single node, dask.config.set(scheduler='processes')),
        'distributed' (assumes a global dask.distributed Client is already active, e.g. set up by
        dask-jobqueue or dask-mpi outside this function, and returns _noop_ctx()) or 'slurm'
        (creates a dask_jobqueue.SLURMCluster, scales it and creates a distributed.Client;
        requires dask-jobqueue; pass cluster_kwargs e.g. cores=16, memory='64GB',
        walltime='02:00:00', n_jobs=4)
    :param cluster_kwargs: keyword arguments passed to the SLURMCluster constructor when
        cluster_type='slurm'
    :return: a dask.config.set context manager or _noop_ctx()
    """
    # Auto-detect: if a global distributed client is active, never override it
    try:
        distributed.get_client()
        return _noop_ctx()
    except ValueError:
        # No global client; fall through to the explicit cluster_type logic
        pass

    if cluster_type == 'local':
        if ncores is None: ncores = 1
        return dask.config.set(scheduler='processes', num_workers=ncores)
    elif cluster_type == 'distributed':
        # cluster_type='distributed' but no global client was detected above:
        # the caller asked for a distributed scheduler but did not set one up.
        raise RuntimeError(
            "cluster_type='distributed' requires an active global "
            "dask.distributed.Client. None was detected. Either start one "
            "outside this call (e.g. via dask_jobqueue or dask-mpi), or pass "
            "cluster_type='slurm' to have this function create one."
        )
    elif cluster_type == 'slurm':
        try:
            from dask_jobqueue import SLURMCluster
        except ImportError:
            raise ImportError(
                "dask-jobqueue is required for cluster_type='slurm'. "
                "Install with: pip install dask-jobqueue"
            )
        cluster = SLURMCluster(**cluster_kwargs)
        n_jobs = cluster_kwargs.get('n_jobs', 1)
        cluster.scale(jobs=n_jobs)
        distributed.Client(cluster)
        return _noop_ctx()  # client is global; no context manager needed
    else:
        raise ValueError(f"Unknown cluster_type: {cluster_type!r}. "
                         "Valid values: 'local', 'distributed', 'slurm'.")

# --------------------------------------------------------------------------------
# Auxiliary functions and classes
# --------------------------------------------------------------------------------
# Classes
class _noop_ctx:
    """No-op context manager (used when ncores is None)."""
    def __enter__(self): return self
    def __exit__(self, *args): return False

# Function to check if object is a string path or pathlib.Path
def _is_path_like(obj):
    """True if obj is a string path, list of paths, or pathlib.Path."""
    if isinstance(obj, (str, os.PathLike)):
        return True
    if isinstance(obj, list) and obj and all(isinstance(x, (str, os.PathLike)) for x in obj):
        return True
    return False

# Function to load the data from a string path or in-memory DataArray
def _load_var_data(var_input, var_name=None,
                   load=False, bbox=None, tbox=None,
                   agg_freq=None, agg_fun=None, centred=None):
    """
    Loads variable data from a file path, list of paths, or in-memory DataArray /
    Dataset. Returns a DataArray. Inputs from files are returned dask-backed
    (chunked='auto') unless `load=True` is set.
    Temporal aggregation to agg_freq is applied only when the data are not
    already at that time step (so monthly, dekadal or daily inputs keep their
    own timestamps), and sums/counts of all-missing periods stay missing.
    """
    if agg_freq is not None and agg_fun is not None:
        if _at_time_step(_get_time_axis(var_input, var_name), agg_freq):
            agg_freq = None; agg_fun = None
    min_count = 1 if agg_fun in ('sum', 'count') else None
    if _is_path_like(var_input):
        ds = read_nc_xr(
            var_input,
            bbox=bbox, tbox=tbox, centred=centred,
            agg_freq=agg_freq, agg_fun=agg_fun, min_count=min_count,
            decode_time=True, load=load, engine='h5netcdf', 
        )
        if var_name is None:
            raise ValueError("var_name is required when reading from a file path.")
        return ds[var_name]
    elif isinstance(var_input, xr.DataArray):
        da = var_input
        if centred is not None and 'lon' in da.dims:
            # Re-centring the longitudes as xnc_tools.read_nc_xr does, keeping the attributes
            lon = da['lon']
            new = ((lon + 180) % 360) - 180 if centred == 'atlantic' else lon % 360
            da = da.assign_coords(lon=new.assign_attrs(lon.attrs)).sortby('lon')
        if bbox is not None and 'lat' in da.dims and 'lon' in da.dims:
            da = da.sel(lat=slice(bbox[2], bbox[3]), lon=slice(bbox[0], bbox[1]))
        if tbox is not None and 'time' in da.dims:
            da = da.sel(time=slice(tbox[0], tbox[1]))
        if agg_freq is not None and agg_fun is not None:
            if agg_freq == 'dekad':
                from xnc_tools.readnc import _aggregate_dekad
                da = _aggregate_dekad(da.to_dataset(name='_v'), agg_fun=agg_fun, min_count=min_count)['_v']
            else:
                resampled = da.resample(time=agg_freq)
                if min_count is not None:
                    da = getattr(resampled, agg_fun)(min_count=min_count)
                else:
                    da = getattr(resampled, agg_fun)()
        if load:
            da = da.load()
        return da
    elif isinstance(var_input, xr.Dataset):
        if var_name is None:
            raise ValueError("var_name is required when passing an xr.Dataset.")
        return _load_var_data(var_input[var_name], var_name=None,
                              load=load, bbox=bbox, tbox=tbox, centred=centred,
                              agg_freq=agg_freq, agg_fun=agg_fun)
    else:
        raise TypeError(
            f"var must be a file path, list of paths, xr.DataArray, or xr.Dataset; "
            f"got {type(var_input).__name__}."
        )

# Function to check whether a time axis is already at the time step of agg_freq
def _at_time_step(time_da, agg_freq):
    """True if the mean spacing of time_da matches agg_freq ('D', 'dekad', 'MS'/'ME')."""
    res_t = _mean_diff_days(time_da.values)
    if agg_freq == 'D':            return res_t == 1
    if agg_freq == 'dekad':        return 8 <= res_t <= 12
    if agg_freq in ('MS', 'ME'):   return 28 <= res_t <= 32
    return False

# Function to get the time coordinate of var_input
def _get_time_axis(var_input, var_name=None):
    """Returns the time coordinate of var_input without loading the data."""
    if _is_path_like(var_input):
        ds = read_nc_xr(var_input, decode_time=True, load=False, engine='h5netcdf')
        return ds['time']
    elif isinstance(var_input, (xr.DataArray, xr.Dataset)):
        return var_input['time']
    else:
        raise TypeError(f"Unsupported var type: {type(var_input).__name__}.")

# Function to build a target date in the same calendar/type as time_vals
def _build_target_date(year, month, day, time_vals):
    """Builds a target date in the same calendar/type as time_vals[0]."""
    sample = time_vals[0]
    if isinstance(sample, np.datetime64):
        return np.datetime64(f"{year:04d}-{month:02d}-{day:02d}", 'D')
    return type(sample)(year, month, day)

# Function to build an end-of-year date that is valid in the calendar of time_vals
def _build_year_end(year, time_vals):
    """End-of-year date that is valid in the calendar of time_vals."""
    sample = time_vals[0]
    if isinstance(sample, np.datetime64):
        return np.datetime64(f"{year:04d}-12-31", 'D')
    try:
        return type(sample)(year, 12, 31)
    except (ValueError, Exception):
        return type(sample)(year, 12, 30)

# Function to convert integer year for numpy.datetime64 or cftime values
def _date_to_year(t):
    """Integer year for numpy.datetime64 or cftime values."""
    if isinstance(t, np.datetime64):
        return int(pd.Timestamp(t).year)
    return int(t.year)

# Function to convert ISO 'YYYY-MM-DD' string for numpy.datetime64 or cftime values
def _date_to_isostr(t):
    """ISO 'YYYY-MM-DD' string for numpy.datetime64 or cftime values."""
    if isinstance(t, np.datetime64):
        return str(t.astype('datetime64[D]'))
    return t.isoformat()[:10]

# Function to compute the mean spacing in days, calendar-agnostic
def _mean_diff_days(time_vals):
    """Mean spacing in days, calendar-agnostic."""
    diffs = np.diff(time_vals)
    if diffs.size == 0:
        return 0
    sample = diffs[0]
    if isinstance(sample, np.timedelta64):
        return int(np.mean(diffs.astype('timedelta64[D]')).astype(int))
    days = np.array([d.days for d in diffs], dtype=np.int64)
    return int(np.mean(days))

# Function to check if date periods are valid for computation
def check_period_validity(var, agg_period, period):
    """
    Checks compatibility of `period` against the time dimension of `var` and
    returns the data-clipped calibration and reference dates. Works with both
    numpy.datetime64 and cftime time axes (noleap, 360_day, etc.).

    Returns:
        ([cal_iyear, cal_fyear], [cal_idate, cal_fdate], [ref_idate, ref_fdate])
    where cal_* is the requested calibration window clipped to data extent;
    ref_* extends cal_* backwards by max(agg_period) steps.
    """
    time_da = _get_time_axis(var)
    time_vals = np.sort(time_da.values)
    dfactor = max(agg_period)
    target_idate = _build_target_date(period[0], 1, 1, time_vals)
    target_fdate = _build_year_end(period[1], time_vals)
    ge_mask = time_vals >= target_idate
    le_mask = time_vals <= target_fdate
    if not ge_mask.any():
        raise ValueError(
            f"check_period_validity: no time value at or after {target_idate}. "
            f"Data range is {time_vals[0]} to {time_vals[-1]}; "
            f"requested period is {period}."
        )
    if not le_mask.any():
        raise ValueError(
            f"check_period_validity: no time value at or before {target_fdate}. "
            f"Data range is {time_vals[0]} to {time_vals[-1]}; "
            f"requested period is {period}."
        )
    cal_iidx = int(np.argmax(ge_mask))
    cal_fidx = int(len(le_mask) - 1 - np.argmax(le_mask[::-1]))
    cal_idate_str = _date_to_isostr(time_vals[cal_iidx])
    cal_fdate_str = _date_to_isostr(time_vals[cal_fidx])
    cal_iyear = _date_to_year(time_vals[cal_iidx])
    cal_fyear = _date_to_year(time_vals[cal_fidx])
    ref_iidx = max(0, cal_iidx - dfactor)
    ref_idate_str = _date_to_isostr(time_vals[ref_iidx])
    ref_fdate_str = cal_fdate_str
    return (
        [cal_iyear, cal_fyear],
        [cal_idate_str, cal_fdate_str],
        [ref_idate_str, ref_fdate_str],
    )

# Function to compute the group ids of dekads, uses xnc_tools.id_dekad
def groupby_dekad(var):
    """Dekad group keys (1-36) -> indices into var.time."""
    groupby_dekad_list = id_dekad(var.time)
    da_groupby_dekad = xr.DataArray(
        data=groupby_dekad_list,
        dims=['dekad'],
        coords=dict(dekad=groupby_dekad_list),
    )
    return da_groupby_dekad.groupby('dekad').groups

# Function to get the the distribution object type and parameters from a distribution name
def get_dist(distribution, method):
    """Resolves distribution name to lmoments3.distr or scipy.stats object."""
    if method in ('lmom', 'lmom_ratios'):
        dist = getattr(distr, distribution)
    else:
        dist = getattr(stats, distribution)
    if dist.shapes:
        pars = [name.strip() for name in dist.shapes.split(',')]
    else:
        pars = []
    if dist.name in stats._discrete_distns._distn_names:
        pars += ['loc']
    elif dist.name in stats._continuous_distns._distn_names:
        pars += ['loc', 'scale']
    else:
        pars += ['loc', 'scale']
    return (dist, pars)

# Function to check if goodness-of-fit modules are available
def _check_skgof_available():
    """Lazy-check for skgof; cached. Emits a one-shot warning if unavailable."""
    global _SKGOF_AVAILABLE
    if _SKGOF_AVAILABLE is None:
        try:
            import skgof
            _SKGOF_AVAILABLE = True
        except ImportError:
            _SKGOF_AVAILABLE = False
            warnings.warn(
                "skgof is not installed; the Anderson-Darling test will be skipped "
                "for goodness-of-fit checks. Only the Kolmogorov-Smirnov test will "
                "be performed. Install skgof to enable the Anderson-Darling test."
            )
    return _SKGOF_AVAILABLE

# Function supporting a per-pixel kernel to fit a distribution to 1-D data
def _fit_pixel(data, dist, pars, method, min_obs_points,
               floc=None, fscale=None, goodness_of_fit=False):
    """
    Fits the distribution to a 1-D sample. Returns a numpy array of length
    len(pars) (+4 if goodness_of_fit=True). Designed to be called via
    apply_ufunc with vectorize=True.
    """
    data = data[~np.isnan(data)]
    n_pars = len(pars)
    if len(data) >= min_obs_points:
        try:
            if method in ('lmom', 'lmom_ratios'):
                if method == 'lmom':
                    dist_fit = np.array(list(dist.lmom_fit(data).values()))
                else:
                    l_moments = lmom_ratios(data, nmom=5)
                    dist_fit = np.array(list(dist.lmom_fit(lmom_ratios=l_moments).values()))
            else:
                kwds = {'method': method, 'floc': floc, 'fscale': fscale}
                kwds = {k: v for k, v in kwds.items() if v is not None}
                dist_fit = np.array(dist.fit(data, **kwds))
        except Exception:
            dist_fit = np.full(n_pars, np.nan)
    else:
        dist_fit = np.full(n_pars, np.nan)
    if goodness_of_fit:
        if np.any(np.isnan(dist_fit)):
            ks_statistic = np.nan; ks_pvalue = np.nan
            ad_statistic = np.nan; ad_pvalue = np.nan
        else:
            try:
                ks = stats.ks_1samp(data, dist.cdf, args=tuple(dist_fit))
                ks_statistic = float(ks.statistic); ks_pvalue = float(ks.pvalue)
            except Exception:
                ks_statistic = np.nan; ks_pvalue = np.nan
            if _check_skgof_available():
                try:
                    from skgof import ad_test
                    ad = ad_test(data, dist(*dist_fit))
                    ad_statistic = float(ad.statistic); ad_pvalue = float(ad.pvalue)
                except Exception:
                    ad_statistic = np.nan; ad_pvalue = np.nan
            else:
                ad_statistic = np.nan; ad_pvalue = np.nan
        dist_fit = np.append(dist_fit, [ks_statistic, ks_pvalue, ad_statistic, ad_pvalue])
    return dist_fit.astype(np.float32)

# --------------------------------------------------------------------------------
# Chunk-level kernel: vectorised spatial fitting via np.apply_along_axis
# --------------------------------------------------------------------------------
def _fit_chunk(data, dist, pars, method, min_obs_points,
               floc, fscale, goodness_of_fit):
    """
    Fits a distribution over a spatial chunk using np.apply_along_axis.

    Uses NumPy's C-level dispatch to vectorise the spatial loop, avoiding the
    Python-level for-loop that vectorize=True introduces. This is the key
    optimisation that makes the map_blocks path fast.

    :param data: xr.DataArray of shape (ntime, nlat_chunk, nlon_chunk); xr.map_blocks passes a
        DataArray (not a numpy array), so data.lat and data.lon hold the chunk-local coordinates
    :param dist: lmoments3.distr or scipy.stats distribution object
    :param pars: list of strings, parameter names of the distribution
    :param method: string, 'lmom' | 'lmom_ratios' | 'MLE' | 'MM'
    :param min_obs_points: integer, minimum valid observations to attempt fitting
    :param floc: float or None, fixed location parameter
    :param fscale: float or None, fixed scale parameter
    :param goodness_of_fit: boolean, whether to compute KS/AD statistics
    :return: xr.DataArray of fitted parameters of shape (nlat_chunk, nlon_chunk, n_params)
        (+4 columns if goodness_of_fit=True), wrapped in a DataArray so map_blocks can validate
        the output shape against the template
    """
    # Capture chunk-local coordinates before extracting the numpy array.
    # map_blocks passes a DataArray, so data.lat/data.lon are chunk-local.
    chunk_lat = data.lat.values
    chunk_lon = data.lon.values
    data_np = data.values  # plain numpy array for computation

    n_pars = len(pars)
    n_out = n_pars + (4 if goodness_of_fit else 0)
    # Pre-allocate output array
    result = np.full((data_np.shape[1], data_np.shape[2], n_out), np.nan, dtype=np.float32)

    # np.apply_along_axis dispatches the inner loop to NumPy's C implementation.
    fit_transposed = np.apply_along_axis(
        _serial_fit_for_chunk,
        0,
        data_np,
        dist=dist,
        pars=pars,
        method=method,
        min_obs_points=min_obs_points,
        floc=floc,
        fscale=fscale,
        goodness_of_fit=goodness_of_fit,
    )
    # fit_transposed shape: (n_params, nlat_chunk, nlon_chunk)
    # Move param axis to last position: (nlat_chunk, nlon_chunk, n_params)
    result[:] = np.moveaxis(fit_transposed, 0, -1)

    return xr.DataArray(
        result,
        dims=['lat', 'lon', 'param'],
        coords={
            'lat': chunk_lat,
            'lon': chunk_lon,
            'param': np.arange(n_out, dtype=np.int32),
        },
    )

# Function for 1-D distribution fitting kernel for np.apply_along_axis
def _serial_fit_for_chunk(data_1d, dist, pars, method, min_obs_points,
                          floc, fscale, goodness_of_fit):
    """
    1-D distribution fitting kernel for np.apply_along_axis.
    Identical logic to _fit_pixel but without the ~np.isnan mask
    (which is handled inside lmom_fit/dist.fit anyway).
    """
    data_1d = data_1d[~np.isnan(data_1d)]
    n_pars = len(pars)
    if len(data_1d) >= min_obs_points:
        try:
            if method in ('lmom', 'lmom_ratios'):
                if method == 'lmom':
                    dist_fit = np.array(list(dist.lmom_fit(data_1d).values()))
                else:
                    l_moments = lmom_ratios(data_1d, nmom=5)
                    dist_fit = np.array(list(dist.lmom_fit(lmom_ratios=l_moments).values()))
            else:
                kwds = {'method': method, 'floc': floc, 'fscale': fscale}
                kwds = {k: v for k, v in kwds.items() if v is not None}
                dist_fit = np.array(dist.fit(data_1d, **kwds))
        except Exception:
            dist_fit = np.full(n_pars, np.nan)
    else:
        dist_fit = np.full(n_pars, np.nan)

    if goodness_of_fit:
        if np.any(np.isnan(dist_fit)):
            ks_statistic = np.nan; ks_pvalue = np.nan
            ad_statistic = np.nan; ad_pvalue = np.nan
        else:
            try:
                ks = stats.ks_1samp(data_1d, dist.cdf, args=tuple(dist_fit))
                ks_statistic = float(ks.statistic); ks_pvalue = float(ks.pvalue)
            except Exception:
                ks_statistic = np.nan; ks_pvalue = np.nan
            if _check_skgof_available():
                try:
                    from skgof import ad_test
                    ad = ad_test(data_1d, dist(*dist_fit))
                    ad_statistic = float(ad.statistic); ad_pvalue = float(ad.pvalue)
                except Exception:
                    ad_statistic = np.nan; ad_pvalue = np.nan
            else:
                ad_statistic = np.nan; ad_pvalue = np.nan
        dist_fit = np.append(dist_fit, [ks_statistic, ks_pvalue, ad_statistic, ad_pvalue])

    return dist_fit.astype(np.float32)


# Function to attach the calendar position coordinate to the time axis
def _attach_cal_position(da, periodicity):
    """
    Attaches a calendar-position coordinate to the time axis of `da`. The
    coordinate is named 'cal_position' and contains 1-indexed integers:
      - 1..12  for monthly
      - 1..36  for dekadal
      - 1..366 for daily
    Returns the DataArray with the new coord.
    """
    if periodicity == 'monthly':
        cal = da.time.dt.month
    elif periodicity == 'daily':
        cal = da.time.dt.dayofyear
    elif periodicity == 'dekadal':
        cal_vals = id_dekad(da.time)
        cal = xr.DataArray(cal_vals, dims=['time'], coords={'time': da.time})
    else:
        raise ValueError(f"Unsupported periodicity: {periodicity}")
    return da.assign_coords(cal_position=('time', cal.values))

# Function to fit the distribution per pixel for one calendar-position group
def _fit_one_group(group_da, dist, pars, n_out_params, method, min_obs_points,
                   floc, fscale, goodness_of_fit, spatial_chunks=None):
    """
    Fits the distribution per pixel for one calendar-position group.
    Uses xr.map_blocks + np.apply_along_axis for NumPy-C vectorised spatial
    fitting, replacing the slow vectorize=True apply_ufunc path.

    :param group_da: xr.DataArray of shape (ntime, nlat, nlon) for one calendar-position group
    :param dist: lmoments3.distr or scipy.stats distribution object
    :param pars: list of strings, parameter names
    :param n_out_params: integer, total output parameters (len(pars) + 4 if goodness_of_fit)
    :param method: as in _fit_chunk
    :param min_obs_points: as in _fit_chunk
    :param floc: as in _fit_chunk
    :param fscale: as in _fit_chunk
    :param goodness_of_fit: as in _fit_chunk
    :param spatial_chunks: optional dict of lat/lon chunk sizes used to tile numpy-backed groups
        (default None: the whole extent as one tile); ignored for dask-backed groups, whose
        chunks are kept
    :return: xr.DataArray of shape (nlat, nlon, n_params) with dim 'param'
    """
    import dask.array
    # If the group is numpy-backed (e.g. when load=True was passed upstream),
    # chunk it so that map_blocks has a dask graph to work with.
    if not isinstance(group_da.data, np.ndarray):
        # Already dask-backed: read existing chunk sizes
        chunk_sizes = group_da.chunksizes
        lat_chunks = chunk_sizes['lat']
        lon_chunks = chunk_sizes['lon']
    else:
        # Numpy-backed: chunk along lat/lon into the spatial tiles chosen by the
        # caller (one map_blocks task per tile and calendar position), or the
        # whole extent as one tile when none are given.
        sc = spatial_chunks or {}
        group_da = group_da.chunk({'lat': sc.get('lat', len(group_da.lat)),
                                   'lon': sc.get('lon', len(group_da.lon))})
        lat_chunks = group_da.chunksizes['lat']
        lon_chunks = group_da.chunksizes['lon']
    template = xr.DataArray(
        dask.array.empty(
            (len(group_da.lat), len(group_da.lon), n_out_params),
            dtype=np.float32,
            chunks=(lat_chunks, lon_chunks, n_out_params),
        ),
        dims=['lat', 'lon', 'param'],
        coords={
            'lat': group_da.lat,
            'lon': group_da.lon,
            'param': np.arange(n_out_params, dtype=np.int32),
        },
    )

    da_fit = xr.map_blocks(
        _fit_chunk,
        group_da,
        template=template,
        kwargs={
            'dist': dist,
            'pars': pars,
            'method': method,
            'min_obs_points': min_obs_points,
            'floc': floc,
            'fscale': fscale,
            'goodness_of_fit': goodness_of_fit,
        },
    )
    return da_fit

# Function to fit the distribution per (calendar position, pixel) using groupby and apply_ufunc
def _fit_all_groups(var_da, periodicity, dist, pars, fit_pars, method,
                    min_obs_points, floc, fscale, goodness_of_fit, spatial_chunks=None):
    """
    Fits the distribution per (calendar position, pixel) using groupby + apply_ufunc.
    Returns an xr.DataArray of shape (cal_position, param, lat, lon).
    """
    n_out_params = len(fit_pars)
    var_cal = _attach_cal_position(var_da, periodicity)
    # Group by the calendar-position coord and apply the per-group fit
    fit_da = var_cal.groupby('cal_position').map(
        _fit_one_group,
        dist=dist, pars=pars, n_out_params=n_out_params,
        method=method, min_obs_points=min_obs_points,
        floc=floc, fscale=fscale, goodness_of_fit=goodness_of_fit,
        spatial_chunks=spatial_chunks,
    )
    # The output has dims (cal_position, lat, lon, param) -- attach param names
    fit_da = fit_da.assign_coords(param=fit_pars)
    return fit_da

# Function to compute the probability of zero per calendar position
def _compute_pzero(var_da, periodicity, min_value):
    """
    Computes the probability of values <= min_value per calendar position.
    Returns an xr.DataArray of shape (cal_position, lat, lon), with the number of
    valid values it is based on as the coordinate 'n_ref'.
    """
    var_cal = _attach_cal_position(var_da, periodicity)
    # 1 where the value is a zero, 0 where it is not, missing where the input is missing
    is_zero = (var_cal <= min_value).astype(np.float32).where(var_cal.notnull())
    # Per group, mean of 0/1 over the valid values only = probability of zero
    grouped = is_zero.groupby('cal_position')
    pzero = grouped.mean('time', skipna=True)
    return pzero.assign_coords(n_ref=grouped.count('time').astype(np.float32))

# Function to compute the centre of the zero class from pzero and its number of values
def _zero_class_centre(pzero_da):
    """
    (n0 + 1) / (2 * (n + 1)) for n0 zeros in n valid values: the centre of the zero
    class with a Weibull plotting position (as p0.center.mass in the R package SCI).
    """
    n = pzero_da['n_ref'].drop_vars('n_ref').astype(np.float64)
    n0 = np.rint(pzero_da.drop_vars('n_ref') * n)
    return (n0 + 1) / (2 * (n + 1))

# Function to check that a parameter file can serve pzero_method='centre_of_mass'
def _check_par_file_zeros(pars_ds, par_file, min_value):
    """Raises ValueError if the file lacks the counts or was fitted with another zero definition."""
    if 'n_ref' not in pars_ds or 'min_value' not in pars_ds.attrs:
        raise ValueError(
            f"pzero_method='centre_of_mass' needs the number of reference values (n_ref), which '{par_file}' "
            f"does not hold (written by xnc-drought 1.0.1 or earlier). Refit with fit_dist_params."
        )
    if pars_ds.attrs.get('compute_pzero') != 'True':
        raise ValueError(f"'{par_file}' was fitted with compute_pzero=False and holds no probability of zero.")
    if not np.isclose(float(pars_ds.attrs['min_value']), float(min_value), rtol=1e-6, atol=0):
        raise ValueError(
            f"min_value={min_value} differs from the min_value={pars_ds.attrs['min_value']} used to count zeros in '{par_file}'."
        )

# Function to compute the standardised (norm.ppf) value pixel-wise
def _cdf_to_zscore(var_da, params_aligned, pzero_aligned, dist, distribution,
                   pars, compute_pzero, bound_extremes, zero_centre=None, min_value=None):
    """
    Given var_da (time, lat, lon) and params_aligned (time, lat, lon, param) and
    pzero_aligned (time, lat, lon) -- all aligned along time via the
    cal_position coord -- computes the standardised (norm.ppf) value pixel-wise.

    Operates on dask-backed inputs by delegating to a numpy kernel via
    apply_ufunc. The kernel is fully vectorised; no per-pixel Python loop.
    zero_centre, if given, is aligned like pzero_aligned (see pzero_method).
    """
    extra = [] if zero_centre is None else [zero_centre]
    return xr.apply_ufunc(
        _cdf_to_zscore_kernel,
        var_da, params_aligned, pzero_aligned, *extra,
        input_core_dims=[[], ['param'], []] + [[]] * len(extra),
        output_core_dims=[[]],
        dask='parallelized',
        output_dtypes=[np.float32],
        dask_gufunc_kwargs={},
        kwargs={
            'dist': dist, 'distribution': distribution,
            'pars': pars, 'compute_pzero': compute_pzero,
            'bound_extremes': bound_extremes, 'min_value': min_value,
        },
    )

# Function supporting the vectorised computation of standardised (norm.ppf) values
def _cdf_to_zscore_kernel(values, params, pzero, zero_centre=None, *, dist, distribution, pars,
                          compute_pzero, bound_extremes, min_value=None):
    """
    Numpy kernel: vectorised CDF + norm.ppf over arbitrary array shapes.
    `values` and `pzero` have the same shape; `params` has one extra trailing
    axis of length len(pars). `zero_centre` (same shape as `values`), if given,
    is the probability of values <= min_value, capped at the mixed CDF of
    min_value so that a zero never ranks above a non-zero value.
    """
    # Build a kwargs dict that scipy/lmoments3 distributions accept
    par_kwargs = {pname: params[..., i] for i, pname in enumerate(pars)}
    # Compute the CDF probability per cell
    with np.errstate(invalid='ignore'):
        dist_cdf = dist.cdf(values, **par_kwargs)
    # 'glo' bound enforcement: clip the CDF at the support boundaries
    if distribution == 'glo':
        k = par_kwargs['k']; loc = par_kwargs['loc']; scale = par_kwargs['scale']
        # Suppress divide-by-zero warnings; the result will be masked anyway
        with np.errstate(divide='ignore', invalid='ignore'):
            bound_glo = loc + (scale / np.where(k != 0, k, np.nan))
        dist_cdf = np.where((k < 0) & (values < bound_glo), 0, dist_cdf)
        dist_cdf = np.where((k > 0) & (values > bound_glo), 1, dist_cdf)
    # pzero mixing for distributions with a mass at zero
    if compute_pzero:
        dist_cdf = pzero + (1.0 - pzero) * dist_cdf
        if zero_centre is not None:
            zero = values <= min_value
            with np.errstate(invalid='ignore'):
                cap = dist.cdf(min_value, **{k: v[zero] for k, v in par_kwargs.items()})
            cap = pzero[zero] + (1.0 - pzero[zero]) * cap
            dist_cdf[zero] = np.minimum(zero_centre[zero], cap)   # NaN where the fit failed
    # Standardise: norm.ppf converts cumulative probability to a z-score
    z = stats.norm.ppf(dist_cdf)
    if bound_extremes and bound_extremes > 0:
        z = np.clip(z, -bound_extremes, bound_extremes)
    return z.astype(np.float32)

# Function to infer the periodicity from a time-axis
def _infer_periodicity(time_da, verbose=False):
    """Auto-detects periodicity from time-axis spacing; raises if unclear."""
    res_t = _mean_diff_days(time_da.values)
    if   res_t == 1:                 return 'daily'
    elif 8 <= res_t <= 12:           return 'dekadal'
    elif 28 <= res_t <= 32:          return 'monthly'
    else:
        raise ValueError(
            f"Could not auto-detect periodicity from time-axis spacing "
            f"({res_t} days). Please pass periodicity='daily' | 'dekadal' | "
            f"'monthly' explicitly."
        )

# Function to return the metadata of the periodicity
def _periodicity_metadata(periodicity):
    """Returns (dtime, agg_freq) for the given periodicity."""
    if periodicity == 'daily':   return (366, 'D')
    if periodicity == 'dekadal': return (36,  'dekad')
    if periodicity == 'monthly': return (12,  'MS')
    raise ValueError(f"Unsupported periodicity: {periodicity}")

# Function to compute adaptive spatial chunk sizes for a given DataArray
def _default_chunks(da, target_mb=None, time_chunk=-1, min_tiles=1):
    """
    Computes adaptive spatial chunk sizes targeting ~target_mb per chunk,
    keeping the time axis whole.

    The fit step requires the full reference window per pixel (groupby
    calendar position over the time axis), so the time dimension is never
    partitioned. Spatial chunks are distributed roughly square-shaped across
    lat and lon, bounded by the actual array extent and by sensible minima
    (10 pixels per side) to avoid degenerate one-pixel-wide chunks on small
    domains.

    :param da: xr.DataArray with 'time', 'lat' and 'lon' dimensions
    :param target_mb: float or None, target chunk size in MB (default None: _DEFAULT_TARGET_CHUNK_MB)
    :param time_chunk: integer, chunk size along time (default -1: whole axis)
    :param min_tiles: integer, minimum number of spatial chunks, so that every worker gets work
        on small domains (default 1)
    :return: dict of chunk sizes, {'lat': int, 'lon': int, 'time': time_chunk}
    """
    if target_mb is None:
        target_mb = _DEFAULT_TARGET_CHUNK_MB
    nlat = len(da.lat); nlon = len(da.lon); ntime = len(da.time)
    itemsize = np.dtype(da.dtype).itemsize
    # Budget per chunk in pixel-columns: each spatial pixel contributes
    # ntime * itemsize bytes when the time axis is kept whole.
    bytes_per_pixel_column = max(ntime * itemsize, 1)
    target_pixels = (target_mb * 1024 * 1024) / bytes_per_pixel_column
    # Distribute the pixel budget roughly square across lat/lon
    side = int(np.sqrt(max(target_pixels, 1.0)))
    lat_chunk = min(nlat, max(10, side))
    lon_chunk = min(nlon, max(10, side))
    # Split further so that there are at least min_tiles spatial tiles (one task
    # each), keeping every side at 10 cells or more, so that all workers get work
    n_tiles = -(-nlat // lat_chunk) * -(-nlon // lon_chunk)
    if min_tiles > n_tiles:
        n_lat = max(1, int(round(np.sqrt(min_tiles * nlat / max(nlon, 1)))))
        n_lon = max(1, -(-min_tiles // n_lat))
        lat_chunk = min(lat_chunk, max(10, -(-nlat // n_lat)))
        lon_chunk = min(lon_chunk, max(10, -(-nlon // n_lon)))
    return {'lat': lat_chunk, 'lon': lon_chunk, 'time': time_chunk}

# Function for rolling aggregations that do not depend on the bottleneck backend
def _rolling_agg(da, window, agg_fun):
    """Rolling aggregation along time, accumulated in float64 and returned in the input dtype.

    xarray hands rolling sums and means to bottleneck's running-window kernels when bottleneck is
    installed, and to numpy otherwise. In float32 the running total drifts (up to ~2e-5 relative),
    so the result would depend on whether bottleneck is installed and on where the series starts.
    Accumulating in float64 keeps bottleneck's speed and makes both paths agree to float32 precision.
    """
    in_dtype = da.dtype
    work = da.astype('float64') if in_dtype == np.float32 else da
    out = getattr(work.rolling(time=window, center=False), agg_fun)()
    return out.astype(in_dtype) if in_dtype == np.float32 else out


# Function to count the dask workers that will run the computation
def _n_workers(ncores):
    """Threads of an active distributed.Client, otherwise ncores (default 1)."""
    try:
        return max(1, sum(distributed.get_client().nthreads().values()))
    except ValueError:
        return max(1, int(ncores or 1))

# --------------------------------------------------------------------------------
# Indicator-specific wrappers
# --------------------------------------------------------------------------------
# Standardized Precipitation Index - SPI
def spi(
    var=None, var_name=None,
    distribution='gam', method='lmom',
    computation_period=None, periodicity=None,
    agg_period=None, agg_fun='sum',
    bound_extremes=False,
    no_negative_values=True, compute_pzero=True, remove_zeros_fit=True,
    min_value=0.01, min_obs_points=20, goodness_of_fit=False,
    bbox=None, centred=None, centered=None, par_file=None, reference_period=None,
    indicator_varname='spi',
    indicator_longname='Standardized Precipitation Index',
    out_file=None, overwrite=False, chunks=None, target_chunk_mb=None,
    ncores=None, scheduler='auto',
    author=None, contact=None,
    return_params=False, max_memory_gb=None, n_blocks=None, verbose=False,
    pzero_method='empirical',
):
    """
    Standardized Precipitation Index (SPI). Defaults: gamma distribution
    ('gam' in lmoments3), L-moments fitting, sum aggregation, treat values
    < 0.01 as zeros (wet-day threshold), clamp negatives to zero.
    """
    return compute_standardized_indicator(
        var=var, var_name=var_name,
        distribution=distribution, method=method,
        computation_period=computation_period, periodicity=periodicity,
        agg_period=agg_period, agg_fun=agg_fun,
        bound_extremes=bound_extremes,
        no_negative_values=no_negative_values,
        compute_pzero=compute_pzero, remove_zeros_fit=remove_zeros_fit,
        min_value=min_value, min_obs_points=min_obs_points,
        goodness_of_fit=goodness_of_fit,
        bbox=bbox, centred=centred, centered=centered, par_file=par_file,
        reference_period=reference_period,
        indicator_varname=indicator_varname,
        indicator_longname=indicator_longname,
        out_file=out_file, overwrite=overwrite, chunks=chunks, target_chunk_mb=target_chunk_mb,
        ncores=ncores, scheduler=scheduler,
        author=author, contact=contact,
        return_params=return_params, max_memory_gb=max_memory_gb, n_blocks=n_blocks, verbose=verbose,
        pzero_method=pzero_method,
    )

# Standardized Precipitation-Evapotranspiration Index - SPEI
def spei(
    var=None, var_name=None,
    distribution='glo', method='lmom',
    computation_period=None, periodicity=None,
    agg_period=None, agg_fun='sum',
    bound_extremes=False,
    no_negative_values=False, compute_pzero=False, remove_zeros_fit=False,
    min_value=-9999, min_obs_points=20, goodness_of_fit=False,
    bbox=None, centred=None, centered=None, par_file=None, reference_period=None,
    indicator_varname='spei',
    indicator_longname='Standardized Precipitation Evapotranspiration Index',
    out_file=None, overwrite=False, chunks=None, target_chunk_mb=None,
    ncores=None, scheduler='auto',
    author=None, contact=None,
    return_params=False, max_memory_gb=None, n_blocks=None, verbose=False,
    pzero_method='empirical',
):
    """
    Standardized Precipitation Evapotranspiration Index (SPEI). Defaults:
    generalised logistic distribution ('glo'), L-moments fitting, sum
    aggregation. Negative P-PET values are preserved (no clamping).
    """
    return compute_standardized_indicator(
        var=var, var_name=var_name,
        distribution=distribution, method=method,
        computation_period=computation_period, periodicity=periodicity,
        agg_period=agg_period, agg_fun=agg_fun,
        bound_extremes=bound_extremes,
        no_negative_values=no_negative_values,
        compute_pzero=compute_pzero, remove_zeros_fit=remove_zeros_fit,
        min_value=min_value, min_obs_points=min_obs_points,
        goodness_of_fit=goodness_of_fit,
        bbox=bbox, centred=centred, centered=centered, par_file=par_file,
        reference_period=reference_period,
        indicator_varname=indicator_varname,
        indicator_longname=indicator_longname,
        out_file=out_file, overwrite=overwrite, chunks=chunks, target_chunk_mb=target_chunk_mb,
        ncores=ncores, scheduler=scheduler,
        author=author, contact=contact,
        return_params=return_params, max_memory_gb=max_memory_gb, n_blocks=n_blocks, verbose=verbose,
        pzero_method=pzero_method,
    )

# Standardized Soil Moisture Index - SSMI
def ssmi(
    var=None, var_name=None,
    distribution='beta', method='MLE',
    computation_period=None, periodicity=None,
    agg_period=None, agg_fun='mean',
    bound_extremes=False,
    no_negative_values=True, compute_pzero=True, remove_zeros_fit=True,
    min_value=0, min_obs_points=20, goodness_of_fit=False,
    bbox=None, centred=None, centered=None, par_file=None, reference_period=None,
    indicator_varname='ssmi',
    indicator_longname='Standardized Soil Moisture Index',
    out_file=None, overwrite=False, chunks=None, target_chunk_mb=None,
    ncores=None, scheduler='auto',
    author=None, contact=None,
    return_params=False, max_memory_gb=None, n_blocks=None, verbose=False,
    pzero_method='empirical',
):
    """
    Standardized Soil Moisture Index (SSMI). Defaults: beta distribution
    (suited to soil moisture's bounded [0, 1] range), MLE fitting, mean
    aggregation.
    """
    return compute_standardized_indicator(
        var=var, var_name=var_name,
        distribution=distribution, method=method,
        computation_period=computation_period, periodicity=periodicity,
        agg_period=agg_period, agg_fun=agg_fun,
        bound_extremes=bound_extremes,
        no_negative_values=no_negative_values,
        compute_pzero=compute_pzero, remove_zeros_fit=remove_zeros_fit,
        min_value=min_value, min_obs_points=min_obs_points,
        goodness_of_fit=goodness_of_fit,
        bbox=bbox, centred=centred, centered=centered, par_file=par_file,
        reference_period=reference_period,
        indicator_varname=indicator_varname,
        indicator_longname=indicator_longname,
        out_file=out_file, overwrite=overwrite, chunks=chunks, target_chunk_mb=target_chunk_mb,
        ncores=ncores, scheduler=scheduler,
        author=author, contact=contact,
        return_params=return_params, max_memory_gb=max_memory_gb, n_blocks=n_blocks, verbose=verbose,
        pzero_method=pzero_method,
    )

# Standardized Streamflow Index - SQI
def sqi(
    var=None, var_name=None,
    distribution='gam', method='lmom',
    computation_period=None, periodicity=None,
    agg_period=None, agg_fun='sum',
    bound_extremes=False,
    no_negative_values=True, compute_pzero=True, remove_zeros_fit=True,
    min_value=0.01, min_obs_points=20, goodness_of_fit=False,
    bbox=None, centred=None, centered=None, par_file=None, reference_period=None,
    indicator_varname='sqi',
    indicator_longname='Standardized Flow Index',
    out_file=None, overwrite=False, chunks=None, target_chunk_mb=None,
    ncores=None, scheduler='auto',
    author=None, contact=None,
    return_params=False, max_memory_gb=None, n_blocks=None, verbose=False,
    pzero_method='empirical',
):
    """
    Standardized Flow Index (SQI). Defaults: gamma distribution, L-moments
    fitting, sum aggregation. Same setup as SPI but for streamflow / discharge.
    """
    return compute_standardized_indicator(
        var=var, var_name=var_name,
        distribution=distribution, method=method,
        computation_period=computation_period, periodicity=periodicity,
        agg_period=agg_period, agg_fun=agg_fun,
        bound_extremes=bound_extremes,
        no_negative_values=no_negative_values,
        compute_pzero=compute_pzero, remove_zeros_fit=remove_zeros_fit,
        min_value=min_value, min_obs_points=min_obs_points,
        goodness_of_fit=goodness_of_fit,
        bbox=bbox, centred=centred, centered=centered, par_file=par_file,
        reference_period=reference_period,
        indicator_varname=indicator_varname,
        indicator_longname=indicator_longname,
        out_file=out_file, overwrite=overwrite, chunks=chunks, target_chunk_mb=target_chunk_mb,
        ncores=ncores, scheduler=scheduler,
        author=author, contact=contact,
        return_params=return_params, max_memory_gb=max_memory_gb, n_blocks=n_blocks, verbose=verbose,
        pzero_method=pzero_method,
    )