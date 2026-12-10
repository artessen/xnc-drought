# Module for computing potential evapotranspiration (PET) on gridded data. Part of xnc-drought.
#
# Importing the required dependencies
import sys, datetime, os, gc, warnings
import math
import numpy as np
from numpy import pi, sin, cos, tan, arccos, radians, exp, log
import xarray as xr

# Defining the main function for computing Potential Evapotranspiration values
# Wrapper function for all implemented PET methods
def ETo(
    method: str='hargreaves',
    **kwargs,
):
    """
    Dispatcher for the potential evapotranspiration methods implemented in this module.
    Forwards keyword arguments to the selected method-specific function.
    :param method: string selecting the PET method; one of:
        'hargreaves'      -> ETo_hargreaves   (daily, requires tm, tn, tx)
        'thornthwaite'    -> ETo_thornthwaite (monthly, requires tm; supports clim_period)
        'penman_monteith' -> ETo_penman_monteith (daily, requires tn, tx, rs, u2, ea, z; tm optional;
                             `reference` selects the grass (FAO-56, default) or alfalfa (ASCE) crop)
        'priestley_taylor' -> ETo_priestley_taylor (daily, requires tn, tx, rs, ea, z; no wind needed)
        'oudin'           -> ETo_oudin        (daily, requires tm only)
    :param kwargs: keyword arguments forwarded to the selected method-specific function;
                   all methods accept `dim_time` and `dim_lat` to override the default
                   coordinate names ('time', 'lat')
    :return: returns an xarray.DataArray of the estimated potential evapotranspiration;
             ('mm/day' for hargreaves, penman_monteith, priestley_taylor and oudin, 'mm/month' for thornthwaite)
    """
    # Mapping the method name to the corresponding function
    methods = {
        'hargreaves':       ETo_hargreaves,
        'thornthwaite':     ETo_thornthwaite,
        'penman_monteith':  ETo_penman_monteith,
        'priestley_taylor': ETo_priestley_taylor,
        'oudin':            ETo_oudin,
    }
    # Validating the method argument
    if method not in methods:
        raise ValueError(
            f"Unknown PET method '{method}'. "
            f"Available methods: {sorted(methods.keys())}."
        )
    # Forwarding the call to the selected method
    return methods[method](**kwargs)

# Defining the auxiliary functions
# Function to estimate the Ra daily external radiation, MJ m-2 d-1
def Ra(
    doy,
    lat,
):
    """
    Estimates the Ra daily external radiation, MJ m-2 d-1, following Allen et al. (1998).
    The function is dimension-name agnostic: the output is broadcast from the dimensions
    of `doy` (typically a time-like dimension) and `lat` (a latitude-like dimension)
    via xarray's automatic broadcasting, so neither dimension needs to be called 'time'
    or 'lat' for the computation to succeed.
    :param doy: xarray.DataArray of the day of year (DOY), integer values from 1 to 366,
                indexed along the caller's time dimension (any name)
    :param lat: xarray.DataArray of latitude in degrees, indexed along the caller's
                latitude dimension (any name)
    :return: returns an xarray.DataArray of the estimated daily external radiation,
             MJ m-2 d-1, with shape broadcast across the dimensions of doy and lat
    """
    # Compute the relative Earth-Sun distance using the Duffie JA, Beckman WA (2013) method
    d = 1. + (0.033 * cos(doy*2*pi/365))
    # Compute the solar declination
    delta = 0.4093 * sin((2*pi*doy/365)-1.39)
    # Compute latitude in radians
    phi = pi*lat/180
    # Compute the sunset hour angle
    sset = -tan(phi)*tan(delta)
    sset = xr.where(sset < -1, -1, sset)
    sset = xr.where(sset >  1,  1, sset)
    omega = arccos(sset)
    # Estimate the Ra external radiation, MJ m-2 d-1
    R_a = 37.6*d*(omega*sin(phi)*sin(delta)+cos(phi)*cos(delta)*sin(omega))
    return R_a

# Function to convert wind speed from a measurement height z to 2 m above the ground
def uz_to_u2(
    uz: float,
    z: float=10.0,
):
    """
    Converts the wind speed from a measurement height z to the standard 2 m height
    using the FAO-56 logarithmic wind profile (Allen et al., 1998, eq. 47):
        u2 = uz * 4.87 / log(67.8 * z - 5.42)
    For z=10 m the multiplicative factor reduces to ~0.748.
    :param u10: xarray.DataArray or float representing the wind speed at height z, m s-1;
                pass the wind speed magnitude (sqrt(u**2 + v**2) for ERA5 components)
    :param z: float representing the measurement height of u10, m (default 10.0)
    :return: returns an xarray.DataArray or float of the wind speed at 2 m, m s-1
    """
    # Computing the logarithmic-profile conversion factor
    factor = 4.87 / log(67.8 * z - 5.42)
    u2 = uz * factor
    # Adding the metadata if the input carries xarray attributes
    if isinstance(u2, xr.DataArray):
        u2.attrs['standard_name'] = 'wind_speed'
        u2.attrs['long_name'] = 'Wind speed at 2 m above the ground'
        u2.attrs['units'] = 'm s-1'
    # Returning the result
    return u2

# Function to compute the actual vapour pressure from dewpoint temperature
def td_to_ea(
    td: float,
):
    """
    Computes the actual vapour pressure from dewpoint temperature using the
    Tetens formula (Allen et al., 1998, eq. 14): ea = 0.6108 * exp(17.27 * td / (td + 237.3))
    :param td: xarray.DataArray or float representing the dewpoint temperature, degree Celsius
    :return: returns an xarray.DataArray or float of the actual vapour pressure, kPa
    """
    # Computing the actual vapour pressure
    ea = 0.6108 * exp((17.27 * td) / (td + 237.3))
    # Adding the metadata if the input carries xarray attributes
    if isinstance(ea, xr.DataArray):
        ea.attrs['standard_name'] = 'water_vapor_partial_pressure_in_air'
        ea.attrs['long_name'] = 'Actual vapour pressure'
        ea.attrs['units'] = 'kPa'
    # Returning the result
    return ea

# Function to compute the actual vapour pressure from relative humidity
def rh_to_ea(
    tn: float=None,
    tx: float=None,
    rh_min: float=None,
    rh_max: float=None,
    tm: float=None,
    rh_mean: float=None,
):
    """
    Computes the actual vapour pressure from relative humidity following Allen et al. (1998).
    Two input modes, in order of preference:
        (a) full mode  -- supply tn, tx, rh_min, rh_max -> FAO-56 eq. 17:
            ea = (rh_max/100 * es(tn) + rh_min/100 * es(tx)) / 2
        (b) mean mode  -- supply tm, rh_mean           -> FAO-56 eq. 19:
            ea = rh_mean/100 * es(tm)
    The full mode is preferred where rh_min and rh_max are reliable; otherwise fall back to
    the mean mode. The two modes are mutually exclusive: pass one complete set, not both.
    :param tn: xarray.DataArray representing the minimum daily air temperature, degree Celsius (full mode)
    :param tx: xarray.DataArray representing the maximum daily air temperature, degree Celsius (full mode)
    :param rh_min: xarray.DataArray or float representing the minimum daily relative humidity, % (full mode)
    :param rh_max: xarray.DataArray or float representing the maximum daily relative humidity, % (full mode)
    :param tm: xarray.DataArray representing the mean daily air temperature, degree Celsius (mean mode)
    :param rh_mean: xarray.DataArray or float representing the mean daily relative humidity, % (mean mode)
    :return: returns an xarray.DataArray or float of the actual vapour pressure, kPa
    """
    # Validating the input mode
    full_mode = all(v is not None for v in (tn, tx, rh_min, rh_max))
    mean_mode = all(v is not None for v in (tm, rh_mean))
    if full_mode and mean_mode:
        warnings.warn(
            "rh_to_ea: both full mode (tn, tx, rh_min, rh_max) and mean mode "
            "(tm, rh_mean) inputs supplied; defaulting to full mode."
        )
    if not (full_mode or mean_mode):
        raise ValueError(
            "rh_to_ea: insufficient inputs; supply either (tn, tx, rh_min, rh_max) "
            "for the full mode or (tm, rh_mean) for the mean mode."
        )
    # Computing the actual vapour pressure
    if full_mode:
        # FAO-56 eq. 17
        es_tn = 0.6108 * exp((17.27 * tn) / (tn + 237.3))
        es_tx = 0.6108 * exp((17.27 * tx) / (tx + 237.3))
        ea = ((rh_max / 100.0 * es_tn) + (rh_min / 100.0 * es_tx)) / 2.0
    else:
        # FAO-56 eq. 19
        es_tm = 0.6108 * exp((17.27 * tm) / (tm + 237.3))
        ea = (rh_mean / 100.0) * es_tm
    # Adding the metadata if the input carries xarray attributes
    if isinstance(ea, xr.DataArray):
        ea.attrs['standard_name'] = 'water_vapor_partial_pressure_in_air'
        ea.attrs['long_name'] = 'Actual vapour pressure'
        ea.attrs['units'] = 'kPa'
    # Returning the result
    return ea

# Path of the bundled Aschonitis et al. (2017) coefficient grids (CC-BY-3.0, see NOTICE.md)
COEF_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data',
                         'aschonitis2017_pet_coefficients_0p5deg.nc')

# Function to read a spatially varying PET coefficient map and align it to the data grid
def coef_map(
    coef,
    like,
    prefix: str,
    dim_time: str='time',
    dim_lat: str='lat',
):
    """
    Reads a spatially varying coefficient map and aligns it to the grid of `like`, for use as
    `ch` in ETo_hargreaves or `alpha_pt` in ETo_priestley_taylor.
    :param coef: string; 'short' or 'tall' selects the bundled Aschonitis et al. (2017) 0.5 deg grid
                 (https://doi.org/10.5194/essd-9-615-2017) for that reference crop, i.e. the variable
                 `{prefix}_short` or `{prefix}_tall` of COEF_FILE; any other string is read as the path
                 of a NetCDF file holding either one data variable or the variable `{prefix}_short`/`_tall`
                 named by appending '::short' or '::tall' to the path
    :param like: xarray.DataArray on the target grid (e.g. tm or tn)
    :param prefix: string naming the coefficient, 'chs2' (Hargreaves-Samani) or 'apt' (Priestley-Taylor)
    :param dim_time: string representing the name of the time dimension of `like` (default 'time')
    :param dim_lat: string representing the name of the latitude dimension of `like` (default 'lat');
                    the longitude dimension is taken as the remaining dimension of `like`
    :return: returns a 2-D xarray.DataArray of the coefficient on the (lat, lon) grid of `like`
    """
    # Reading the coefficient map
    path, var = (COEF_FILE, f'{prefix}_{coef}') if coef in ('short', 'tall') else (coef.split('::') + [None])[:2]
    if var in ('short', 'tall'):
        var = f'{prefix}_{var}'
    with xr.open_dataset(path) as ds:
        if var is None:
            if len(ds.data_vars) != 1:
                raise ValueError(f"coef_map: {path} holds {list(ds.data_vars)}; append '::short' or '::tall' to the path")
            var = list(ds.data_vars)[0]
        m = ds[var].load()
    # Processing the map onto the target grid: matching the longitude convention, then nearest-neighbour
    # selection, after padding land cells by one 0.5 deg cell so that coastal cells of a finer grid are kept
    dim_lon = [d for d in like.dims if d not in (dim_time, dim_lat)]
    if len(dim_lon) != 1:
        raise ValueError(f"coef_map: cannot identify the longitude dimension of `like` among {like.dims}")
    dim_lon = dim_lon[0]
    if float(like[dim_lon].max()) > 180:
        m = m.assign_coords(lon=m['lon'] % 360).sortby('lon')
    nbrs = [m.shift(lon=1), m.shift(lon=-1), m.shift(lat=1), m.shift(lat=-1)]
    m = m.fillna(xr.concat(nbrs, dim='nbr').mean('nbr', skipna=True))
    m = m.reindex(lat=like[dim_lat].values, lon=like[dim_lon].values, method='nearest', tolerance=0.5)
    m = m.rename({'lat': dim_lat, 'lon': dim_lon}).assign_coords({dim_lat: like[dim_lat], dim_lon: like[dim_lon]})
    m.name = f'{var} from {os.path.basename(path)}'
    # Returning the aligned map
    return m

# Function to estimate the daily potential evapotranspiration using the Hargreaves-Samani method
def ETo_hargreaves(
    tm,
    tn,
    tx,
    ch: float=0.0023,
    lambd: float=2.45,
    lambd_varying: bool=False,
    dim_time: str='time',
    dim_lat: str='lat',
):
    """
    Estimates the daily potential evapotranspiration using the Hargreaves-Samani (1985) method
    :param tm: xarray.DataArray representing the mean daily temperature, in degree Celsius
    :param tn: xarray.DataArray representing the minimum daily temperature, in degree Celsius
    :param tx: xarray.DataArray representing the maximum daily temperature, in degree Celsius
    :param ch: float or xarray.DataArray representing the empirical coefficient by Hargreaves
               and Samani (1985) (S9.13); a global map of ch is given e.g. in Aschonitis et al.,
               2017 (https://doi.org/10.5194/essd-9-615-2017; use the short-crop grid for grass
               reference consistency), and may be passed as a 2-D DataArray broadcastable against tm,
               or as a string: 'short' or 'tall' reads the bundled grid (COEF_FILE), any other string
               is read as a NetCDF path (see coef_map); that map was calibrated with constant
               lambd = 2.45, so keep lambd_varying=False with it
    :param lambd: float representing the latent heat of vaporisation, 2.45 MJ kg-1 at 20 degree Celsius
    :param lambd_varying: boolean; if True, `lambd` is ignored and the latent heat of vaporisation is
                          computed from tm as 2.501 - 2.361e-3*tm, MJ kg-1 (FAO-56 Annex 3, eq. 3-1);
                          default False keeps the constant `lambd`
    :param dim_time: string representing the name of the time dimension (default 'time')
    :param dim_lat: string representing the name of the latitude dimension (default 'lat')
    :return: returns an xarray.DataArray of the estimated potential evapotranspiration, mm/day
    """
    # Computing the doy and lat from the data, using the caller-supplied dimension names
    doy = tm[dim_time].dt.dayofyear
    lat = tm[dim_lat]
    # Reading the coefficient map when ch is given as a crop key or a file path
    if isinstance(ch, str):
        ch = coef_map(ch, tm, 'chs2', dim_time=dim_time, dim_lat=dim_lat)
    # Computing the latent heat of vaporisation, MJ kg-1 (constant or temperature-dependent)
    if lambd_varying:
        lambd = 2.501 - 2.361e-3 * tm
    # Computing the estimated ETo
    td = tx-tn
    R_a = Ra(doy, lat)
    R_a = R_a.broadcast_like(tm)
    pet = ch*(tm+17.8)*(R_a/lambd)*(td**0.5)
    # Correcting the data
    pet = xr.where(tm < -17.8, 0., pet)
    pet = xr.where(td < 0, 0, pet)
    # Adding the metadata
    pet.name = 'pet'
    pet.attrs['standard_name'] = 'potential_evapotranspiration'
    pet.attrs['long_name'] = 'Potential Evapotranspiration'
    pet.attrs['units'] = 'mm day-1'
    pet.attrs['GRIB_name'] = 'PET'
    pet.attrs['var_desc'] = 'Potential evapotranspiration (Hargreaves-Samani method)'
    pet.attrs['latent_heat'] = 'temperature-dependent (FAO-56 eq. 3-1)' if lambd_varying else f'constant {lambd} MJ kg-1'
    # Recording the coefficient used (a map is described, not stored, as netCDF attrs must be scalars or 1-D)
    if isinstance(ch, xr.DataArray):
        pet.attrs['ch'] = f'spatially varying map ({ch.name})' if ch.ndim > 0 else float(ch)
    else:
        pet.attrs['ch'] = ch
    # Returning the results
    return pet

# Function to estimate the daily potential evapotranspiration using the Oudin et al. (2005) method
def ETo_oudin(
    tm,
    K1: float=100.0,
    K2: float=5.0,
    lambd: float=2.45,
    lambd_varying: bool=False,
    rho: float=1000.0,
    dim_time: str='time',
    dim_lat: str='lat',
):
    """
    Estimates the daily potential evapotranspiration using the temperature-based formula of
    Oudin et al. (2005), Journal of Hydrology 303, 290-306, eq. 3:
        PE = Re / (lambd * rho) * (Ta + K2) / K1   if Ta + K2 > 0
        PE = 0                                     otherwise
    where Re is the extraterrestrial radiation, which depends only on latitude and day of year.
    The constants K1 = 100 and K2 = 5 were calibrated to maximise the streamflow efficiency of
    lumped rainfall-runoff models (GR4J and TOPMO) over 308 catchments, not to reproduce a
    reference-crop evapotranspiration, so the output is a hydrological PE input and is not
    comparable in magnitude with FAO-56 Penman-Monteith ETo.
    WARNING: in the original paper Ta is the mean daily air temperature derived from the
    long-term average (i.e. an interannual daily climatology). This function applies the formula
    to whatever `tm` is supplied; passing actual daily temperatures (the usual practice, e.g.
    in airGR) is required for drought applications but departs from the calibration setting.
    :param tm: xarray.DataArray representing the mean daily air temperature, in degree Celsius
    :param K1: float representing the temperature scaling constant, degree Celsius (default 100)
    :param K2: float representing the temperature offset constant, degree Celsius (default 5);
               PE is zero when tm <= -K2
    :param lambd: float representing the latent heat of vaporisation, 2.45 MJ kg-1 at 20 degree Celsius
                  (value not stated numerically in Oudin et al., 2005; FAO-56 value used)
    :param lambd_varying: boolean; if True, `lambd` is ignored and the latent heat of vaporisation is
                          computed from tm as 2.501 - 2.361e-3*tm, MJ kg-1 (FAO-56 Annex 3, eq. 3-1),
                          which is the choice made by the pyet implementation; default False keeps
                          the constant `lambd`
    :param rho: float representing the density of water, 1000 kg m-3
    :param dim_time: string representing the name of the time dimension (default 'time')
    :param dim_lat: string representing the name of the latitude dimension (default 'lat')
    :return: returns an xarray.DataArray of the estimated potential evapotranspiration, mm/day
    """
    # Computing the doy and lat from the data, using the caller-supplied dimension names
    doy = tm[dim_time].dt.dayofyear
    lat = tm[dim_lat]
    # Computing the extraterrestrial radiation Ra (MJ m-2 d-1)
    R_a = Ra(doy, lat)
    R_a = R_a.broadcast_like(tm)
    # Computing the latent heat of vaporisation, MJ kg-1 (constant or temperature-dependent)
    if lambd_varying:
        lambd = 2.501 - 2.361e-3 * tm
    # Computing the estimated PE; Re/(lambd*rho) is in m/day, hence the factor 1000 to mm/day
    pet = 1000.0 * (R_a / (lambd * rho)) * (tm + K2) / K1
    # Correcting the data below the temperature threshold (written this way so NaN cells stay NaN)
    pet = xr.where(tm + K2 <= 0, 0., pet)
    # Adding the metadata
    pet.name = 'pet'
    pet.attrs['standard_name'] = 'potential_evapotranspiration'
    pet.attrs['long_name'] = 'Potential Evapotranspiration'
    pet.attrs['units'] = 'mm day-1'
    pet.attrs['GRIB_name'] = 'PET'
    pet.attrs['var_desc'] = 'Potential evapotranspiration (Oudin et al., 2005 method)'
    pet.attrs['K1'] = K1
    pet.attrs['K2'] = K2
    pet.attrs['latent_heat'] = 'temperature-dependent (FAO-56 eq. 3-1)' if lambd_varying else f'constant {lambd} MJ kg-1'
    # Returning the results
    return pet

# Function to estimate the monthly potential evapotranspiration using the Thornthwaite method
def ETo_thornthwaite(
    tm,
    dim_time: str='time',
    dim_lat: str='lat',
    pet_cap: float=900.,
    clim_period: tuple=None,
):
    """
    Estimates the monthly potential evapotranspiration using the Thornthwaite (1948) method,
    following the NCL implementation.
    The Thornthwaite formulation depends on the annual heat index I, computed from the
    climatological monthly mean temperature. By default the climatology is taken over the
    full input window: this means the result depends on the length of the input series, and
    running this function on overlapping but differently-bounded slices will yield different
    PET values for shared years. To decouple the climatology from the input slice (e.g. to
    use a fixed 1981-2010 reference), pass `clim_period`.
    :param tm: xarray.DataArray representing the monthly mean temperature, in degree Celsius;
               daily input is also accepted and will be aggregated to monthly internally
    :param dim_time: string representing the name of the time dimension (default 'time')
    :param dim_lat: string representing the name of the latitude dimension (default 'lat')
    :param pet_cap: float representing the upper cap on monthly PET, mm/month (default 900);
                    follows the NCL implementation to clip unphysical values in extreme regimes
    :param clim_period: optional tuple (start, end) of strings or datetime-like objects
                        delimiting the reference period over which the heat index I is
                        computed (e.g. ('1981-01-01', '2010-12-31'));
                        if None, I is computed over the full input window
    :return: returns an xarray.DataArray of the estimated monthly potential evapotranspiration, mm/month
    """
    # Detecting whether the input is already monthly to avoid silent realignment
    inferred_freq = xr.infer_freq(tm[dim_time]) if tm[dim_time].size > 2 else None
    is_monthly = inferred_freq is not None and inferred_freq.startswith(('M', 'MS'))
    if not is_monthly:
        if inferred_freq is None:
            warnings.warn(
                "ETo_thornthwaite: could not infer the time-axis frequency of `tm`; "
                "assuming sub-monthly input and resampling to month-start ('1MS'). "
                "If the input is already monthly with non-standard stamps, this may "
                "shift the time axis."
            )
        tm = tm.resample(**{dim_time: '1MS'}).mean()
    elif inferred_freq != 'MS':
        warnings.warn(
            f"ETo_thornthwaite: input `tm` is monthly with frequency '{inferred_freq}'; "
            "re-stamping to month-start ('1MS')."
        )
        tm = tm.resample(**{dim_time: '1MS'}).mean()
    # Computing the climatological monthly mean temperature and the heat index components
    if clim_period is not None:
        tm_clim_input = tm.sel(**{dim_time: slice(*clim_period)})
        if tm_clim_input[dim_time].size == 0:
            raise ValueError(
                f"ETo_thornthwaite: clim_period={clim_period} selects no time steps "
                f"from the input (input range: "
                f"{tm[dim_time].min().values} to {tm[dim_time].max().values})."
            )
    else:
        tm_clim_input = tm
    t_clim = tm_clim_input.groupby(f'{dim_time}.month').mean(dim=dim_time)
    i_clim = (t_clim.where(t_clim > 0, 0) / 5.0) ** 1.514
    # Computing the annual heat index I (sum over the 12 climatological months)
    I = i_clim.sum(dim='month')
    # Computing the empirical exponent a (Thornthwaite, 1948)
    a = (6.75e-7 * I**3) - (7.71e-5 * I**2) + (1.792e-2 * I) + 0.49239
    # Computing the unadjusted PET, mm/month
    I_safe = I.where(I > 0, 1)
    pet_unadjusted = 16.0 * ((10.0 * tm.where(tm > 0, 0)) / I_safe) ** a
    pet_unadjusted = pet_unadjusted.where((tm > 0) & (I > 0), 0)
    # Computing the day-length correction factor L_clim from solar geometry
    doy_mid = xr.DataArray(
        [15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349],
        coords={'month': np.arange(1, 13)},
        dims='month',
    )
    lat_rad = radians(tm[dim_lat])
    # Computing the solar declination
    delta = 0.409 * sin((2 * pi / 365.0) * doy_mid - 1.39)
    # Computing the sunset hour angle, with clipping to handle polar day/night
    tan_prod = -tan(lat_rad) * tan(delta)
    tan_prod = tan_prod.clip(-1.0, 1.0)
    ws = arccos(tan_prod)
    # Computing the average monthly daylight hours
    L_clim = (24.0 / pi) * ws
    # Applying the daylight and month-length corrections: (L / 12) * (N / 30)
    pet = pet_unadjusted.groupby(f'{dim_time}.month') * (L_clim / 12.0)
    days_in_month = tm[dim_time].dt.days_in_month
    pet = pet * (days_in_month / 30.0)
    # Capping unphysical values and removing helper coordinates
    pet = xr.where(pet > pet_cap, pet_cap, pet)
    pet = xr.where(pet < 0, 0, pet)
    if 'month' in pet.coords:
        pet = pet.drop_vars('month')
    # Adding the metadata
    pet.name = 'pet'
    pet.attrs['standard_name'] = 'potential_evapotranspiration'
    pet.attrs['long_name'] = 'Potential Evapotranspiration'
    pet.attrs['units'] = 'mm month-1'
    pet.attrs['GRIB_name'] = 'PET'
    pet.attrs['var_desc'] = 'Potential evapotranspiration (Thornthwaite method)'
    # Returning the results
    return pet

# Function to estimate the daily reference evapotranspiration using the FAO-56 Penman-Monteith method
def ETo_penman_monteith(
    tn,
    tx,
    rs,
    u2,
    ea,
    z,
    tm=None,
    reference: str='grass',
    albedo: float=0.23,
    sigma: float=4.903e-9,
    G: float=0.0,
    dim_time: str='time',
    dim_lat: str='lat',
):
    """
    Estimates the daily reference evapotranspiration using the standardised Penman-Monteith
    method (Allen et al., 1998, FAO Irrigation and Drainage Paper 56; ASCE-EWRI, 2005)
    :param tn: xarray.DataArray representing the minimum daily air temperature, in degree Celsius
    :param tx: xarray.DataArray representing the maximum daily air temperature, in degree Celsius
    :param rs: xarray.DataArray representing the incoming shortwave (solar) radiation at the surface, MJ m-2 d-1
    :param u2: xarray.DataArray representing the wind speed at 2 m above the ground, m s-1;
    :param ea: xarray.DataArray representing the actual vapour pressure, kPa;
    :param z: float or xarray.DataArray representing the elevation above sea level, m;
              accepts a scalar or a 2-D (lat, lon) field (e.g. from a DEM regridded to the data grid)
    :param tm: xarray.DataArray representing the mean daily air temperature, in degree Celsius;
               if None, computed as (tn+tx)/2 following FAO-56
    :param reference: string selecting the reference crop, one of:
        'grass'   -> FAO-56 short reference, 0.12 m grass, rc=70 s m-1 (Cn=900, Cd=0.34). DEFAULT.
        'alfalfa' -> ASCE-EWRI tall reference, 0.50 m alfalfa, rc=45 s m-1 (Cn=1600, Cd=0.38).
                     Default of the SWAT model. Yields higher PET than 'grass', the ratio is strongly 
                     wind-dependent: 1.02 at u2 = 0.2 m/s rising to 1.46 at 8 m/s.
                     See the skill `domain-surface-hydrology`.
        Aliases 'short' and 'tall' are accepted for 'grass' and 'alfalfa' respectively.
    :param albedo: float or xarray.DataArray representing the surface albedo, default 0.23
                   (FAO-56 reference grass surface); accepts a scalar or a spatially-variant map
                   (e.g. a land-cover-derived albedo field broadcast against the data grid)
    :param sigma: float representing the Stefan-Boltzmann constant, 4.903e-9 MJ K-4 m-2 d-1 (FAO-56)
    :param G: float or xarray.DataArray representing the soil heat flux density, MJ m-2 d-1;
              default 0 at daily timescale (FAO-56 standard assumption); a non-zero value or a
              (time, lat, lon) field can be supplied for sub-daily timescales or non-standard surfaces
    :param dim_time: string representing the name of the time dimension (default 'time')
    :param dim_lat: string representing the name of the latitude dimension (default 'lat')
    :return: returns an xarray.DataArray of the estimated daily reference evapotranspiration, mm/day
    """
    # Selecting the reference-crop coefficients (ASCE-EWRI standardised form)
    references = {
        'grass':   (900.0,  0.34),
        'short':   (900.0,  0.34),
        'alfalfa': (1600.0, 0.38),
        'tall':    (1600.0, 0.38),
    }
    if reference not in references:
        raise ValueError(
            f"Unknown reference crop '{reference}'. "
            f"Available references: {sorted(set(references.keys()))}."
        )
    Cn, Cd = references[reference]
    # Computing the mean daily air temperature if not provided
    if tm is None:
        tm = (tn + tx) / 2.0
    # Computing the saturation vapour pressure at tn and tx, kPa (FAO-56 eq. 11)
    es_tn = 0.6108 * exp((17.27 * tn) / (tn + 237.3))
    es_tx = 0.6108 * exp((17.27 * tx) / (tx + 237.3))
    es = (es_tn + es_tx) / 2.0
    # Computing the slope of the saturation vapour pressure curve, kPa degC-1 (FAO-56 eq. 13)
    delta_vp = 4098.0 * (0.6108 * exp((17.27 * tm) / (tm + 237.3))) / ((tm + 237.3) ** 2)
    # Computing the atmospheric pressure from elevation, kPa (FAO-56 eq. 7)
    P = 101.3 * (((293.0 - 0.0065 * z) / 293.0) ** 5.26)
    # Computing the psychrometric constant, kPa degC-1 (FAO-56 eq. 8)
    gamma = 0.000665 * P
    # Computing the extraterrestrial radiation Ra (MJ m-2 d-1) using the existing helper
    doy = tn[dim_time].dt.dayofyear
    lat = tn[dim_lat]
    R_a = Ra(doy, lat)
    R_a = R_a.broadcast_like(tn)
    # Computing the clear-sky solar radiation Rso, MJ m-2 d-1 (FAO-56 eq. 37)
    R_so = (0.75 + 2e-5 * z) * R_a
    # Computing the net shortwave radiation Rns, MJ m-2 d-1 (FAO-56 eq. 38)
    R_ns = (1.0 - albedo) * rs
    # Computing the net longwave radiation Rnl, MJ m-2 d-1 (FAO-56 eq. 39)
    # Rso is guarded against zero (polar night) to avoid division by zero in the cloudiness term
    R_so_safe = xr.where(R_so > 0, R_so, 1)
    rs_over_rso = (rs / R_so_safe).clip(0.0, 1.0)
    cloud_term = 1.35 * rs_over_rso - 0.35
    tnK4 = (tn + 273.16) ** 4
    txK4 = (tx + 273.16) ** 4
    R_nl = sigma * ((tnK4 + txK4) / 2.0) * (0.34 - 0.14 * (ea ** 0.5)) * cloud_term
    # Computing the net radiation at the surface, MJ m-2 d-1 (FAO-56 eq. 40)
    R_n = R_ns - R_nl
    # Computing the standardised Penman-Monteith reference ET, mm/day
    # (FAO-56 eq. 6 for the grass reference; ASCE-EWRI standardised form for either reference)
    num = 0.408 * delta_vp * (R_n - G) + gamma * (Cn / (tm + 273.0)) * u2 * (es - ea)
    den = delta_vp + gamma * (1.0 + Cd * u2)
    pet = num / den
    # Correcting for non-physical negative values (can occur in winter at high latitudes)
    pet = xr.where(pet < 0, 0, pet)
    # Adding the metadata
    pet.name = 'pet'
    pet.attrs['standard_name'] = 'water_potential_evapotranspiration_amount'
    pet.attrs['long_name'] = 'Reference Evapotranspiration'
    pet.attrs['units'] = 'mm day-1'
    pet.attrs['GRIB_name'] = 'PET'
    if reference in ('grass', 'short'):
        pet.attrs['var_desc'] = 'Reference evapotranspiration (FAO-56 Penman-Monteith, grass reference)'
    else:
        pet.attrs['var_desc'] = 'Reference evapotranspiration (ASCE-EWRI Penman-Monteith, alfalfa reference)'
    pet.attrs['reference_crop'] = reference
    # Returning the results
    return pet


# Defining the function to compute PET using the Priestley-Taylor method
def ETo_priestley_taylor(
    tn,
    tx,
    rs,
    ea,
    z,
    tm=None,
    alpha_pt: float=1.28,
    albedo: float=0.23,
    sigma: float=4.903e-9,
    G: float=0.0,
    dim_time: str='time',
    dim_lat: str='lat',
):
    """
    Estimates the daily potential evapotranspiration using the Priestley-Taylor method
    (Priestley and Taylor, 1972), in the form adopted by the SWAT theoretical documentation
    (version 2009, eq. 2:2.2.23). The aerodynamic term of the combination equation is dropped
    and the energy term is scaled by an empirical coefficient.
    Wind speed is NOT required, which is the practical reason to prefer this method over
    Penman-Monteith when wind data are absent or unreliable.
    WARNING: the method assumes low advection. In semi-arid and arid settings, where the
    advective component of the energy balance is significant, it UNDERESTIMATES potential
    evapotranspiration. Flag this whenever it is applied over a dry domain, and see the skill
    `domain-surface-hydrology`.
    :param tn: xarray.DataArray representing the minimum daily air temperature, in degree Celsius
    :param tx: xarray.DataArray representing the maximum daily air temperature, in degree Celsius
    :param rs: xarray.DataArray representing the incoming shortwave (solar) radiation at the surface, MJ m-2 d-1
    :param ea: xarray.DataArray representing the actual vapour pressure, kPa
    :param z: float or xarray.DataArray representing the elevation above sea level, m;
              accepts a scalar or a 2-D (lat, lon) field (e.g. from a DEM regridded to the data grid)
    :param tm: xarray.DataArray representing the mean daily air temperature, in degree Celsius;
               if None, computed as (tn+tx)/2
    :param alpha_pt: float or xarray.DataArray representing the Priestley-Taylor coefficient, default 1.28
                     (the SWAT value); 1.26 is the value most often quoted from the original paper for humid
                     conditions. A 2-D map aligned to the data grid is accepted, e.g. the short-crop grid of
                     Aschonitis et al. (2017, https://doi.org/10.5194/essd-9-615-2017), which was calibrated
                     with the FAO-56 constants (lambda = 2.45) rather than the SWAT expressions used here;
                     as a string, 'short' or 'tall' reads the bundled grid (COEF_FILE) and any other string
                     is read as a NetCDF path (see coef_map)
    :param albedo: float or xarray.DataArray representing the surface albedo, default 0.23
    :param sigma: float representing the Stefan-Boltzmann constant, 4.903e-9 MJ K-4 m-2 d-1
    :param G: float or xarray.DataArray representing the soil heat flux density, MJ m-2 d-1;
              default 0 at daily timescale, which is also what SWAT assumes on every day
    :param dim_time: string representing the name of the time dimension (default 'time')
    :param dim_lat: string representing the name of the latitude dimension (default 'lat')
    :return: returns an xarray.DataArray of the estimated daily potential evapotranspiration, mm/day
    """
    # Computing the mean daily air temperature if not provided
    if tm is None:
        tm = (tn + tx) / 2.0
    # Reading the coefficient map when alpha_pt is given as a crop key or a file path
    if isinstance(alpha_pt, str):
        alpha_pt = coef_map(alpha_pt, tn, 'apt', dim_time=dim_time, dim_lat=dim_lat)
    # Computing the slope of the saturation vapour pressure curve, kPa degC-1 (FAO-56 eq. 13)
    delta_vp = 4098.0 * (0.6108 * exp((17.27 * tm) / (tm + 237.3))) / ((tm + 237.3) ** 2)
    # Computing the latent heat of vaporisation, MJ kg-1 (SWAT eq. 1:2.3.6, after Harrison 1963)
    lambda_lh = 2.501 - 2.361e-3 * tm
    # Computing the atmospheric pressure from elevation, kPa (FAO-56 eq. 7)
    P = 101.3 * (((293.0 - 0.0065 * z) / 293.0) ** 5.26)
    # Computing the psychrometric constant, kPa degC-1 (SWAT eq. 1:2.3.7, cp = 1.013e-3 MJ kg-1 degC-1)
    gamma = (1.013e-3 * P) / (0.622 * lambda_lh)
    # Computing the extraterrestrial radiation Ra (MJ m-2 d-1) using the existing helper
    doy = tn[dim_time].dt.dayofyear
    lat = tn[dim_lat]
    R_a = Ra(doy, lat)
    R_a = R_a.broadcast_like(tn)
    # Computing the clear-sky solar radiation Rso, MJ m-2 d-1 (FAO-56 eq. 37)
    R_so = (0.75 + 2e-5 * z) * R_a
    # Computing the net shortwave radiation Rns, MJ m-2 d-1 (FAO-56 eq. 38)
    R_ns = (1.0 - albedo) * rs
    # Computing the net longwave radiation Rnl, MJ m-2 d-1 (FAO-56 eq. 39)
    # Rso is guarded against zero (polar night) to avoid division by zero in the cloudiness term
    R_so_safe = xr.where(R_so > 0, R_so, 1)
    rs_over_rso = (rs / R_so_safe).clip(0.0, 1.0)
    cloud_term = 1.35 * rs_over_rso - 0.35
    tnK4 = (tn + 273.16) ** 4
    txK4 = (tx + 273.16) ** 4
    R_nl = sigma * ((tnK4 + txK4) / 2.0) * (0.34 - 0.14 * (ea ** 0.5)) * cloud_term
    # Computing the net radiation at the surface, MJ m-2 d-1 (FAO-56 eq. 40)
    R_n = R_ns - R_nl
    # Computing the Priestley-Taylor PET, mm/day (SWAT eq. 2:2.2.23)
    pet = alpha_pt * (delta_vp / (delta_vp + gamma)) * (R_n - G) / lambda_lh
    # Correcting for non-physical negative values (can occur in winter at high latitudes)
    pet = xr.where(pet < 0, 0, pet)
    # Restoring the dimension order of the inputs (a 2-D alpha_pt, z or albedo map would otherwise lead)
    pet = pet.transpose(*tn.dims, ...)
    # Adding the metadata
    pet.name = 'pet'
    pet.attrs['standard_name'] = 'water_potential_evapotranspiration_amount'
    pet.attrs['long_name'] = 'Potential Evapotranspiration'
    pet.attrs['units'] = 'mm day-1'
    pet.attrs['GRIB_name'] = 'PET'
    pet.attrs['var_desc'] = 'Potential evapotranspiration (Priestley-Taylor method)'
    # Recording the coefficient used (a map is described, not stored, as netCDF attrs must be scalars or 1-D)
    if isinstance(alpha_pt, xr.DataArray):
        pet.attrs['alpha_pt'] = f'spatially varying map ({alpha_pt.name})' if alpha_pt.ndim > 0 else float(alpha_pt)
    else:
        pet.attrs['alpha_pt'] = alpha_pt
    # Returning the results
    return pet
