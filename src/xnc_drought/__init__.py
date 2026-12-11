"""xnc-drought: fast, multi-core standardised drought indices for gridded data.

Standardised indices (SPI, SPEI, SSMI, SQI and any standardised index of a
user-chosen variable) are computed from NetCDF files or xarray objects with
dask-parallel distribution fitting. Potential evapotranspiration, the input
of SPEI, is in :mod:`xnc_drought.pet`, and extreme value analysis (GEV and
generalised Pareto return levels) in :mod:`xnc_drought.extremes`.
"""
__version__ = "0.1.0"

from .indices import (
    spi, spei, ssmi, sqi,
    compute_standardized_indicator, fit_dist_params,
    get_dask_client, get_dist,
)
from . import extremes, pet  # noqa: F401

__all__ = [
    "spi", "spei", "ssmi", "sqi",
    "compute_standardized_indicator", "fit_dist_params",
    "get_dask_client", "get_dist", "__version__",
]
