import numpy as np
import pandas as pd
import pytest
import xarray as xr


def synth(freq="monthly", years=(1981, 2020), seed=0, zeros=0.15, shift=0.0, nlat=4, nlon=5, calendar=None):
    """Seasonal gamma-distributed field with a share of exact zeros, on a small lat/lon grid."""
    if calendar is not None:
        t = xr.date_range(f"{years[0]}-01-01", f"{years[1]}-12-01", freq="MS", calendar=calendar, use_cftime=True)
        month = np.array([d.month for d in t])
    elif freq == "dekadal":
        t = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-31", freq="D")
        t = t[t.day.isin([1, 11, 21])]
        month = t.month.values
    elif freq == "daily":
        t = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-31", freq="D")
        month = t.month.values
    else:
        t = pd.date_range(f"{years[0]}-01-01", f"{years[1]}-12-01", freq="MS")
        month = t.month.values
    rng = np.random.default_rng(seed)
    lat = np.linspace(40, 45, nlat)
    lon = np.linspace(5, 12, nlon)
    x = rng.gamma(2.0, 30.0, (len(t), nlat, nlon)) * (1 + 0.5 * np.sin(2 * np.pi * month / 12))[:, None, None]
    x[rng.random(x.shape) < zeros] = 0.0
    x = x + shift
    return xr.DataArray(x.astype("float32"), dims=("time", "lat", "lon"),
                        coords={"time": t, "lat": lat, "lon": lon}, name="v")


@pytest.fixture
def monthly():
    return synth("monthly")


@pytest.fixture
def monthly_wb():
    """Climatic water balance (P - PET): continuous, can be negative."""
    return synth("monthly", zeros=0.0, shift=-60.0, seed=4)
