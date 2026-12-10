"""PET tests. FAO-56 values are from Allen et al. (1998), FAO Irrigation and Drainage Paper 56,
chapter 4, Example 18 (Uccle, Brussels, 6 July; 50°48'N, 100 m): ETo = 3.88 mm/day, Ra = 41.09 MJ m-2 day-1,
u2 = 0.748 x 2.78 = 2.078 m/s."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xnc_drought import pet


def _field(value, time=("2023-07-06",), lat=(50.8,)):
    t = pd.to_datetime(list(time))
    return xr.DataArray(np.full((len(t), len(lat), 1), value, dtype="float64"), dims=("time", "lat", "lon"),
                        coords={"time": t, "lat": list(lat), "lon": [4.35]})


def test_fao56_example18_penman_monteith():
    e = pet.ETo_penman_monteith(tn=_field(12.3), tx=_field(21.5), rs=_field(22.07), u2=_field(2.078),
                                ea=_field(1.409), z=_field(100.0))
    assert float(e.squeeze()) == pytest.approx(3.88, abs=0.01)
    assert e.attrs["units"].startswith("mm")


def test_fao56_example18_radiation_and_wind():
    assert float(np.asarray(pet.Ra(187, 50.8))) == pytest.approx(41.09, rel=2e-3)   # FAO rounds intermediates
    assert float(pet.uz_to_u2(2.78, 10.0)) == pytest.approx(2.078, abs=2e-3)


def test_dispatcher_and_unknown_method():
    tm = _field(18.0)
    a = pet.ETo(method="hargreaves", tm=tm, tn=_field(12.3), tx=_field(21.5))
    b = pet.ETo_hargreaves(tm=tm, tn=_field(12.3), tx=_field(21.5))
    xr.testing.assert_identical(a, b)
    with pytest.raises(ValueError, match="Unknown PET method"):
        pet.ETo(method="blaney_criddle", tm=tm)


def test_temperature_methods_physically_sensible():
    days = pd.date_range("2023-01-01", "2023-12-31", freq="D")
    tm = _field(15.0, time=days) + 10 * np.sin(2 * np.pi * (days.dayofyear.values - 110) / 365)[:, None, None]
    tn, tx = tm - 5, tm + 5
    h = pet.ETo_hargreaves(tm=tm, tn=tn, tx=tx)
    o = pet.ETo_oudin(tm=tm)
    for e in (h, o):
        assert float(e.min()) >= 0
        summer = float(e.sel(time=slice("2023-06-15", "2023-07-15")).mean())
        winter = float(e.sel(time=slice("2023-12-15", "2023-12-31")).mean())
        assert summer > 3 * winter
    hotter = pet.ETo_hargreaves(tm=tm + 2, tn=tn + 2, tx=tx + 2)
    assert (hotter >= h).all()


def test_bundled_coefficient_grid_is_used():
    pytest.importorskip("netCDF4")
    tm = _field(20.0)
    short = pet.ETo_hargreaves(tm=tm, tn=_field(14.0), tx=_field(26.0), ch="short")
    const = pet.ETo_hargreaves(tm=tm, tn=_field(14.0), tx=_field(26.0))
    assert np.isfinite(short).all() and float(short.squeeze()) > 0
    assert float(short.squeeze()) != pytest.approx(float(const.squeeze()), rel=1e-6)
