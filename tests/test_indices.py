import netCDF4
import numpy as np
import pytest
import xarray as xr
from scipy import stats

import xnc_drought as xd
from xnc_tools import write_nc_xr

from conftest import synth

KW = dict(var_name="v", periodicity="monthly", ncores=1)


def _z(result, name):
    return result[0][name]


# ---- statistical behaviour --------------------------------------------------------
def test_spi_is_standard_normal_over_the_reference_period(monthly):
    # With zeros: right first two moments (zeros form a point mass at ppf(pzero), so no KS test)
    z = _z(xd.spi(var=monthly, agg_period=[3], reference_period=[1981, 2020], **KW), "spi")
    v = z.values[np.isfinite(z.values)]
    assert abs(v.mean()) < 0.05 and abs(v.std() - 1) < 0.05
    # Without zeros, 1-month values are exactly gamma per calendar month: SPI must be N(0, 1)
    wet = synth(zeros=0.0, seed=7)
    w = _z(xd.spi(var=wet, agg_period=[1], **KW), "spi").values.ravel()
    assert stats.kstest(w[np.isfinite(w)], "norm").pvalue > 0.01


def test_spei_is_standard_normal(monthly_wb):
    z = _z(xd.spei(var=monthly_wb, agg_period=[6], **KW), "spei")
    v = z.values[np.isfinite(z.values)]
    assert abs(v.mean()) < 0.05 and abs(v.std() - 1) < 0.05


def test_zero_months_take_the_probability_of_zero(monthly):
    out, pars = xd.spi(var=monthly, agg_period=[1], reference_period=[1981, 2010], return_params=True, **KW)
    z, p0 = out[0]["spi"], pars[0]["pzero"]
    zero = (monthly == 0) & (monthly.time.dt.year <= 2010)
    t, i, j = np.where(zero.values)
    for k in range(0, len(t), 97):
        m = int(monthly.time.dt.month[t[k]])
        expected = stats.norm.ppf(float(p0.sel(cal_position=m).isel(lat=i[k], lon=j[k])))
        assert float(z[t[k], i[k], j[k]]) == pytest.approx(expected, abs=1e-5)


def test_pzero_counts_valid_values_only(monthly):
    da = monthly.copy()
    da[0:12, 0, 0] = np.nan                                     # first year missing in one pixel
    _, pars = xd.spi(var=da, agg_period=[1], reference_period=[1981, 2010], return_params=True, **KW)
    p0 = pars[0]["pzero"].isel(lat=0, lon=0)
    ref = da.isel(lat=0, lon=0).sel(time=slice("1981", "2010"))
    for m in (1, 6, 12):
        s = ref.where(ref.time.dt.month == m, drop=True)
        assert float(p0.sel(cal_position=m)) == pytest.approx(float((s <= 0.01).sum() / s.notnull().sum()), abs=1e-6)


# ---- missing values -------------------------------------------------------------
@pytest.mark.parametrize("fn", ["spi", "sqi"])
def test_missing_values_stay_missing(monthly, fn):
    da = monthly.copy()
    da[100, 1, 1] = np.nan
    da[:, 0, 0] = np.nan                                        # an all-missing pixel (e.g. sea)
    z = _z(getattr(xd, fn)(var=da, agg_period=[1, 3], **KW), fn)
    assert np.isnan(float(z[100, 1, 1]))
    assert z.isel(lat=0, lon=0).isnull().all()
    assert np.isfinite(z.isel(lat=2, lon=2)).sum() > 400


# ---- paths and workflows ----------------------------------------------------------
def test_one_call_equals_two_step(monthly, tmp_path):
    one = xd.spi(var=monthly, agg_period=[1, 3, 6], reference_period=[1981, 2010], **KW)
    pf = str(tmp_path / "par.nc")
    xd.fit_dist_params(var=monthly, var_name="v", distribution="gam", method="lmom", reference_period=[1981, 2010],
                       periodicity="monthly", agg_period=[1, 3, 6], agg_fun="sum", no_negative_values=True,
                       compute_pzero=True, remove_zeros_fit=True, min_value=0.01, par_file=pf, ncores=1)
    two = xd.spi(var=monthly, agg_period=[1, 3, 6], par_file=pf, **KW)
    for a, b in zip(one, two):
        np.testing.assert_array_equal(a["spi"].values, b["spi"].values)


def test_one_call_equals_two_step_with_lead_in(monthly, tmp_path):
    # Record starts before the reference period: the step that precedes it must not enter the SPI-1 fit
    one = xd.spi(var=monthly, agg_period=[1, 3], reference_period=[1991, 2010], **KW)
    pf = str(tmp_path / "par.nc")
    xd.fit_dist_params(var=monthly, var_name="v", distribution="gam", method="lmom", reference_period=[1991, 2010],
                       periodicity="monthly", agg_period=[1, 3], agg_fun="sum", no_negative_values=True,
                       compute_pzero=True, remove_zeros_fit=True, min_value=0.01, par_file=pf, ncores=1)
    two = xd.spi(var=monthly, agg_period=[1, 3], par_file=pf, **KW)
    for a, b in zip(one, two):
        np.testing.assert_array_equal(a["spi"].values, b["spi"].values)


def test_rolling_accumulation_independent_of_bottleneck(monthly):
    # xarray uses bottleneck's running-window kernels when installed; in float32 they drift from numpy.
    # Accumulating in float64 must give the same SPI with and without bottleneck.
    pytest.importorskip("bottleneck")
    res = {}
    for use_bn in (True, False):
        with xr.set_options(use_bottleneck=use_bn):
            res[use_bn] = [o["spi"].values for o in xd.spi(var=monthly, agg_period=[3, 12], reference_period=[1981, 2010], **KW)]
    for a, b in zip(res[True], res[False]):
        np.testing.assert_array_equal(a, b)


def test_single_unaccumulated_period_respects_periods(monthly):
    # agg_period=[1] alone takes the no-accumulation branch: same fit and same time axis as within [1, 3]
    alone = xd.spi(var=monthly, agg_period=[1], reference_period=[1991, 2010], computation_period=[1995, 2020], **KW)[0]["spi"]
    pair = xd.spi(var=monthly, agg_period=[1, 3], reference_period=[1991, 2010], computation_period=[1995, 2020], **KW)[0]["spi"]
    assert str(alone.time.values[0])[:7] == "1995-01"
    np.testing.assert_array_equal(alone.values, pair.values)


def test_parallel_equals_serial(monthly):
    a = xd.spi(var=monthly, agg_period=[3], **KW)[0]["spi"].values
    b = xd.spi(var=monthly, agg_period=[3], **{**KW, "ncores": 2})[0]["spi"].values
    np.testing.assert_array_equal(a, b)


def test_file_input_equals_in_memory(monthly, tmp_path):
    f = write_nc_xr(monthly, tmp_path / "p.nc", dtype=None)
    a = xd.spi(var=monthly, agg_period=[3], **KW)[0]["spi"].values
    b = xd.spi(var=f, agg_period=[3], **KW)[0]["spi"].values
    np.testing.assert_array_equal(a, b)


def test_reference_period_outside_computation_period(monthly):
    full = xd.spi(var=monthly, agg_period=[3], reference_period=[1981, 2010], **KW)[0]["spi"]
    late = xd.spi(var=monthly, agg_period=[3], reference_period=[1981, 2010], computation_period=[2011, 2020], **KW)[0]["spi"]
    assert str(late.time.values[0])[:7] == "2011-01"
    np.testing.assert_array_equal(late.values, full.sel(time=slice("2011", "2020")).values)


def test_daily_input_is_aggregated_to_monthly():
    daily = synth("daily", years=(1991, 2020), zeros=0.4, nlat=2, nlon=2)
    monthly = daily.resample(time="MS").sum()
    a = xd.spi(var=daily, var_name="v", periodicity="monthly", agg_period=[3], ncores=1)[0]["spi"]
    b = xd.spi(var=monthly, var_name="v", periodicity="monthly", agg_period=[3], ncores=1)[0]["spi"]
    np.testing.assert_allclose(a.values, b.values, rtol=1e-5, atol=1e-5)
    assert str(a.time.values[0])[:10] == "1991-01-01"


def test_dekadal_in_memory_equals_file(tmp_path):
    dek = synth("dekadal", years=(1991, 2020), seed=1)
    f = write_nc_xr(dek, tmp_path / "d.nc", dtype=None)
    a = xd.spi(var=dek, var_name="v", periodicity="dekadal", agg_period=[1, 9], ncores=1)
    b = xd.spi(var=f, var_name="v", periodicity="dekadal", agg_period=[1, 9], ncores=1)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x["spi"].values, y["spi"].values)
    v = a[1]["spi"].values
    assert abs(np.nanmean(v[np.isfinite(v)])) < 0.05


def test_periodicity_is_inferred(monthly):
    a = xd.spi(var=monthly, var_name="v", agg_period=[3], ncores=1)[0]
    assert a.attrs["frequency"] == "monthly"


def test_cftime_noleap_calendar():
    pytest.importorskip("cftime")
    da = synth(calendar="noleap", years=(1991, 2020))
    z = xd.spi(var=da, var_name="v", periodicity="monthly", agg_period=[3], ncores=1)[0]["spi"]
    v = z.values[np.isfinite(z.values)]
    assert v.size > 0.9 * z.size and abs(v.mean()) < 0.1


# ---- distributions and options ----------------------------------------------------
def test_gamma_mle_and_beta_ssmi():
    wet = synth(zeros=0.0, seed=2)
    z = xd.compute_standardized_indicator(var=wet, var_name="v", distribution="gamma", method="MLE", agg_period=[3],
                                          agg_fun="sum", periodicity="monthly", indicator_varname="x", ncores=1)[0]["x"]
    assert abs(float(z.mean())) < 0.1
    sm = xr.DataArray(np.random.default_rng(3).beta(4, 3, wet.shape).astype("float32"), dims=wet.dims, coords=wet.coords, name="v")
    s = xd.ssmi(var=sm, var_name="v", agg_period=[1], periodicity="monthly", ncores=1)[0]["ssmi"]
    v = s.values[np.isfinite(s.values)]
    assert abs(v.mean()) < 0.1 and abs(v.std() - 1) < 0.1


def test_min_obs_points_gives_missing(monthly):
    z = xd.spi(var=monthly, agg_period=[1], reference_period=[2001, 2010], min_obs_points=20, **KW)[0]["spi"]
    assert z.isnull().all()                     # at most 10 values per calendar month


def test_bound_extremes_clips_and_infinities_without_it():
    da = synth(zeros=0.0, seed=5).copy()
    da.loc[dict(time="2019-06-01")] = 0.0      # a dry June after a reference period without dry Junes
    free = xd.spi(var=da, var_name="v", periodicity="monthly", agg_period=[1], reference_period=[1981, 2010], ncores=1)[0]["spi"]
    assert np.isneginf(free.sel(time="2019-06-01")).all()
    clipped = xd.spi(var=da, var_name="v", periodicity="monthly", agg_period=[1], reference_period=[1981, 2010],
                     bound_extremes=3, ncores=1)[0]["spi"]
    assert float(clipped.min()) == -3.0 and np.isfinite(clipped.values[~np.isnan(clipped.values)]).all()


def test_goodness_of_fit_parameters(monthly):
    _, pars = xd.spi(var=monthly, agg_period=[1], goodness_of_fit=True, return_params=True, **KW)
    names = list(pars[0]["dist_fit"].param.values)
    assert {"ks_statistic", "ks_pvalue"} <= set(names)
    ks_p = pars[0]["dist_fit"].sel(param="ks_pvalue").values
    assert np.nanmedian(ks_p) > 0.05
    try:
        import skgof  # noqa: F401  (optional: the 'gof' extra, from github.com/artessen/scikit-gof)
    except ImportError:
        return
    ad_p = pars[0]["dist_fit"].sel(param="ad_pvalue").values
    assert np.isfinite(ad_p).mean() > 0.9 and np.nanmedian(ad_p) > 0.05


# ---- outputs ----------------------------------------------------------------------
def test_output_files_metadata_and_overwrite(monthly, tmp_path):
    out = str(tmp_path / "spi.nc")
    assert xd.spi(var=monthly, agg_period=[1, 3], out_file=out, **KW) is None
    odd = tmp_path / "run.nc_files"; odd.mkdir()             # '.nc' inside a folder name must not be rewritten
    xd.spi(var=monthly, agg_period=[3], out_file=str(odd / "spi.nc"), **KW)
    assert (odd / "spi_spi03.nc").exists()
    f3 = tmp_path / "spi_spi03.nc"
    assert (tmp_path / "spi_spi01.nc").exists() and f3.exists()
    with netCDF4.Dataset(f3) as nc:
        assert nc["spi"].dtype == np.float32 and nc["spi"].filters()["zlib"]
        assert nc["time"].units.startswith("seconds since 1970-01-01")
        assert nc["lat"].units == "degrees_north" and "_FillValue" not in nc["lat"].ncattrs()
        assert nc.source.startswith("xnc-drought") and "author" not in nc.ncattrs() and "institution" not in nc.ncattrs()
        assert nc.reference_period == "1981-2020" and nc.agg_prd == "03"
    with pytest.raises(FileExistsError):
        xd.spi(var=monthly, agg_period=[1], out_file=out, **KW)
    xd.spi(var=monthly, agg_period=[1], out_file=out, overwrite=True, author="A. Author", **KW)
    with netCDF4.Dataset(tmp_path / "spi_spi01.nc") as nc:
        assert nc.author == "A. Author"


def test_parameter_file_contents(monthly, tmp_path):
    pf = tmp_path / "par.nc"
    xd.fit_dist_params(var=monthly, var_name="v", distribution="gam", method="lmom", periodicity="monthly",
                       agg_period=[1, 3], agg_fun="sum", compute_pzero=True, remove_zeros_fit=True, min_value=0.01,
                       par_file=str(pf), ncores=1)
    ds = xr.open_dataset(pf)
    assert {"pzero", "a", "loc", "scale"} <= set(ds.data_vars)
    assert ds["a"].sizes["time"] == 12 and list(ds.agg_period.values) == [1, 3]
    ds.close()
    with pytest.raises(FileExistsError):
        xd.fit_dist_params(var=monthly, var_name="v", distribution="gam", method="lmom", periodicity="monthly",
                           agg_period=[1], par_file=str(pf), ncores=1)


# ---- input validation -------------------------------------------------------------
def test_input_validation(monthly, tmp_path):
    with pytest.raises(ValueError, match="agg_fun"):
        xd.spi(var=monthly, agg_period=[3], agg_fun="average", **KW)
    with pytest.raises(ValueError, match="periodicity"):
        xd.spi(var=monthly, var_name="v", agg_period=[3], periodicity="weekly", ncores=1)
    with pytest.raises(ValueError, match="var_name"):
        xd.spi(var=write_nc_xr(monthly, tmp_path / "x.nc"), agg_period=[1], periodicity="monthly", ncores=1)
    with pytest.raises(ValueError):
        xd.spi(var=monthly, agg_period=[1], reference_period=[1900, 1950], **KW)
    with pytest.raises(ValueError, match="scheduler"):
        xd.spi(var=monthly, agg_period=[1], scheduler="threads", **{k: v for k, v in KW.items()})


# ---- longitude re-centring --------------------------------------------------------
def test_centred_domain_across_greenwich(tmp_path):
    base = synth(zeros=0.1, seed=9, nlat=3, nlon=8)
    lon360 = np.array([340.0, 345.0, 350.0, 355.0, 0.0, 5.0, 10.0, 15.0])
    g360 = base.assign_coords(lon=lon360).sortby("lon")                 # 0..360 grid
    g180 = base.assign_coords(lon=((lon360 + 180) % 360) - 180).sortby("lon")
    bbox = [-12, 12, 39, 46]
    ref = xd.spi(var=g180, var_name="v", periodicity="monthly", agg_period=[3], bbox=bbox, ncores=1)[0]["spi"]
    assert list(ref.lon.values) == [-10.0, -5.0, 0.0, 5.0, 10.0]
    a = xd.spi(var=g360, var_name="v", periodicity="monthly", agg_period=[3], bbox=bbox, centred="atlantic", ncores=1)[0]["spi"]
    f = write_nc_xr(g360, tmp_path / "g360.nc", dtype=None)
    b = xd.spi(var=f, var_name="v", periodicity="monthly", agg_period=[3], bbox=bbox, centered="atlantic", ncores=1)[0]["spi"]
    for x in (a, b):
        np.testing.assert_array_equal(x.lon.values, ref.lon.values)
        np.testing.assert_array_equal(x.values, ref.values)
    with pytest.raises(ValueError, match="disagree"):
        xd.spi(var=g360, var_name="v", periodicity="monthly", agg_period=[3], centred="atlantic", centered="pacific", ncores=1)


# ---- latitude bands (bounded memory) ----------------------------------------------
def test_tiled_equals_untiled_in_memory(monthly):
    ref, rpar = xd.spi(var=monthly, agg_period=[1, 3], reference_period=[1981, 2010], return_params=True, **KW)
    til, tpar = xd.spi(var=monthly, agg_period=[1, 3], reference_period=[1981, 2010], return_params=True, n_blocks=3, **KW)
    for a, b in zip(ref, til):
        np.testing.assert_array_equal(a["spi"].values, b["spi"].values)
        np.testing.assert_array_equal(a.lat.values, b.lat.values)
    np.testing.assert_array_equal(rpar[1]["pzero"].values, tpar[1]["pzero"].transpose(*rpar[1]["pzero"].dims).values)


def test_tiled_files_resume_and_parameters(monthly, tmp_path):
    f = write_nc_xr(monthly, tmp_path / "p.nc", dtype=None)
    ref = xd.spi(var=f, agg_period=[3], **KW)[0]["spi"]
    out = str(tmp_path / "spi.nc")
    blocks = tmp_path / "spi_blocks"
    blocks.mkdir()
    (blocks / "block0001.nc.done").touch()           # a "finished" band without its file: must fail loudly at merge
    with pytest.raises(Exception):
        xd.spi(var=f, agg_period=[3], out_file=out, n_blocks=2, **KW)
    (blocks / "block0001.nc.done").unlink()
    xd.spi(var=f, agg_period=[3], out_file=out, n_blocks=2, **KW)
    assert not blocks.exists()
    merged = xr.open_dataset(tmp_path / "spi_spi03.nc")["spi"]
    np.testing.assert_array_equal(merged.values, ref.values)
    pf = str(tmp_path / "par.nc")
    xd.fit_dist_params(var=f, var_name="v", distribution="gam", method="lmom", periodicity="monthly", agg_period=[3],
                       agg_fun="sum", compute_pzero=True, remove_zeros_fit=True, min_value=0.01, no_negative_values=True,
                       par_file=pf, n_blocks=2, ncores=1)
    two = xd.spi(var=f, agg_period=[3], par_file=pf, **KW)[0]["spi"]
    np.testing.assert_array_equal(two.values, ref.values)


def test_max_memory_plans_bands(monthly):
    from xnc_drought.indices import _plan_blocks
    gb = monthly.size * 4 / 1e9
    bands = _plan_blocks(monthly, "v", None, None, None, max_memory_gb=13.0 * gb / 3.5, n_blocks=None)
    assert len(bands) == 4 and bands[0][2] < bands[-1][3]
    out = xd.spi(var=monthly, agg_period=[1], max_memory_gb=13.0 * gb / 3.5, **KW)[0]["spi"]
    np.testing.assert_array_equal(out.values, xd.spi(var=monthly, agg_period=[1], **KW)[0]["spi"].values)


def test_negatives_do_not_modify_caller_array():
    da = synth(zeros=0.0, seed=8, nlat=2, nlon=2)
    da[0, 0, 0] = -5.0
    before = da.values.copy()
    xd.spi(var=da, var_name="v", periodicity="monthly", agg_period=[1], ncores=1)
    np.testing.assert_array_equal(da.values, before)
