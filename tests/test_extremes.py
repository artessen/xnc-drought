import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
import scipy.stats as st
import xarray as xr

import xnc_drought.extremes as xe


def _annual(x, start=1901):
    if x.shape[0] > 300:
        t = xr.date_range(f"{start:04d}-01-01", periods=x.shape[0], freq="YS", calendar="noleap", use_cftime=True)
    else:
        t = pd.date_range(f"{start}-01-01", periods=x.shape[0], freq="YS")
    return xr.DataArray(x, dims=("time", "lat", "lon"),
                        coords={"time": t, "lat": np.arange(x.shape[1]), "lon": np.arange(x.shape[2])},
                        attrs={"units": "mm"})


def _daily(x, start="1981-01-01"):
    t = pd.date_range(start, periods=x.shape[0], freq="D")
    return xr.DataArray(x, dims=("time", "lat", "lon"),
                        coords={"time": t, "lat": np.arange(x.shape[1]), "lon": np.arange(x.shape[2])},
                        attrs={"units": "mm"})


@pytest.mark.parametrize("xi", [0.2, 0.0, -0.25])
def test_gev_lmom_recovers_parameters(xi):
    x = st.genextreme.rvs(-xi, loc=50, scale=10, size=(4000, 2, 3), random_state=np.random.default_rng(3))
    p = xe.fit_gev(_annual(x))
    assert (p.status == 0).all()
    assert abs(float(p.location.mean()) - 50) < 0.8
    assert abs(float(p.scale.mean()) - 10) < 0.6
    assert abs(float(p["shape"].mean()) - xi) < 0.04
    rl = xe.gev_return_levels(p, [10, 100]).mean(["lat", "lon"])
    np.testing.assert_allclose(rl, st.genextreme.ppf([0.9, 0.99], -xi, 50, 10), rtol=0.03)


def test_gev_mle_close_to_lmom():
    x = st.genextreme.rvs(-0.1, loc=20, scale=5, size=(500, 1, 2), random_state=np.random.default_rng(5))
    a = xe.fit_gev(_annual(x))
    b = xe.fit_gev(_annual(x), method="mle")
    assert (b.status == 0).all()
    np.testing.assert_allclose(a.location, b.location, rtol=0.03)
    np.testing.assert_allclose(a["shape"], b["shape"], atol=0.06)


def test_lower_tail_is_negated_upper():
    x = st.genextreme.rvs(0.1, loc=30, scale=6, size=(60, 2, 2), random_state=np.random.default_rng(7))
    low = xe.gev_return_levels(xe.fit_gev(_annual(x), tail="lower"), [10, 50])
    up = xe.gev_return_levels(xe.fit_gev(_annual(-x)), [10, 50])
    np.testing.assert_allclose(low, -up)
    assert (low.sel(return_period=50) < low.sel(return_period=10)).all()


def test_status_codes():
    x = np.full((30, 1, 3), np.nan)
    x[:, 0, 0] = np.random.default_rng(1).gumbel(size=30)
    x[:10, 0, 1] = 1.0
    x[:, 0, 2] = 4.0
    p = xe.fit_gev(_annual(x), min_years=20)
    assert p.status.values.ravel().tolist() == [0, 1, 2]
    assert np.isnan(p.location.values[0, 1:]).all()


def test_decluster_runs():
    x = np.array([0, 5, 7, 0, 6, 0, 0, 9, 0, 0, 0, 8], float)[:, None, None]
    da = _daily(x)
    r1 = xe.decluster(da, 4.0, run_length=1).values.ravel()
    np.testing.assert_array_equal(np.where(np.isfinite(r1))[0], [2, 4, 7, 11])
    r2 = xe.decluster(da, 4.0, run_length=2).values.ravel()
    np.testing.assert_array_equal(np.where(np.isfinite(r2))[0], [2, 7, 11])
    np.testing.assert_allclose(r2[np.isfinite(r2)], [3, 5, 4])
    r0 = xe.decluster(da, 4.0, run_length=0).values.ravel()
    assert np.isfinite(r0).sum() == 5
    lo = xe.decluster(da, 1.0, run_length=1, tail="lower").values.ravel()
    np.testing.assert_allclose(lo[np.isfinite(lo)], [1, 1, 1, 1])


def test_gpd_recovers_parameters_and_rate():
    rng = np.random.default_rng(11)
    t = pd.date_range("1961-01-01", "2020-12-31", freq="D")
    x = rng.exponential(1.0, (len(t), 2, 2))
    hit = rng.random(x.shape) < 0.01
    x[hit] = 10.0 + st.genpareto.rvs(0.15, scale=4.0, size=hit.sum(), random_state=rng)
    da = _daily(x, "1961-01-01")
    p = xe.fit_gpd(da, threshold=10.0, run_length=0)
    assert (p.status == 0).all()
    np.testing.assert_allclose(p.years, 60.0, rtol=1e-3)
    np.testing.assert_allclose(p.rate, hit.sum(axis=0) / 60.0, rtol=0.05)
    assert abs(float(p["shape"].mean()) - 0.15) < 0.06
    assert abs(float(p.scale.mean()) - 4.0) < 0.3
    rl = xe.gpd_return_levels(p, [1, 10, 100])
    assert (rl.diff("return_period") > 0).all()


def test_block_extremes_drops_partial_blocks_and_shifts_year():
    t = pd.date_range("1981-03-01", "1990-12-31", freq="D")
    da = xr.DataArray(np.arange(len(t), dtype=float)[:, None, None], dims=("time", "lat", "lon"),
                      coords={"time": t, "lat": [0], "lon": [0]})
    be = xe.block_extremes(da, block="year", fun="max")
    assert be.time.dt.year.values.tolist() == list(range(1982, 1991))
    w = xe.block_extremes(da, block="year", fun="min", months=[12, 1, 2], year_start=12)
    assert w.time.dt.year.values.tolist() == list(range(1981, 1990))  # labelled by the December that starts each winter
    assert int(w.time.dt.month.values[0]) == 12
    m = xe.block_extremes(da, block="month", fun="sum")
    assert m.sizes["time"] == 118


def test_return_levels_matches_two_step_and_is_scheduler_safe():
    x = st.genextreme.rvs(-0.1, loc=10, scale=3, size=(50 * 365, 3, 2), random_state=np.random.default_rng(2))
    da = _daily(x, "1971-01-01")
    one = xe.return_levels(da, [10, 50], approach="gev", ncores=1, scheduler="local")
    two = xe.gev_return_levels(xe.fit_gev(xe.block_extremes(da)), [10, 50])
    np.testing.assert_allclose(one.return_level, two.transpose(*one.return_level.dims), rtol=1e-10)
    g1 = xe.return_levels(da, [5, 20], approach="gpd", threshold="q0.995", run_length=2, min_excesses=20, ncores=2, scheduler="local")
    p = xe.fit_gpd(da, threshold="q0.995", run_length=2, min_excesses=20)
    g2 = xe.gpd_return_levels(p, [5, 20])
    np.testing.assert_allclose(g1.return_level, g2.transpose(*g1.return_level.dims), rtol=1e-10)


def test_bootstrap_interval_brackets_estimate(tmp_path):
    x = st.genextreme.rvs(-0.1, loc=10, scale=3, size=(40, 2, 2), random_state=np.random.default_rng(9))
    for tail in ("upper", "lower"):
        r = xe.return_levels(_annual(x), [10, 50], block=None, tail=tail, n_boot=200, ncores=1, scheduler="local")
        assert (r.return_level_lower <= r.return_level).all() and (r.return_level <= r.return_level_upper).all()
        assert (r.shape_lower <= r["shape"]).all() and (r["shape"] <= r.shape_upper).all()
    c = xe.return_levels(_annual(x), [10, 50], block=None, tail="lower", bounds=[9.5, None], ncores=1, scheduler="local")
    assert (c.return_level >= 9.5).all() and int(c.clamped.sum()) > 0
    out = tmp_path / "rl.nc"
    xe.return_levels(_annual(x), [10], block=None, n_boot=20, out_file=str(out), ncores=1, scheduler="local")
    back = xr.open_dataset(out)
    assert {"return_level", "return_level_lower", "shape", "status"} <= set(back.data_vars)
    back.close()


def test_latitude_bands_match_single_piece(tmp_path):
    x = st.genextreme.rvs(-0.1, loc=10, scale=3, size=(30 * 365, 5, 2), random_state=np.random.default_rng(4))
    da = _daily(x)
    kw = dict(ncores=1, scheduler="local", n_boot=10, bounds=[0, None])
    for approach, extra in (("gev", {}), ("gpd", dict(threshold="q0.99", run_length=2, min_excesses=20))):
        one = xe.return_levels(da, [10, 50], approach=approach, **extra, **kw)
        tiled = xe.return_levels(da, [10, 50], approach=approach, n_blocks=3, **extra, **kw)
        xr.testing.assert_allclose(one, tiled)
        assert tiled.status.dtype == np.int8
    # per-cell threshold DataArray, written to file, then resumed from the band markers
    u = da.quantile(0.99, "time").drop_vars("quantile")
    one = xe.return_levels(da, [20], approach="gpd", threshold=u, min_excesses=20, ncores=1, scheduler="local")
    out = tmp_path / "rl.nc"
    xe.return_levels(da, [20], approach="gpd", threshold=u, min_excesses=20, n_blocks=2, out_file=str(out), ncores=1, scheduler="local")
    back = xr.open_dataset(out)
    np.testing.assert_allclose(back.return_level.transpose(*one.return_level.dims), one.return_level, rtol=1e-5)
    back.close()
    assert not (tmp_path / "rl_blocks").exists()
    with pytest.raises(FileExistsError):
        xe.return_levels(da, [20], approach="gpd", threshold=u, n_blocks=2, out_file=str(out), ncores=1, scheduler="local")


def test_bundled_era5_sample():
    import pathlib
    f = pathlib.Path(__file__).parents[1] / "examples" / "data" / "era5_tp_daily_valencia_1981-2024.nc"
    if not f.exists():
        pytest.skip("example data not present")
    r = xe.return_levels(str(f), [10, 50], var_name="tp", approach="gev", bounds=[0, None], ncores=1, scheduler="local")
    assert int((r.status == 0).sum()) == r.status.size == 63
    assert float(r.return_level.sel(return_period=10).median()) > 30


def test_threshold_stability_shape_roughly_constant():
    x = st.genpareto.rvs(0.1, scale=5, size=(50000, 1, 4), random_state=np.random.default_rng(4))
    s = xe.threshold_stability(_daily(x), ["q0.8", "q0.9", "q0.95"], run_length=0)
    assert s.sizes["candidate"] == 3
    # averaged over four cells to damp sampling noise; sigma* = sigma - xi u is 5 for every threshold
    assert float(np.ptp(s["shape"].mean(["lat", "lon"]).values)) < 0.08
    np.testing.assert_allclose(s.modified_scale.mean(["lat", "lon"]), 5.0, rtol=0.15)


def _have_r_lmom():
    if shutil.which("Rscript") is None:
        return False
    return subprocess.run(["Rscript", "-e", "quit(status = !requireNamespace('lmom', quietly = TRUE))"]).returncode == 0


@pytest.mark.skipif(not _have_r_lmom(), reason="Rscript with the lmom package is not available")
def test_matches_hosking_lmom(tmp_path):
    rng = np.random.default_rng(21)
    samples = [st.genextreme.rvs(c, loc=40, scale=8, size=n, random_state=rng)
               for c, n in [(-0.3, 40), (-0.05, 60), (0.0, 35), (0.2, 80), (0.45, 50)]]
    excess = [st.genpareto.rvs(c, scale=3, size=n, random_state=rng) for c, n in [(-0.2, 40), (0.0, 60), (0.3, 120)]]
    m = max(len(s) for s in samples + excess)
    pad = lambda s: np.concatenate([s, np.full(m - len(s), np.nan)])  # noqa: E731
    np.savetxt(tmp_path / "gev.csv", np.array([pad(s) for s in samples]), delimiter=",")
    np.savetxt(tmp_path / "gpa.csv", np.array([pad(s) for s in excess]), delimiter=",")
    script = tmp_path / "ref.R"
    script.write_text(r"""
suppressMessages(library(lmom)); a <- commandArgs(trailingOnly = TRUE)
g <- as.matrix(read.csv(a[1], header = FALSE)); p <- as.matrix(read.csv(a[2], header = FALSE))
f <- c(0.9, 0.98, 0.99)
og <- t(apply(g, 1, function(x) { x <- x[!is.na(x)]; q <- pelgev(samlmu(x)); c(q, quagev(f, q)) }))
op <- t(apply(p, 1, function(x) { x <- x[!is.na(x)]; q <- pelgpa(samlmu(x), bound = 0); c(q, quagpa(f, q)) }))
write.table(og, a[3], sep = ",", row.names = FALSE, col.names = FALSE)
write.table(op, a[4], sep = ",", row.names = FALSE, col.names = FALSE)
""")
    subprocess.run(["Rscript", str(script), str(tmp_path / "gev.csv"), str(tmp_path / "gpa.csv"),
                    str(tmp_path / "og.csv"), str(tmp_path / "op.csv")], check=True)
    og = np.loadtxt(tmp_path / "og.csv", delimiter=",")
    op = np.loadtxt(tmp_path / "op.csv", delimiter=",")
    f = np.array([0.9, 0.98, 0.99])
    G = np.array([pad(s) for s in samples])
    l1, l2, t3, _ = xe._sample_lmoments(G)
    loc, scale, xi = xe._gev_lmom_params(l1, l2, t3)
    # lmom's shape is Hosking's k = -xi; its rational approximation is accurate to about 1e-5 in k
    np.testing.assert_allclose(loc, og[:, 0], rtol=1e-4)
    np.testing.assert_allclose(scale, og[:, 1], rtol=1e-4)
    np.testing.assert_allclose(-xi, og[:, 2], atol=1e-4)
    np.testing.assert_allclose(xe._gev_quantile(f, loc[:, None], scale[:, None], xi[:, None]), og[:, 3:], rtol=1e-4)
    P = np.array([pad(s) for s in excess])
    l1, l2, _, _ = xe._sample_lmoments(P)
    sc, xi = xe._gpd_lmom_params(l1, l2)
    np.testing.assert_allclose(sc, op[:, 1], rtol=1e-10)
    np.testing.assert_allclose(-xi, op[:, 2], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(xe._gpd_quantile(f, sc[:, None], xi[:, None]), op[:, 3:], rtol=1e-10)


# --------------------------------------------------------------------------------
# Non-stationary fits
# --------------------------------------------------------------------------------
def _ns_gev_sample(ny=80, nlat=3, nlon=4, mu1=0.2, phi1=0.005, xi=0.1, seed=3):
    yrs = np.arange(1941, 1941 + ny).astype(float)
    c = yrs - yrs.mean()
    x = st.genextreme.rvs(-xi, loc=(50 + mu1 * c)[:, None, None], scale=np.exp(np.log(10) + phi1 * c)[:, None, None],
                          size=(ny, nlat, nlon), random_state=np.random.default_rng(seed))
    return _annual(x, start=1941), yrs.mean()


def test_ns_gev_recovers_trend_and_prefers_it():
    da, ym = _ns_gev_sample(ny=150, nlat=4, nlon=5)
    f = xe.fit_gev_ns(da, "year", trend=("location", "scale"))
    assert (f.status == 0).all()
    assert abs(float(f.location1.mean()) - 0.2) < 0.02
    assert abs(float(f.log_scale1.mean()) - 0.005) < 0.0025
    loc_mid = f.location0 + f.location1 * (ym + 0.5 / 365.25)
    assert abs(float(loc_mid.mean()) - 50) < 1.0
    assert (f.aic < f.aic_stationary).all() and (f.nll <= f.nll_stationary + 1e-9).all()
    rl = xe.gev_return_levels_ns(f, [10, 100], at=[1960, 2060])
    assert rl.dims[:2] == ("covariate", "return_period")
    assert (rl.sel(covariate=2060) > rl.sel(covariate=1960)).all()


def test_ns_gev_stationary_null_and_lower_tail():
    x = st.genextreme.rvs(-0.1, loc=20, scale=4, size=(60, 4, 5), random_state=np.random.default_rng(5))
    da = _annual(x, start=1961)
    f = xe.fit_gev_ns(da, "year")
    assert (f.nll <= f.nll_stationary + 1e-9).all()
    assert float((f.lr_pvalue < 0.05).mean()) <= 0.2
    lo = xe.fit_gev_ns(-da, "year", tail="lower")
    for v in ("location0", "location1", "shape", "nll"):
        np.testing.assert_allclose(lo[v], f[v], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(xe.gev_return_levels_ns(lo, [20], [1990]), -xe.gev_return_levels_ns(f, [20], [1990]), rtol=1e-6)


def test_ns_covariate_annual_and_per_cell():
    da, _ = _ns_gev_sample(ny=60, nlat=2, nlon=2, phi1=0.0)
    yr = xr.DataArray(da.time.dt.year.values.astype(float), dims="time", coords={"time": da.time}, name="yr")
    a = xe.fit_gev_ns(da, yr)
    b = xe.fit_gev_ns(da, "year")
    np.testing.assert_allclose(a.location1, b.location1, rtol=1e-4)
    # an annual covariate on mid-year dates is matched by year; a per-cell field is used cell by cell
    yr_mid = yr.assign_coords(time=pd.to_datetime([f"{int(y)}-07-01" for y in yr.values]))
    np.testing.assert_allclose(xe.fit_gev_ns(da, yr_mid).location1, a.location1, rtol=1e-6)
    per_cell = (yr * xr.DataArray([[1.0, 2.0], [1.0, 2.0]], dims=("lat", "lon"), coords={"lat": da.lat, "lon": da.lon}))
    c = xe.fit_gev_ns(da, per_cell)
    np.testing.assert_allclose(c.location1.isel(lon=1) * 2, a.location1.isel(lon=1), rtol=1e-4)


def test_ns_gpd_scale_trend_and_quantile_threshold():
    rng = np.random.default_rng(7)
    t = pd.date_range("1961-01-01", "2020-12-31", freq="D")
    yr = np.asarray(t.year + t.dayofyear / 365.25)
    sig = np.exp(np.log(5) + 0.01 * (yr - 1990))
    y = st.expon.rvs(scale=2, size=(len(t), 3, 3), random_state=rng)
    exc = rng.random((len(t), 3, 3)) < 0.03
    y = np.where(exc, 20 + st.genpareto.rvs(0.1, scale=sig[:, None, None], size=(len(t), 3, 3), random_state=rng), y)
    da = _daily(y, "1961-01-01")
    g = xe.fit_gpd_ns(da, "year", threshold=20.0, threshold_trend=False, run_length=0)
    assert (g.status == 0).all() and abs(float(g.log_scale1.mean()) - 0.01) < 0.003
    assert (g.aic < g.aic_stationary).all()
    q = xe.fit_gpd_ns(da, "year", threshold="q0.98", run_length=1)
    assert (q.status == 0).all() and np.isfinite(q.threshold1).all()
    rl = xe.gpd_return_levels_ns(g, [10, 50], [1970, 2010])
    assert (rl.sel(covariate=2010) > rl.sel(covariate=1970)).all()


def test_ns_return_levels_one_call_and_bands():
    da, _ = _ns_gev_sample(ny=50, nlat=4, nlon=2)
    daily = da.reindex(time=pd.date_range(str(da.time.values[0])[:10], periods=50 * 365, freq="D"), method="ffill")
    one = xe.return_levels(daily, [10, 50], approach="gev", covariate="year", at=[1950, 1990], ncores=1, scheduler="local")
    two = xe.gev_return_levels_ns(xe.fit_gev_ns(xe.block_extremes(daily), "year"), [10, 50], [1950, 1990])
    np.testing.assert_allclose(one.return_level, two.transpose(*one.return_level.dims), rtol=1e-8)
    banded = xe.return_levels(daily, [10, 50], approach="gev", covariate="year", at=[1950, 1990], n_blocks=2,
                              ncores=1, scheduler="local")
    xr.testing.assert_allclose(one, banded)
    assert one.attrs["stationary"] == "no" and "aic_stationary" in one
    with pytest.raises(ValueError):
        xe.return_levels(daily, [10], covariate="year", at=[1990], n_boot=10)
    with pytest.raises(ValueError):
        xe.return_levels(daily, [10], covariate="year")


def _have_r_extremes():
    if shutil.which("Rscript") is None:
        return False
    r = subprocess.run(["Rscript", "-e", "cat(requireNamespace('extRemes', quietly=TRUE))"], capture_output=True, text=True)
    return r.stdout.strip() == "TRUE"


@pytest.mark.skipif(not _have_r_extremes(), reason="R package extRemes not available")
def test_ns_matches_r_extremes(tmp_path):
    rng = np.random.default_rng(11)
    yrs = np.arange(1951, 2021).astype(float)
    x = st.genextreme.rvs(-0.15, loc=30 + 0.1 * (yrs - 1985), scale=np.exp(np.log(6) + 0.008 * (yrs - 1985)), random_state=rng)
    t = pd.date_range("1961-01-01", "2010-12-31", freq="D")
    c_d = np.asarray(t.year + (t.dayofyear - 0.5) / 365.25)
    y = 10 + st.genpareto.rvs(0.1, scale=np.exp(np.log(4) + 0.01 * (c_d - 1985)), random_state=rng)
    y = np.where(rng.random(len(t)) < 0.05, y, 5.0)
    np.savetxt(tmp_path / "gev.csv", np.c_[x, yrs - 1985], delimiter=",")
    np.savetxt(tmp_path / "gpd.csv", np.c_[y, c_d - 1985], delimiter=",")
    script = f"""suppressMessages(library(extRemes))
d <- read.csv("{tmp_path / 'gev.csv'}", header=FALSE); names(d) <- c("x", "c")
f <- fevd(x, d, location.fun=~c, scale.fun=~c, use.phi=TRUE, type="GEV")
g <- read.csv("{tmp_path / 'gpd.csv'}", header=FALSE); names(g) <- c("x", "c")
h <- fevd(x, g, threshold=10, scale.fun=~c, use.phi=TRUE, type="GP")
cat(f$results$par, f$results$value, h$results$par, h$results$value)"""
    rv = np.array([float(v) for v in subprocess.run(["Rscript", "-e", script], capture_output=True, text=True).stdout.split()])
    cov = xr.DataArray(yrs - 1985, dims="time", coords={"time": pd.to_datetime([f"{int(v)}-01-01" for v in yrs])})
    f = xe.fit_gev_ns(xr.DataArray(x[:, None, None], dims=("time", "lat", "lon"), coords={"time": cov.time, "lat": [0], "lon": [0]}),
                      cov, trend=("location", "scale")).squeeze()
    py = np.array([float(f[k]) for k in ("location0", "location1", "log_scale0", "log_scale1", "shape", "nll")])
    # extRemes may stop at a slightly worse optimum: require ours to be at least as good and close
    assert py[-1] <= rv[5] + 1e-4
    np.testing.assert_allclose(py[:5], rv[:5], rtol=2e-3, atol=2e-3)
    covd = xr.DataArray(c_d - 1985, dims="time", coords={"time": t})
    g = xe.fit_gpd_ns(xr.DataArray(y[:, None, None], dims=("time", "lat", "lon"), coords={"time": t, "lat": [0], "lon": [0]}),
                      covd, threshold=10.0, threshold_trend=False, run_length=0, min_excesses=30).squeeze()
    pg = np.array([float(g[k]) for k in ("log_scale0", "log_scale1", "shape", "nll")])
    assert pg[-1] <= rv[9] + 1e-4
    np.testing.assert_allclose(pg[:3], rv[6:9], rtol=2e-3, atol=2e-3)
