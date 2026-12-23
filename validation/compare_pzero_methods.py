"""Probability of zero totals: pzero_method='empirical' against 'centre_of_mass' on ERA5 dekadal precipitation.

SPI over 3 and 9 dekads, reference 1991-2020, computed 1940-2025, western Mediterranean (5W-15E, 32-44N).
Usage: XND_DATA=<folder with era5_tp_dekad/*.nc> python validation/compare_pzero_methods.py [ncores]
"""
import glob
import os
import sys
import tempfile
import numpy as np

DATA = os.environ.get("XND_DATA", "data")
REF, BBOX, MIN_VALUE = [1991, 2020], [-5, 15, 32, 44], 0.01


def summary(name, v):
    v = v[np.isfinite(v)]
    print(f"  {name:15s} mean {v.mean():+.3f} sd {v.std():.3f} | share below -1 {np.mean(v < -1) * 100:5.2f}%, "
          f"-1.5 {np.mean(v < -1.5) * 100:5.2f}%, -2 {np.mean(v < -2) * 100:5.2f}%")


if __name__ == "__main__":
    import xarray as xr
    import xnc_drought as xd
    from xnc_tools import read_nc_xr
    ncores = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    # Reading...
    files = sorted(f for f in glob.glob(f"{DATA}/era5_tp_dekad/*.nc") if 1940 <= int(os.path.basename(f)[:4]) <= 2025)
    tp = read_nc_xr(files, bbox=BBOX, centred="atlantic", load=True)["tp"]
    with tempfile.TemporaryDirectory() as tmp:
        # Processing: one fit serves both methods
        par = os.path.join(tmp, "par.nc")
        xd.fit_dist_params(var=tp, var_name="tp", distribution="gam", method="lmom", reference_period=REF, periodicity="dekadal",
                           agg_period=[3, 9], agg_fun="sum", no_negative_values=True, compute_pzero=True, remove_zeros_fit=True,
                           min_value=MIN_VALUE, par_file=par, ncores=ncores)
        kw = dict(var=tp, var_name="tp", periodicity="dekadal", agg_period=[3, 9], computation_period=[1940, 2025],
                  par_file=par, min_value=MIN_VALUE, ncores=ncores)
        emp, com = (xd.spi(pzero_method=m, **kw) for m in ("empirical", "centre_of_mass"))
        p0 = xr.open_dataset(par)["pzero"].load()
    for k, a, b in zip((3, 9), emp, com):
        a, b = a["spi"], b["spi"]
        x = tp.clip(min=0).astype("float64").rolling(time=k).sum().astype("float32").sel(time=a.time, lat=a.lat, lon=a.lon)
        x = x.transpose(*a.dims).values
        pos = (a.time.dt.month.values - 1) * 3 + np.minimum((a.time.dt.day.values - 1) // 10, 2)
        p = p0.sel(agg_period=k).transpose("time", ...).values[pos]
        a, b = a.values, b.values
        fitted = ~np.isnan(a)
        zero = fitted & (x <= MIN_VALUE)
        changed = fitted & (a != b)
        print(f"SPI over {k} dekads: {fitted.sum():,} cell-dekads, {zero.sum():,} zero totals")
        print(f"  -inf: empirical {np.isneginf(a).sum():,}, centre_of_mass {np.isneginf(b).sum():,}")
        print(f"  changed: {changed.sum():,} ({changed.sum() / fitted.sum() * 100:.2f}%), of which non-zero totals {(changed & ~zero).sum():,}")
        never = zero & (p == 0)
        if never.any():
            q = np.quantile(b[never], [0, 0.05, 0.5, 0.95, 1])
            print(f"  zeros where the reference has none: {never.sum():,}, centre_of_mass min/5/50/95/max " + "/".join(f"{v:.2f}" for v in q))
        # Ordering within each cell and calendar position
        bad = 0
        for m in range(36):
            z, is0 = b[pos == m], zero[pos == m]
            bad += (np.where(is0, z, -np.inf).max(0) > np.where(is0 | np.isnan(z), np.inf, z).min(0)).sum()
        print(f"  cells and calendar positions where a zero ranks above a non-zero total (centre_of_mass): {bad}")
        ref = (tp.time.sel(time=slice(str(REF[0]), str(REF[1]))).time.values)
        inref = np.isin(emp[0]["time"].values, ref)
        for lab, sel in (("p0 < 0.1", p < 0.1), ("p0 >= 0.1", p >= 0.1)):
            sel = (sel & fitted)[inref]
            if sel.any():
                print(f"  reference period, {lab} ({sel.sum():,} values):")
                summary("empirical", a[inref][sel])
                summary("centre_of_mass", b[inref][sel])
