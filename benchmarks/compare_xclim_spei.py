"""Speed and agreement of xnc-drought against xclim on the same monthly SPEI-3 (companion of compare_xclim.py).

Input: ERA5 dekadal climatic water balance, P - PET (mm, one NetCDF file per year, variable 'wb') in
$XND_DATA/era5_wb_dekad/, summed to calendar months for 0-70E, 34-72N, 1991-2025. SPEI-3 with the generalised
logistic by L-moments in both packages (xclim: method='PWM' with lmoments3 'glo'), baseline 1991-2020.

Usage, each step in its own process so that peak memory is measured per run:
    python benchmarks/compare_xclim_spei.py prep
    python benchmarks/compare_xclim_spei.py xnc   <ncores>
    python benchmarks/compare_xclim_spei.py xclim <ncores>
    python benchmarks/compare_xclim_spei.py compare <n_xnc> <n_xclim>
"""
import os
import sys
import glob
import time
import warnings

warnings.filterwarnings("ignore")
from compare_xclim import DATA, WORK, BBOX, peak_gb


def prep():
    import xarray as xr
    files = sorted(f for f in glob.glob(f"{DATA}/era5_wb_dekad/*.nc")
                   if 1991 <= int(os.path.basename(f)[:4]) <= 2025)
    ds = xr.open_mfdataset(files, combine="by_coords").rename(latitude="lat", longitude="lon")
    wb = ds["wb"].sel(**BBOX).resample(time="MS").sum(min_count=1).astype("float32").load().sortby("lat")
    wb.attrs = {"units": "mm/month", "long_name": "monthly climatic water balance"}
    os.makedirs(WORK, exist_ok=True)
    wb.to_dataset(name="wb").to_netcdf(f"{WORK}/wb_monthly.nc")
    print(f"prep: {len(files)} files, {dict(wb.sizes)}, {wb.nbytes / 1e6:.0f} MB, missing {int(wb.isnull().sum())}")


def load_input():
    import xarray as xr
    return xr.open_dataset(f"{WORK}/wb_monthly.nc")["wb"].load()


def run_xnc(n):
    import xnc_drought as xd
    wb = load_input()
    t0 = time.time()
    (out,) = xd.spei(var=wb, agg_period=[3], periodicity="monthly", reference_period=[1991, 2020],
                     computation_period=[1991, 2025], ncores=n)
    name = list(out.data_vars)[0]
    res = out[name].load()
    dt = time.time() - t0
    res.to_dataset(name="spei").to_netcdf(f"{WORK}/spei3_xnc_{n}.nc")
    print(f"xnc-drought {xd.__version__} ncores={n} time={dt:.1f}s peak={peak_gb():.2f}GB")


def run_xclim(n):
    import xclim
    from xclim.indices import standardized_precipitation_evapotranspiration_index
    from lmoments3.distr import glo
    wb = load_input()
    wb.attrs["units"] = "mm/d"   # label only: the index is scale-invariant
    nlat = max(1, wb.sizes["lat"] // (2 * n))
    wb = wb.chunk({"time": -1, "lat": nlat, "lon": -1})
    t0 = time.time()
    with xclim.set_options(check_missing="skip", data_validation="log"):
        spei = standardized_precipitation_evapotranspiration_index(
            wb, freq=None, window=3, dist=glo, method="PWM", cal_start="1991-01-01", cal_end="2020-12-31")
        if n == 1:
            spei = spei.compute(scheduler="synchronous")
        else:
            spei = spei.compute(scheduler="processes", num_workers=n)
    dt = time.time() - t0
    spei.astype("float32").to_dataset(name="spei").to_netcdf(f"{WORK}/spei3_xclim_{n}.nc")
    print(f"xclim {xclim.__version__} ncores={n} time={dt:.1f}s peak={peak_gb():.2f}GB")


def compare(na, nb):
    import numpy as np
    import xarray as xr
    a = xr.open_dataset(f"{WORK}/spei3_xnc_{na}.nc")["spei"]
    b = xr.open_dataset(f"{WORK}/spei3_xclim_{nb}.nc")["spei"]
    b = b.transpose(*a.dims)
    a, b = xr.align(a.sel(time=slice("1991-03", None)), b.sel(time=slice("1991-03", None)), join="inner")
    x, y = a.values.ravel(), b.values.ravel()
    inf = np.isinf(x)
    # xclim clips to +-8.21 where the CDF is 0 or 1, xnc-drought keeps infinities: compare finite, unclipped values
    both = np.isfinite(x) & np.isfinite(y) & (np.abs(y) < 8.2)
    d = x[both] - y[both]
    cls = lambda z: np.digitize(z, [-2, -1.5, -1, 1, 1.5, 2])
    print(f"n={x.size:,} compared={both.sum():,} xnc_inf={inf.sum():,} xclim_clipped={(np.abs(y) >= 8.2).sum():,} "
          f"xnc_nan={np.isnan(x).sum():,} xclim_nan={np.isnan(y).sum():,}")
    print(f"r={np.corrcoef(x[both], y[both])[0, 1]:.5f} bias={d.mean():+.4f} MAE={np.abs(d).mean():.4f} "
          f"max|d|={np.abs(d).max():.3f} within0.1={(np.abs(d) < 0.1).mean() * 100:.3f}% "
          f"same_class={(cls(x[both]) == cls(y[both])).mean() * 100:.3f}%")


if __name__ == "__main__":
    step, args = sys.argv[1], [int(a) for a in sys.argv[2:]]
    {"prep": prep, "xnc": run_xnc, "xclim": run_xclim, "compare": compare}[step](*args)
