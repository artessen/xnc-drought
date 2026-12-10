"""Speed and agreement of xnc-drought against xclim on the same monthly SPI-3.

Input: ERA5 dekadal total precipitation (mm, one NetCDF file per year, variable 'tp') in $XND_DATA/era5_tp_dekad/,
summed to calendar months for 0-70E, 34-72N, 1991-2025. SPI-3 with gamma by L-moments (xclim: method='PWM'),
baseline 1991-2020, probability of zero mixed in. xclim needs a separate environment with xclim installed.

Usage, each step in its own process so that peak memory is measured per run:
    python benchmarks/compare_xclim.py prep                 # writes $XND_WORK/tp_monthly.nc
    python benchmarks/compare_xclim.py xnc   <ncores>       # writes $XND_WORK/spi3_xnc_<n>.nc
    python benchmarks/compare_xclim.py xclim <ncores>       # writes $XND_WORK/spi3_xclim_<n>.nc
    python benchmarks/compare_xclim.py compare <n_xnc> <n_xclim>
"""
import os
import sys
import glob
import time
import resource
import warnings

warnings.filterwarnings("ignore")
DATA = os.environ.get("XND_DATA", "data")
WORK = os.environ.get("XND_WORK", "work")
BBOX = dict(lat=slice(72, 34), lon=slice(0, 70))


def peak_gb():
    return (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            + resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / 1024**2


def prep():
    import xarray as xr
    files = sorted(f for f in glob.glob(f"{DATA}/era5_tp_dekad/*.nc")
                   if 1991 <= int(os.path.basename(f)[:4]) <= 2025)
    ds = xr.open_mfdataset(files, combine="by_coords").rename(latitude="lat", longitude="lon")
    tp = ds["tp"].sel(**BBOX)
    tp = tp.resample(time="MS").sum(min_count=1).astype("float32").load()
    tp = tp.sortby("lat")
    tp.attrs = {"units": "mm/month", "long_name": "monthly total precipitation"}
    os.makedirs(WORK, exist_ok=True)
    tp.to_dataset(name="tp").to_netcdf(f"{WORK}/tp_monthly.nc")
    print(f"prep: {dict(tp.sizes)}, {tp.nbytes / 1e6:.0f} MB")


def load_input():
    import xarray as xr
    return xr.open_dataset(f"{WORK}/tp_monthly.nc")["tp"].load()


def run_xnc(n):
    import xnc_drought as xd
    tp = load_input()
    t0 = time.time()
    (out,) = xd.spi(var=tp, agg_period=[3], periodicity="monthly", reference_period=[1991, 2020],
                    computation_period=[1991, 2025], ncores=n)
    dt = time.time() - t0
    out["spi"].to_dataset(name="spi").to_netcdf(f"{WORK}/spi3_xnc_{n}.nc")
    print(f"xnc-drought ncores={n} time={dt:.1f}s peak={peak_gb():.2f}GB")


def run_xclim(n):
    import dask
    import xclim
    from xclim.indices import standardized_precipitation_index
    from lmoments3.distr import gam   # xclim's PWM (L-moments) path needs the lmoments3 distribution object
    tp = load_input()
    tp.attrs["units"] = "mm/d"   # label only: the index is scale-invariant and xclim does not convert here
    nlat = max(1, tp.sizes["lat"] // (2 * n))
    tp = tp.chunk({"time": -1, "lat": nlat, "lon": -1})
    t0 = time.time()
    with xclim.set_options(check_missing="skip", data_validation="log"):
        spi = standardized_precipitation_index(tp, freq=None, window=3, dist=gam, method="PWM",
                                               cal_start="1991-01-01", cal_end="2020-12-31")
        if n == 1:
            spi = spi.compute(scheduler="synchronous")
        else:
            spi = spi.compute(scheduler="processes", num_workers=n)
    dt = time.time() - t0
    spi.astype("float32").to_dataset(name="spi").to_netcdf(f"{WORK}/spi3_xclim_{n}.nc")
    print(f"xclim {xclim.__version__} ncores={n} time={dt:.1f}s peak={peak_gb():.2f}GB")


def compare(na, nb):
    import numpy as np
    import xarray as xr
    a = xr.open_dataset(f"{WORK}/spi3_xnc_{na}.nc")["spi"]
    b = xr.open_dataset(f"{WORK}/spi3_xclim_{nb}.nc")["spi"]
    a, b = xr.align(a.sel(time=slice("1991-03", None)), b.sel(time=slice("1991-03", None)), join="inner")
    x, y = a.values.ravel(), b.values.ravel()
    both = np.isfinite(x) & np.isfinite(y)
    d = x[both] - y[both]
    cls = lambda z: np.digitize(z, [-2, -1.5, -1, 1, 1.5, 2])
    print(f"cells {both.sum():,} finite in both; only xnc finite {(np.isfinite(x) & ~np.isfinite(y)).sum():,}; "
          f"only xclim finite {(~np.isfinite(x) & np.isfinite(y)).sum():,}")
    print(f"r={np.corrcoef(x[both], y[both])[0, 1]:.5f} bias={d.mean():+.4f} MAE={np.abs(d).mean():.4f} "
          f"p99|d|={np.percentile(np.abs(d), 99):.3f} within0.1={(np.abs(d) < 0.1).mean() * 100:.2f}% "
          f"same_class={(cls(x[both]) == cls(y[both])).mean() * 100:.2f}%")


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "prep":
        prep()
    elif step == "xnc":
        run_xnc(int(sys.argv[2]))
    elif step == "xclim":
        run_xclim(int(sys.argv[2]))
    elif step == "compare":
        compare(int(sys.argv[2]), int(sys.argv[3]))
