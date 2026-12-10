import os
# Paths: set XND_DATA (GDO GeoTIFFs and inputs), XND_WORK (working files) and XND_DOCS (figures); defaults are relative
DATA = os.environ.get('XND_DATA', 'data'); WORK = os.environ.get('XND_WORK', 'work'); DOCS = os.environ.get('XND_DOCS', 'docs')
import sys, time, glob, threading, psutil, os
import warnings; warnings.filterwarnings('ignore')
peak = [0]
def watch():
    me = psutil.Process(os.getpid())
    while True:
        try: peak[0] = max(peak[0], me.memory_info().rss + sum(c.memory_info().rss for c in me.children(recursive=True)))
        except Exception: pass
        time.sleep(0.5)
if __name__ == '__main__':
    import xnc_drought as xd, xarray as xr
    threading.Thread(target=watch, daemon=True).start()
    files = sorted(f for f in glob.glob(f'{DATA}/era5_tp_dekad/*.nc') if 1990 <= int(f.split('/')[-1][:4]) <= 2025)
    t0 = time.time()
    xd.spi(var=files, var_name='tp', periodicity='dekadal', agg_period=[1, 3], reference_period=[1991, 2020], computation_period=[1991, 2025],
           centred='atlantic', ncores=8, max_memory_gb=30, out_file=f'{WORK}/global/era5_spi_dekad.nc', overwrite=True, verbose=True)
    dt = time.time() - t0
    z = xr.open_dataset(f'{WORK}/global/era5_spi_dekad_spi03.nc')['spi']
    print(f"GLOBAL tiled: shape={dict(z.sizes)} time={dt/60:.1f} min total_peak={peak[0]/1e9:.1f}GB finite={float(z.isel(time=slice(-36, None)).notnull().mean()):.3f}", flush=True)
