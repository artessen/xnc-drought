# Stacks the GDO prera dekadal GeoTIFFs into one NetCDF per year (lat ascending, time from the file name)
import os
# Paths: set XND_DATA (GDO GeoTIFFs and inputs), XND_WORK (working files) and XND_DOCS (figures); defaults are relative
DATA = os.environ.get('XND_DATA', 'data'); WORK = os.environ.get('XND_WORK', 'work'); DOCS = os.environ.get('XND_DOCS', 'docs')
import glob, os, re, numpy as np, pandas as pd, rasterio, xarray as xr
from xnc_tools import write_nc_xr
src = f'{DATA}/prera/gdo/ver2-0-0'
for y in range(1991, 2026):
    out = f'{WORK}/prera/prera_gdo_{y}.nc'
    if os.path.exists(out): continue
    files = sorted(glob.glob(f'{src}/{y}/prera_m_gdo_{y}*_t_*.tif'))
    assert len(files) == 36, (y, len(files))
    arrs, times = [], []
    for f in files:
        with rasterio.open(f) as r:
            arrs.append(r.read(1)); tr = r.transform; h, w = r.shape
        times.append(pd.Timestamp(re.search(r'_(\d{8})_', os.path.basename(f)).group(1)))
    lon = tr.c + tr.a * (np.arange(w) + 0.5); lat = tr.f + tr.e * (np.arange(h) + 0.5)
    da = xr.DataArray(np.stack(arrs), dims=('time', 'lat', 'lon'), coords={'time': times, 'lat': lat, 'lon': lon},
                      name='prera', attrs={'units': 'mm', 'long_name': '10-day cumulative precipitation, ERA5 (GDO prera v2.0.0)'}).sortby('lat')
    write_nc_xr(da, out, attrs={'source': 'CEMS GDO prera ver2-0-0 GeoTIFFs, s3://edogdo/archive/prera/gdo/ver2-0-0/'})
print('done', len(glob.glob(f'{WORK}/prera/*.nc')))
