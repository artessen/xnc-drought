# Compares the operational GDO spa03 (ver2-0-0) with SPI-3 recomputed by xnc-drought from GDO prera
import os
# Paths: set XND_DATA (GDO GeoTIFFs and inputs), XND_WORK (working files) and XND_DOCS (figures); defaults are relative
DATA = os.environ.get('XND_DATA', 'data'); WORK = os.environ.get('XND_WORK', 'work'); DOCS = os.environ.get('XND_DOCS', 'docs')
import glob, os, re, json, numpy as np, pandas as pd, rasterio, xarray as xr
import warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, cartopy.crs as ccrs
files = sorted(glob.glob(f'{DATA}/spa03/gdo/ver2-0-0/20*/spa03_m_gdo_*.tif'))
arrs, times = [], []
for f in files:
    with rasterio.open(f) as r:
        arrs.append(r.read(1)); tr = r.transform; h, w = r.shape
    times.append(pd.Timestamp(re.search(r'_(\d{8})_', os.path.basename(f)).group(1)))
lon = tr.c + tr.a * (np.arange(w) + 0.5); lat = tr.f + tr.e * (np.arange(h) + 0.5)
gdo = xr.DataArray(np.stack(arrs), dims=('time', 'lat', 'lon'), coords={'time': times, 'lat': lat, 'lon': lon}).sortby('lat')
xnc = xr.open_dataset(f'{WORK}/xnc_spi_from_prera_spi09.nc')['spi'].load()
xnc = xnc.assign_coords(time=xnc.time.dt.floor('D'))
gdo, xnc = xr.align(gdo, xnc, join='inner')
assert gdo.sizes == xnc.sizes, (gdo.sizes, xnc.sizes)
a, b = gdo.values.astype('float64'), xnc.values.astype('float64')
fa, fb = np.isfinite(a), np.isfinite(b); both = fa & fb
d = (b - a)[both]
edges = [-np.inf, -2, -1.5, -1, 1, 1.5, 2, np.inf]
ca, cb = np.digitize(a[both], edges[1:-1], right=True), np.digitize(b[both], edges[1:-1], right=True)
r = {
    'dekads': int(gdo.sizes['time']), 'first': str(gdo.time.values[0])[:10], 'last': str(gdo.time.values[-1])[:10],
    'cells_compared': int(both.sum()), 'only_gdo_finite': int((fa & ~fb).sum()), 'only_xnc_finite': int((fb & ~fa).sum()),
    'nan_in_both': int((np.isnan(a) & np.isnan(b)).sum()),
    'inf_gdo': int(np.isinf(a).sum()), 'inf_xnc': int(np.isinf(b).sum()),
    'bias': float(d.mean()), 'mae': float(np.abs(d).mean()), 'rmse': float(np.sqrt((d ** 2).mean())),
    'p99_abs': float(np.percentile(np.abs(d), 99)), 'max_abs': float(np.abs(d).max()),
    'share_abs_lt_0.01': float((np.abs(d) < 0.01).mean()), 'share_abs_lt_0.1': float((np.abs(d) < 0.1).mean()),
    'pearson_r': float(np.corrcoef(a[both], b[both])[0, 1]), 'class_agreement': float((ca == cb).mean()),
    'class_agreement_drought_cells': float((ca[ca <= 2] == cb[ca <= 2]).mean()),
}
json.dump(r, open(f'{WORK}/compare_results.json', 'w'), indent=1)
for k, v in r.items(): print(f'{k:30s} {v}')
# Figures
os.makedirs(f'{DOCS}', exist_ok=True)
mad = np.abs(xnc - gdo).mean('time')
fig, ax = plt.subplots(figsize=(10, 5.4), subplot_kw={'projection': ccrs.EqualEarth(central_longitude=0)})
im = ax.pcolormesh(mad.lon, mad.lat, mad.values, transform=ccrs.PlateCarree(), cmap='viridis', vmin=0, vmax=0.05, shading='auto', rasterized=True)
ax.set_global(); ax.coastlines(linewidth=0.4)
cb = fig.colorbar(im, ax=ax, orientation='horizontal', shrink=0.6, pad=0.04, extend='max')
cb.set_label('mean |SPI-3 xnc-drought − SPI-3 GDO spa03|, 2021-2025 (dekads)')
ax.set_title('xnc-drought SPI-3 recomputed from GDO prera vs operational GDO spa03 (WGS 84 / Equal Earth)', fontsize=9)
fig.savefig(f'{DOCS}/validation_gdo_spa03_mad.png', dpi=150, bbox_inches='tight')
t = str(gdo.time.values[len(gdo.time) // 2])[:10]
fig, axs = plt.subplots(1, 2, figsize=(14, 4), subplot_kw={'projection': ccrs.EqualEarth(central_longitude=0)})
for ax, da, name in zip(axs, (gdo.sel(time=t), xnc.sel(time=t)), ('GDO spa03', 'xnc-drought')):
    im = ax.pcolormesh(da.lon, da.lat, da.values, transform=ccrs.PlateCarree(), cmap='RdBu', vmin=-3, vmax=3, shading='auto', rasterized=True)
    ax.set_global(); ax.coastlines(linewidth=0.4); ax.set_title(f'{name}, SPI-3, {t}', fontsize=10)
fig.colorbar(im, ax=axs, orientation='horizontal', shrink=0.5, pad=0.05, extend='both', label='SPI-3')
fig.savefig(f'{DOCS}/validation_gdo_spa03_sample.png', dpi=130, bbox_inches='tight')
print('figures written')
