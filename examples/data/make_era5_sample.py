import glob, os, sys, numpy as np, xarray as xr
from xnc_drought.indices import _load_var_data
from xnc_tools import write_nc_xr
# Usage: python make_era5_sample.py <folder with yearly ERA5 daily tp files named YYYY*.nc> <output .nc>
files = sorted(f for f in glob.glob(os.path.join(sys.argv[1], '*.nc')) if 1981 <= int(os.path.basename(f)[:4]) <= 2024)
# Reading...
da = _load_var_data(files, 'tp', bbox=[-1.5, 0.5, 38.5, 40.0], centred='atlantic')
da = da.load()
da['time'] = da.indexes['time'].normalize()
print(da.dims, da.shape, float(da.lon.min()), float(da.lon.max()), float(da.lat.min()), float(da.lat.max()), str(da.time.values[[0, -1]]))
# Processing...
da = (da * 1000.0).clip(min=0).round(1).astype('float32')
da.name = 'tp'
da.attrs = {'long_name': 'daily total precipitation', 'units': 'mm/day'}
ds = da.to_dataset()
assert ds.indexes['time'].is_unique and (np.diff(ds.time.values).astype('timedelta64[D]') == np.timedelta64(1, 'D')).all()
ds.attrs = {
    'title': 'ERA5 daily total precipitation, eastern Spain (Valencia), 1981-2024: example dataset for xnc-drought',
    'source': 'ERA5 hourly data on single levels (Hersbach et al., 2023), https://doi.org/10.24381/cds.adbb2d47, summed to daily totals',
    'licence': 'CC-BY 4.0 (Copernicus Climate Data Store)',
    'acknowledgement': 'Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.',
    'history': 'Subset to lon -1.5..0.5, lat 38.5..40.0, converted from m to mm and rounded to 0.1 mm, negative values set to 0',
}
# Writing...
out = sys.argv[2]
write_nc_xr(ds, out)
print(os.path.getsize(out) / 1e6, 'MB', float(da.max()), float((da == 0).mean()))
