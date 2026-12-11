# Example data

`era5_tp_daily_valencia_1981-2024.nc`: ERA5 daily total precipitation (mm/day) for 63 cells at 0.25° over eastern Spain around Valencia (lon -1.5 to 0.5, lat 38.5 to 40.0), 1 January 1981 to 31 December 2024, 1.1 MB. It is used by the return-levels example notebook and can be used to try any function of the package on real data.

**Source.** Hersbach, H., Bell, B., Berrisford, P., et al. (2023). ERA5 hourly data on single levels from 1940 to present. Copernicus Climate Change Service (C3S) Climate Data Store (CDS). https://doi.org/10.24381/cds.adbb2d47. Hourly totals were summed to daily totals, subset to the box above, converted from m to mm, rounded to 0.1 mm and negative values set to 0, with [`make_era5_sample.py`](make_era5_sample.py) (the input paths in that script are those of the author's workstation).

**Licence.** The Climate Data Store distributes ERA5 under the CC-BY 4.0 licence. Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains. This file is not covered by the EUPL-1.2 licence of the code.
