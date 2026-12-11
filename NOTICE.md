# Third-party data and software notices

## Aschonitis et al. (2017) PET coefficient grids

`src/xnc_drought/data/aschonitis2017_pet_coefficients_0p5deg.nc` holds global 0.5° grids of revised annual Priestley–Taylor (`apt_short`, `apt_tall`) and Hargreaves–Samani (`chs2_short`, `chs2_tall`) coefficients, converted to NetCDF (float32, EPSG:4326, NaN over sea and Antarctica) from the original PANGAEA ESRI grids without changing their values beyond the documented rescaling (×100 for `apt`, ×100 000 for `chs2`).

- Paper: Aschonitis, V. G., Papamichail, D., Demertzi, K., Colombani, N., Mastrocicco, M., Ghirardini, A., Castaldelli, G., and Fano, E.-A. (2017). High-resolution global grids of revised Priestley–Taylor and Hargreaves–Samani coefficients for assessing ASCE-standardized reference crop evapotranspiration and solar radiation. *Earth System Science Data*, 9, 615–638. https://doi.org/10.5194/essd-9-615-2017
- Data: PANGAEA, https://doi.org/10.1594/PANGAEA.868808
- Licence: Creative Commons Attribution 3.0 (CC-BY-3.0). Cite the paper and the dataset when the grids are used.

These grids are distributed under their own licence, not under the EUPL-1.2 that covers the code of this repository.

## ERA5 example sample

`examples/data/era5_tp_daily_valencia_1981-2024.nc` holds ERA5 daily total precipitation for 63 cells around Valencia, 1981-2024, summed from hourly data, subset, converted to mm and rounded (details in `examples/data/README.md`). It is used by the example notebooks only and is not part of the installed package.

- Data: Hersbach, H., Bell, B., Berrisford, P., et al. (2023). ERA5 hourly data on single levels from 1940 to present. Copernicus Climate Change Service (C3S) Climate Data Store (CDS). https://doi.org/10.24381/cds.adbb2d47
- Licence: Creative Commons Attribution 4.0 (CC-BY-4.0), as stated by the Climate Data Store. Contains modified Copernicus Climate Change Service information 2026. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

## lmoments3

The L-moments fitting uses the `lmoments3` package, which is distributed under the GNU General Public License and is installed as a dependency, not bundled.

## scikit-gof (optional)

The optional `gof` extra installs `scikit-gof` (import name `skgof`, MIT licence, originally by Wojciech Ruszczewski) from the fork at https://github.com/artessen/scikit-gof, which keeps it working with current NumPy and SciPy. It is installed as a dependency, not bundled.
