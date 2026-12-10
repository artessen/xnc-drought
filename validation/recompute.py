import os
# Paths: set XND_DATA (GDO GeoTIFFs and inputs), XND_WORK (working files) and XND_DOCS (figures); defaults are relative
DATA = os.environ.get('XND_DATA', 'data'); WORK = os.environ.get('XND_WORK', 'work'); DOCS = os.environ.get('XND_DOCS', 'docs')
import glob, time
import warnings; warnings.filterwarnings('ignore')
if __name__ == '__main__':
    import xnc_drought as xd
    files = sorted(glob.glob(f'{WORK}/prera/prera_gdo_*.nc'))
    t0 = time.time()
    xd.spi(var=files, var_name='prera', periodicity='dekadal', agg_period=[9], reference_period=[1991, 2020],
           computation_period=[2021, 2025], min_obs_points=10, ncores=8, max_memory_gb=30,
           out_file=f'{WORK}/xnc_spi_from_prera.nc', overwrite=True, verbose=True)
    print(f'RECOMPUTE done in {(time.time()-t0)/60:.1f} min', flush=True)
