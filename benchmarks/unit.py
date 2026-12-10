import os
# Paths: set XND_DATA (GDO GeoTIFFs and inputs), XND_WORK (working files) and XND_DOCS (figures); defaults are relative
DATA = os.environ.get('XND_DATA', 'data'); WORK = os.environ.get('XND_WORK', 'work'); DOCS = os.environ.get('XND_DOCS', 'docs')
import sys, time, glob, resource
import warnings; warnings.filterwarnings('ignore')
if __name__ == '__main__':
    import xnc_drought as xd
    files = sorted(glob.glob(f'{DATA}/era5_tp_dekad/*.nc'))
    files = [f for f in files if 1990 <= int(f.split('/')[-1][:4]) <= 2025]
    ncores = int(sys.argv[1]); bbox = [float(x) for x in sys.argv[2].split(',')]
    t0 = time.time()
    out = xd.spi(var=files, var_name='tp', periodicity='dekadal', agg_period=[3], reference_period=[1991, 2020],
                 computation_period=[1991, 2025], bbox=bbox, ncores=ncores)
    dt = time.time() - t0
    z = out[0]['spi']
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    peak_c = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2
    print(f'ncores={ncores} bbox={bbox} shape={dict(z.sizes)} time={dt:.1f}s peak_driver={peak:.2f}GB peak_worker={peak_c:.2f}GB finite={float(z.notnull().mean()):.3f}')
