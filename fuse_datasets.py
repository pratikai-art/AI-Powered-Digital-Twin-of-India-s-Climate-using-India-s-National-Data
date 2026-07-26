import xarray as xr
import os
import glob


def fuse_datasets():
    print("Loading REAL IMD datasets...")
    # Pointing directly to the root data folder where your conversion script just saved them
    ds_rain = xr.open_dataset('data/raw/imd/real_rain_025.nc')
    ds_tmax = xr.open_dataset('data/raw/imd/real_tmax_1.nc')
    ds_tmin = xr.open_dataset('data/raw/imd/real_tmin_1.nc')

    print("Loading REAL INSAT Satellite datasets...")
    insat_files = glob.glob('data/raw/insat/*.h5')

    if len(insat_files) > 0:
        ds_sst_raw = xr.open_mfdataset(insat_files, engine='h5netcdf', combine='by_coords')
        ds_sst_daily = ds_sst_raw.resample(time='1D').mean()
    else:
        print("WARNING: No INSAT .h5 files found. Proceeding without satellite data.")
        ds_sst_daily = None

    master_lat = ds_rain['lat']
    master_lon = ds_rain['lon']

    print("\nRegridding all layers to the 0.25 Master Grid...")
    ds_tmax_aligned = ds_tmax.interp(lat=master_lat, lon=master_lon, method='linear')
    ds_tmin_aligned = ds_tmin.interp(lat=master_lat, lon=master_lon, method='linear')

    fused_vars = {
        'rainfall': ds_rain['rain'],
        'tmax': ds_tmax_aligned['tmax'],
        'tmin': ds_tmin_aligned['tmin'],
    }

    if ds_sst_daily is not None:
        if 'lat' in ds_sst_daily.dims and 'lon' in ds_sst_daily.dims:
            ds_sst_aligned = ds_sst_daily.interp(lat=master_lat, lon=master_lon, method='nearest')
            fused_vars['insat_sst'] = ds_sst_aligned['SST']
        else:
            print("WARNING: INSAT files use GeoY/GeoX curvilinear grid; skipping insat_sst in this fusion run.")

    fused_dataset = xr.Dataset(fused_vars)
    fused_dataset = fused_dataset.ffill(dim='time').bfill(dim='time')

    print("\n--- Final Fused Tensor Shape ---")
    print(fused_dataset)

    os.makedirs('data/processed', exist_ok=True)
    fused_dataset.to_netcdf('data/processed/fused_climate_tensor.nc')
    print("\nSaved fused tensor to data/processed/fused_climate_tensor.nc")


if __name__ == "__main__":
    fuse_datasets()