import os
import imdlib as imd

def convert_all_imd():
    data_dir = 'data/raw/imd'
    start_yr = 2021
    end_yr = 2025
    
    print(f"==========================================")
    print(f"  IMD BULK CONVERTER ({start_yr} - {end_yr})")
    print(f"==========================================\n")

    # 1. Process Rainfall (0.25 Degree)
    try:
        print("-> Reading Rainfall data...")
        rain_data = imd.open_data('rain', start_yr, end_yr, 'yearwise', data_dir)
        rain_ds = rain_data.get_xarray()
        rain_out = f'{data_dir}/real_rain_025.nc'
        rain_ds.to_netcdf(rain_out)
        print(f"[OK] Saved 5-year Rainfall Tensor to: {rain_out}\n")
    except Exception as e:
        print(f"[ERROR] Failed to process Rainfall: {e}\n")

    # 2. Process Maximum Temperature (1.0 Degree)
    try:
        print("-> Reading Max Temperature data...")
        tmax_data = imd.open_data('tmax', start_yr, end_yr, 'yearwise', data_dir)
        tmax_ds = tmax_data.get_xarray()
        tmax_out = f'{data_dir}/real_tmax_1.nc'
        tmax_ds.to_netcdf(tmax_out)
        print(f"[OK] Saved 5-year Max Temp Tensor to: {tmax_out}\n")
    except Exception as e:
        print(f"[ERROR] Failed to process Max Temp: {e}\n")

    # 3. Process Minimum Temperature (1.0 Degree)
    try:
        print("-> Reading Min Temperature data...")
        tmin_data = imd.open_data('tmin', start_yr, end_yr, 'yearwise', data_dir)
        tmin_ds = tmin_data.get_xarray()
        tmin_out = f'{data_dir}/real_tmin_1.nc'
        tmin_ds.to_netcdf(tmin_out)
        print(f"[OK] Saved 5-year Min Temp Tensor to: {tmin_out}\n")
    except Exception as e:
        print(f"[ERROR] Failed to process Min Temp: {e}\n")

    print("==========================================")
    print("        ALL CONVERSIONS COMPLETE!         ")
    print("==========================================")

if __name__ == "__main__":
    convert_all_imd()