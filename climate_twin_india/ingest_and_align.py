import os
import numpy as np
import pandas as pd
import xarray as xr
import imdlib as imd

def download_imd_data(variable, start_year, end_year):
    """
    Downloads binary grid data from IMD Pune.
    variable options: 'rain' (0.25x0.25 deg), 'tmax' (1.0x1.0 deg), 'tmin' (1.0x1.0 deg)
    """
    print(f"--- Downloading IMD {variable} data for {start_year}-{end_year} ---")
    # This automatically downloads files to your current working directory
    data = imd.get_data(variable, start_year, end_year, fn_format='yearwise')
    return data

def process_and_align_pipeline():
    # Define a bounding box for our pilot region (Example: Central India / Maharashtra region)
    # Latitude: 15.0 to 22.0 North | Longitude: 73.0 to 80.0 East
    lat_min, lat_max = 15.0, 22.0
    lon_min, lon_max = 73.0, 80.0
    
    start_year, end_year = 2021, 2022  # Small window for rapid PoC development
    
    # 1. Download and open Rainfall (Native Resolution: 0.25 x 0.25)
    download_imd_data('rain', start_year, end_year)
    rain_data = imd.open_data('rain', start_year, end_year, 'yearwise').get_xarray()
    
    # 2. Download and open Max Temperature (Native Resolution: 1.0 x 1.0)
    download_imd_data('tmax', start_year, end_year)
    tmax_data = imd.open_data('tmax', start_year, end_year, 'yearwise').get_xarray()
    
    # Rename variables for clarity
    rain_ds = rain_data.rename({'rain': 'rainfall'})
    tmax_ds = tmax_data.rename({'tmax': 'max_temp'})
    
    print("\n--- Raw Data Shapes ---")
    print(f"Rainfall shape: {rain_ds['rainfall'].shape}")
    print(f"Max Temp shape: {tmax_ds['max_temp'].shape}")
    
    # 3. Define Master Target Grid (Standardizing to Rainfall's 0.25-degree grid)
    target_lat = np.arange(lat_min, lat_max + 0.25, 0.25)
    target_lon = np.arange(lon_min, lon_max + 0.25, 0.25)
    
    print("\n--- Aligning and Regridding to Pilot Region ---")
    
    # Slice and interpolate rainfall to exact target coordinates
    rain_pilot = rain_ds.sel(lat=slice(lat_min, lat_max), lon=slice(lon_min, lon_max))
    rain_pilot = rain_pilot.interp(lat=target_lat, lon=target_lon, method='linear')
    
    # Upsample/Interpolate coarse 1-degree Temperature to match the 0.25-degree grid
    tmax_pilot = tmax_ds.sel(lat=slice(lat_min, lat_max), lon=slice(lon_min, lon_max))
    tmax_pilot = tmax_pilot.interp(lat=target_lat, lon=target_lon, method='linear')
    
    # 4. Generate Synthetic INSAT Satellite LST Layer 
    # (Matches target grid dimensions perfectly to simulate MOSDAC NetCDF integration)
    time_steps = len(rain_pilot['time'])
    lat_steps = len(target_lat)
    lon_steps = len(target_lon)
    
    # Simulate land surface temperature tracking slightly above air temperature
    simulated_lst = tmax_pilot['max_temp'].values + np.random.uniform(1.5, 3.0, size=(time_steps, lat_steps, lon_steps))
    
    insat_lst_da = xr.DataArray(
        simulated_lst,
        coords=[rain_pilot['time'], target_lat, target_lon],
        dims=['time', 'lat', 'lon'],
        name='insat_lst'
    )
    
    # 5. Sensor Fusion: Combine all aligned layers into a single Dataset
    climate_twin_dataset = xr.Dataset({
        'rainfall': rain_pilot['rainfall'],
        'max_temp': tmax_pilot['max_temp'],
        'insat_lst': insat_lst_da
    })
    
    # Forward-fill any NaN values caused by missing sensor pings
    climate_twin_dataset = climate_twin_dataset.ffill(dim='time').bfill(dim='time')
    
    print("\n--- Unified Fused Dataset Summary ---")
    print(climate_twin_dataset)
    
    # 6. Save to disk as an Analysis-Ready NetCDF file
    output_path = 'data/processed/pilot_fused_climate_grid.nc'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    climate_twin_dataset.to_netcdf(output_path)
    print(f"\nSuccessfully created and saved aligned dataset to: {output_path}")

if __name__ == "__main__":
    process_and_align_pipeline()
