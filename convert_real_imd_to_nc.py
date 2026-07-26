import os
import re
import shutil
import imdlib as imd


def fix_and_rename_files():
    print("-> Organizing and renaming files for imdlib...")
    variables = ['rain', 'tmax', 'tmin']
    base_dir = 'data/raw/imd'

    for var in variables:
        target_dir = os.path.join(base_dir, var)
        os.makedirs(target_dir, exist_ok=True)

        # 1. If files are accidentally in the root directory (e.g., ./rain/), move them
        root_dir = f'./{var}'
        if os.path.exists(root_dir) and os.path.isdir(root_dir):
            for f in os.listdir(root_dir):
                old_loc = os.path.join(root_dir, f)
                new_loc = os.path.join(target_dir, f)
                shutil.move(old_loc, new_loc)

        # 2. Rename files in the target directory to exactly YYYY.grd
        for filename in os.listdir(target_dir):
            # Look for a 4-digit year between 2021 and 2025
            match = re.search(r'(202[1-5])', filename)
            if match and not filename.endswith('.nc'):
                year = match.group(1)
                new_name = f"{year}.grd"
                old_path = os.path.join(target_dir, filename)
                new_path = os.path.join(target_dir, new_name)

                # Only rename if it isn't already named correctly
                if old_path != new_path:
                    # Handle Windows case-insensitivity file conflicts gracefully
                    if os.path.exists(new_path):
                        os.remove(new_path)
                    os.rename(old_path, new_path)
                    print(f"   [FIXED] {var}: {filename} -> {new_name}")


def convert_all_imd():
    data_dir = 'data/raw/imd'
    start_yr = 2021
    end_yr = 2025

    print("==========================================")
    print(f"  IMD BULK CONVERTER ({start_yr} - {end_yr})")
    print("==========================================\n")

    # Run the file fixer first
    fix_and_rename_files()
    print("")

    # 1. Process Rainfall (0.25 Degree)
    try:
        print("-> Reading Rainfall data...")
        rain_data = imd.open_data('rain', start_yr, end_yr, 'yearwise', data_dir)
        rain_ds = rain_data.get_xarray()
        rain_out = f'{data_dir}/real_rain_025.nc'
        rain_ds.to_netcdf(rain_out)
        print(f"   [OK] Saved 5-year Rainfall Tensor to: {rain_out}\n")
    except Exception as e:
        print(f"   [ERROR] Failed to process Rainfall: {e}\n")

    # 2. Process Maximum Temperature (1.0 Degree)
    try:
        print("-> Reading Max Temperature data...")
        tmax_data = imd.open_data('tmax', start_yr, end_yr, 'yearwise', data_dir)
        tmax_ds = tmax_data.get_xarray()
        tmax_out = f'{data_dir}/real_tmax_1.nc'
        tmax_ds.to_netcdf(tmax_out)
        print(f"   [OK] Saved 5-year Max Temp Tensor to: {tmax_out}\n")
    except Exception as e:
        print(f"   [ERROR] Failed to process Max Temp: {e}\n")

    # 3. Process Minimum Temperature (1.0 Degree)
    try:
        print("-> Reading Min Temperature data...")
        tmin_data = imd.open_data('tmin', start_yr, end_yr, 'yearwise', data_dir)
        tmin_ds = tmin_data.get_xarray()
        tmin_out = f'{data_dir}/real_tmin_1.nc'
        tmin_ds.to_netcdf(tmin_out)
        print(f"   [OK] Saved 5-year Min Temp Tensor to: {tmin_out}\n")
    except Exception as e:
        print(f"   [ERROR] Failed to process Min Temp: {e}\n")

    print("==========================================")
    print("        ALL CONVERSIONS COMPLETE!         ")
    print("==========================================")


if __name__ == "__main__":
    convert_all_imd()