import os
import glob


def verify_dataset_completeness():
    print("========================================")
    print("   CLIMATE DIGITAL TWIN DATA VERIFIER   ")
    print("========================================\n")

    # Define the expected time window based on your project
    expected_years = [2021, 2022, 2023, 2024, 2025]

    # --- 1. Verify IMD Ground Data ---
    print("--- Checking IMD Ground Sensors ---")
    imd_vars = {
        'Rainfall (0.25)': 'data/raw/imd/rain',
        'Max Temp (1.0)': 'data/raw/imd/tmax',
        'Min Temp (1.0)': 'data/raw/imd/tmin'
    }

    for name, path in imd_vars.items():
        if not os.path.exists(path):
            print(f"[MISSING] Directory not found: {path}")
            continue

        files = os.listdir(path)
        found_years = []
        for year in expected_years:
            # Check if any file in the folder contains the year string (e.g., '2021')
            if any(str(year) in f for f in files):
                found_years.append(year)

        missing_years = set(expected_years) - set(found_years)

        if not missing_years:
            print(f"[OK] {name}: All expected years ({expected_years[0]}-{expected_years[-1]}) are present.")
        else:
            print(f"[WARNING] {name}: Missing files for years -> {sorted(list(missing_years))}")

    # --- 2. Verify INSAT Satellite Data ---
    print("\n--- Checking INSAT Satellite Data ---")
    insat_path = 'data/raw/insat'

    if not os.path.exists(insat_path):
        print(f"[MISSING] INSAT directory not found: {insat_path}")
    else:
        insat_files = glob.glob(os.path.join(insat_path, '*.h5')) + glob.glob(os.path.join(insat_path, '*.nc'))
        print(f"Total Satellite passes found: {len(insat_files)}")

        # Check for specific product codes in the filenames
        lst_count = sum(1 for f in insat_files if 'L2B_LST' in f)
        sst_count = sum(1 for f in insat_files if 'L2B_SST' in f)
        imc_count = sum(1 for f in insat_files if 'L2B_IMC' in f)

        print(f" -> LST (Land Surface Temp) files: {lst_count}")
        print(f" -> SST (Sea Surface Temp) files:  {sst_count}")
        print(f" -> IMC (Rainfall/Cloud) files:    {imc_count}")

        if len(insat_files) == 0:
            print("[WARNING] No satellite data found. Did the MOSDAC downloader complete?")
        elif lst_count == 0 or sst_count == 0 or imc_count == 0:
            print("[NOTE] You are missing one or more specific INSAT products. (This is okay for a partial PoC, but flag it if unexpected).")

    print("\n========================================")
    print("             VERIFICATION COMPLETE      ")
    print("========================================")


if __name__ == "__main__":
    verify_dataset_completeness()