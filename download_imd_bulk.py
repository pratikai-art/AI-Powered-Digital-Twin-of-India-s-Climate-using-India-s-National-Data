import imdlib as imd
import os

def bulk_download_imd():
    # Define the years we want for our AI model
    start_yr = 2021
    end_yr = 2025
    
    # 1. Download Rainfall
    print("\n--- Fetching IMD Rainfall Data ---")
    os.makedirs('data/raw/imd/rain', exist_ok=True)
    # The library automatically hits the IMD servers and pulls the binary files
    imd.get_data('rain', start_yr, end_yr, fn_format='yearwise', file_dir='data/raw/imd/rain')
    
    # 2. Download Max Temp
    print("\n--- Fetching IMD Max Temperature Data ---")
    os.makedirs('data/raw/imd/tmax', exist_ok=True)
    imd.get_data('tmax', start_yr, end_yr, fn_format='yearwise', file_dir='data/raw/imd/tmax')
    
    # 3. Download Min Temp
    print("\n--- Fetching IMD Min Temperature Data ---")
    os.makedirs('data/raw/imd/tmin', exist_ok=True)
    imd.get_data('tmin', start_yr, end_yr, fn_format='yearwise', file_dir='data/raw/imd/tmin')

    print("\nSuccess! All binary files have been downloaded into data/raw/imd/")

if __name__ == "__main__":
    bulk_download_imd()