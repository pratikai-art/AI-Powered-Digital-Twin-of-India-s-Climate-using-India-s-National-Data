import os
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np

# IMD Rainfall grid specs (0.25° resolution)
RAIN_LAT_START, RAIN_LAT_END = 6.5, 38.5
RAIN_LON_START, RAIN_LON_END = 66.5, 100.0
RAIN_NLAT, RAIN_NLON = 129, 135
RAIN_MISSING = -999.0

# IMD Temperature grid specs (1.0° resolution)
TEMP_LAT_START, TEMP_LAT_END = 7.5, 37.5
TEMP_LON_START, TEMP_LON_END = 67.5, 97.5
TEMP_NLAT, TEMP_NLON = 31, 31
TEMP_MISSING = 99.9


def parse_imd_rainfall(filepath):
    """Parse one day of IMD 0.25° gridded rainfall binary file."""
    with open(filepath, "rb") as file_handle:
        raw = np.fromfile(file_handle, dtype=np.float32)

    expected = RAIN_NLAT * RAIN_NLON
    if len(raw) == expected + 1:
        raw = raw[1:]

    if len(raw) != expected:
        raise ValueError(f"Unexpected rainfall file size for {filepath}: {len(raw)} values")

    data = raw.reshape(RAIN_NLAT, RAIN_NLON)
    data[data == RAIN_MISSING] = np.nan

    lats = np.arange(RAIN_LAT_START, RAIN_LAT_END + 0.01, 0.25)
    lons = np.arange(RAIN_LON_START, RAIN_LON_END + 0.01, 0.25)
    return data, lats, lons


def parse_imd_temperature(filepath):
    """Parse one day of IMD 1.0° gridded temperature binary file."""
    with open(filepath, "rb") as file_handle:
        raw = np.fromfile(file_handle, dtype=np.float32)

    expected = TEMP_NLAT * TEMP_NLON
    if len(raw) == expected + 1:
        raw = raw[1:]

    if len(raw) != expected:
        raise ValueError(f"Unexpected temperature file size for {filepath}: {len(raw)} values")

    data = raw.reshape(TEMP_NLAT, TEMP_NLON)
    data[data == TEMP_MISSING] = np.nan

    lats = np.arange(TEMP_LAT_START, TEMP_LAT_END + 0.01, 1.0)
    lons = np.arange(TEMP_LON_START, TEMP_LON_END + 0.01, 1.0)
    return data, lats, lons


def load_year_rainfall(data_dir, year):
    """Load all daily rainfall files for a given year into a (days, 129, 135) array."""
    start = datetime(year, 1, 1)
    days = 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365
    stack = np.full((days, RAIN_NLAT, RAIN_NLON), np.nan, dtype=np.float32)

    for day_index in range(days):
        date = start + timedelta(days=day_index)
        fname = f"Rainfall_ind{year}{date.month:02d}{date.day:02d}_rfp25.grd"
        fpath = os.path.join(data_dir, fname)
        if os.path.exists(fpath):
            data, _, _ = parse_imd_rainfall(fpath)
            stack[day_index] = data
        else:
            print(f"  Missing: {fname}")

    return stack


if __name__ == "__main__":
    # Replace this with one of your downloaded IMD rainfall files.
    test_file = "data/raw/rainfall/Rainfall_ind20230615_rfp25.grd"

    if os.path.exists(test_file):
        grid, lats, lons = parse_imd_rainfall(test_file)
        print(f"Shape: {grid.shape}")
        print(f"Lat range: {lats[0]:.1f} to {lats[-1]:.1f}")
        print(f"Lon range: {lons[0]:.1f} to {lons[-1]:.1f}")
        print(f"Rainfall range: {np.nanmin(grid):.1f} to {np.nanmax(grid):.1f} mm")

        plt.figure(figsize=(10, 6))
        plt.contourf(lons, lats, grid, levels=20, cmap="Blues")
        plt.colorbar(label="Rainfall (mm)")
        plt.title("IMD Rainfall - Test Parse")
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.savefig("test_parse.png", dpi=100)
        print("Saved test_parse.png - open it to visually verify.")
    else:
        print(f"File not found: {test_file}")
        print("Update the path to one of your downloaded files.")
