from pathlib import Path

import xarray as xr


DATA_DIR = Path(__file__).resolve().parent
RAW_IMD_DIR = DATA_DIR / "raw" / "imd"
RAW_INSAT_DIR = DATA_DIR / "raw" / "insat"
PROCESSED_DIR = DATA_DIR / "processed"


def _pick_data_var(dataset: xr.Dataset, preferred_names: tuple[str, ...]) -> str:
    for name in preferred_names:
        if name in dataset.data_vars:
            return name
    return next(iter(dataset.data_vars))


def _load_optional_lst(master_lat: xr.DataArray, master_lon: xr.DataArray) -> xr.DataArray | None:
    lst_path = RAW_INSAT_DIR / "mock_insat_lst.nc"
    if not lst_path.exists():
        return None

    ds_lst = xr.open_dataset(lst_path)
    lst_var = _pick_data_var(ds_lst, ("LST", "lst", "insat_lst"))
    aligned = ds_lst.interp(lat=master_lat, lon=master_lon, method="nearest")
    return aligned[lst_var].rename("insat_lst")


def fuse_datasets():
    print("Loading REAL IMD datasets...")
    ds_rain = xr.open_dataset(RAW_IMD_DIR / "real_rain_025.nc")
    ds_tmax = xr.open_dataset(RAW_IMD_DIR / "real_tmax_1.nc")
    ds_tmin = xr.open_dataset(RAW_IMD_DIR / "real_tmin_1.nc")

    rain_var = _pick_data_var(ds_rain, ("rain", "rainfall"))
    tmax_var = _pick_data_var(ds_tmax, ("tmax", "max_temp"))
    tmin_var = _pick_data_var(ds_tmin, ("tmin", "min_temp"))

    master_lat = ds_rain["lat"]
    master_lon = ds_rain["lon"]

    print("\nRegridding coarse temperature data to the 0.25 degree master grid...")
    ds_tmax_aligned = ds_tmax.interp(lat=master_lat, lon=master_lon, method="linear")
    ds_tmin_aligned = ds_tmin.interp(lat=master_lat, lon=master_lon, method="linear")

    fused_vars = {
        "rainfall": ds_rain[rain_var].rename("rainfall"),
        "tmax": ds_tmax_aligned[tmax_var].rename("tmax"),
        "tmin": ds_tmin_aligned[tmin_var].rename("tmin"),
    }

    lst_da = _load_optional_lst(master_lat, master_lon)
    if lst_da is not None:
        fused_vars["insat_lst"] = lst_da
    else:
        print("\nNo INSAT LST file found at data/raw/insat/mock_insat_lst.nc; continuing without insat_lst.")

    fused_dataset = xr.Dataset(fused_vars)

    print("\n--- Final Fused Dataset ---")
    print(fused_dataset)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DIR / "fused_climate_tensor.nc"
    fused_dataset.to_netcdf(output_path)
    print(f"\nSaved fused tensor to {output_path}")


if __name__ == "__main__":
    fuse_datasets()