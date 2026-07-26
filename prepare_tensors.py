import os
import numpy as np
import xarray as xr
import json

def build_sequences_and_split():
    print("--- Phase 2: Building Tensors ---")
    
    # 1. Load the fused data
    ds = xr.open_dataset('data/processed/fused_climate_tensor.nc').fillna(0)
    var_names = list(ds.data_vars)
    raw_data = np.stack([ds[v].values for v in var_names], axis=1)

    # 2. Normalize
    min_vals = raw_data.min(axis=(0, 2, 3), keepdims=True)
    max_vals = raw_data.max(axis=(0, 2, 3), keepdims=True)
    denom = np.where((max_vals - min_vals) == 0, 1.0, max_vals - min_vals)
    normalized_data = (raw_data - min_vals) / denom

    # 3. Save Scalers
    with open('data/processed/scalers.json', 'w') as f:
        json.dump({"channels": var_names, "min": min_vals.flatten().tolist(), "max": max_vals.flatten().tolist()}, f)

    # 4. Build Windows (7 days in, 3 days out)
    rain_idx = var_names.index('rainfall')
    X, Y = [], []
    for i in range(len(normalized_data) - 10 + 1):
        X.append(normalized_data[i : i + 7])
        Y.append(normalized_data[i + 7 : i + 10, rain_idx:rain_idx+1, :, :])

    X, Y = np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)

    # 5. Split and Save
    split1, split2 = int(len(X) * 0.6), int(len(X) * 0.8)
    np.save('data/processed/X_train.npy', X[:split1]); np.save('data/processed/Y_train.npy', Y[:split1])
    np.save('data/processed/X_val.npy', X[split1:split2]); np.save('data/processed/Y_val.npy', Y[split1:split2])
    np.save('data/processed/X_test.npy', X[split2:]); np.save('data/processed/Y_test.npy', Y[split2:])
    
    print("Files saved to data/processed/ ... Phase 2 Complete.")

if __name__ == "__main__":
    build_sequences_and_split()