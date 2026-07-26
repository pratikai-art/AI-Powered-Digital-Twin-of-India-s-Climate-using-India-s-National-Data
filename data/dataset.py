import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class IMDWeatherDataset(Dataset):
    """
    Sliding-window PyTorch Dataset for IMD Gridded Weather Data.
    
    Slices a continuous timeline (T, H, W) into:
      - Input (X): 7 consecutive past days  -> Shape: (7, Channels, 129, 135)
      - Target (Y): 3 consecutive future days -> Shape: (3, 129, 135)
    """
    def __init__(self, data_stack, input_window=7, target_window=3, apply_log1p=True, is_dual_head=False):
        super().__init__()
        self.input_window = input_window
        self.target_window = target_window
        self.total_window = input_window + target_window
        self.is_dual_head = is_dual_head
        
        # 1. Clean missing IMD values (-999.0) and NaNs -> turn to 0.0 mm
        clean_data = np.nan_to_num(data_stack, nan=0.0)
        clean_data = np.where(clean_data < 0, 0.0, clean_data)

        # 2. Meteorology Trick: Log-transform rainfall
        # Neural nets hate inputs spanning 0mm to 400mm. log(1 + 400) = ~6.0. 
        # Squeezing the data into a [0.0, 6.5] range makes Gradient Descent stable.
        if apply_log1p:
            self.data = np.log1p(clean_data)
        else:
            self.data = clean_data

        # Ensure explicit Channel dimension exists -> (Time, Channels, H, W)
        if self.data.ndim == 3:
            self.data = np.expand_dims(self.data, axis=1) # Adds C=1
            
        self.num_days = self.data.shape[0]
        
        if self.num_days < self.total_window:
            raise ValueError(f"Dataset has {self.num_days} days, but needs at least {self.total_window} days to form 1 window.")

    def __len__(self):
        # Total possible sliding windows in the timeline
        return self.num_days - self.total_window + 1

    def __getitem__(self, idx):
        # Grab a 10-day block
        window = self.data[idx : idx + self.total_window]
        
        # Split: First 7 days are X, last 3 days are Y
        x = window[:self.input_window]  # (7, C, 129, 135)
        y = window[self.input_window:]  # (3, C, 129, 135)
        
        x_tensor = torch.from_numpy(x).float()
        
        if self.is_dual_head:
            # Channel 0 = Rain, Channel 1 = Temp
            y_rain = torch.from_numpy(y[:, 0, :, :]).float()
            y_temp = torch.from_numpy(y[:, 1, :, :]).float()
            return x_tensor, (y_rain, y_temp)
        else:
            # Single head: strip the channel dim off the target so it matches Decoder output (3, H, W)
            y_tensor = torch.from_numpy(y[:, 0, :, :]).float()
            return x_tensor, y_tensor


def _get_or_generate_test_data():
    """Helper to fetch real preprocessed data, or spawn synthetic data for pipeline verification."""
    processed_dir = "data/processed"
    os.makedirs(processed_dir, exist_ok=True)
    dummy_path = os.path.join(processed_dir, "test_rainfall_1yr.npy")
    
    if os.path.exists(dummy_path):
        print(f"[+] Loaded existing cached dataset from: {dummy_path}")
        return np.load(dummy_path)
    
    print("[!] No real preprocessed data found in data/processed/.")
    print("[+] Generating 365 days of synthetic monsoon rainfall grids (129x135)...")
    
    # Use Exponential distribution: mostly 0mm days, occasional rare 150mm monsoon downpours
    synthetic_rain = np.random.exponential(scale=4.5, size=(365, 129, 135)).astype(np.float32)
    
    # Zero out 70% of the map to simulate dry land
    dry_mask = np.random.choice([0.0, 1.0], size=(365, 129, 135), p=[0.7, 0.3])
    synthetic_rain = synthetic_rain * dry_mask
    
    np.save(dummy_path, synthetic_rain)
    print(f"[+] Saved synthetic test cache to: {dummy_path}")
    return synthetic_rain


if __name__ == "__main__":
    print("-" * 65)
    print("PYTORCH DATALOADER STRESS-TEST")
    print("-" * 65)
    
    # 1. Get 1 year of daily grids (365, 129, 135)
    raw_stack = _get_or_generate_test_data()
    
    # 2. Instantiate Dataset
    dataset = IMDWeatherDataset(raw_stack, input_window=7, target_window=3, apply_log1p=True)
    print(f"Total historical days loaded: {len(raw_stack)}")
    print(f"Total 10-day training samples generated: {len(dataset)}")
    
    # 3. Pass to PyTorch DataLoader (Simulates a training step)
    batch_size = 4
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    # Grab the very first batch off the assembly line
    batch_x, batch_y = next(iter(loader))
    
    print("\n[BATCH SHAPE VERIFICATION]")
    print(f"Batch Input (X) Shape : {tuple(batch_x.shape)}  <- (Batch, 7 Days, Channels, H, W)")
    print(f"Batch Target (Y) Shape: {tuple(batch_y.shape)}     <- (Batch, 3 Days Forecast, H, W)")
    print(f"Tensor Data Type      : {batch_x.dtype}")
    print(f"Min Val in Batch (log): {batch_x.min():.4f}")
    print(f"Max Val in Batch (log): {batch_x.max():.4f}  (Squeezed safely for Neural Net)")
    
    assert batch_x.shape == (batch_size, 7, 1, 129, 135), "Input shape failed!"
    assert batch_y.shape == (batch_size, 3, 129, 135), "Target shape failed!"
    
    print("-" * 65)
    print("STATUS: DataLoader is successfully feeding correctly-shaped tensors!")
    print("-" * 65)