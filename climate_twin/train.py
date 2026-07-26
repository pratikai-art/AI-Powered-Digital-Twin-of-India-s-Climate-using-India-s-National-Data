import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sys

# Ensure Python can find your custom 'data' and 'models' folders
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from data.dataset import IMDWeatherDataset, _get_or_generate_test_data
from models.convlstm import ConvLSTMModel

def train_model(epochs=25, batch_size=8, lr=1e-3, dual_head=False):
    # 1. Hardware Check - Using your RTX 4050
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[+] Initializing Training Engine on device: {device.type.upper()}")
    if device.type == 'cuda':
        print(f"[+] GPU Detected: {torch.cuda.get_device_name(0)}")

    # 2. Prepare Data Pipeline
    raw_stack = _get_or_generate_test_data()
    dataset = IMDWeatherDataset(raw_stack, input_window=7, target_window=3, is_dual_head=dual_head)
    
    # Batch size 8 is a sweet spot for 6GB VRAM on a 32x32 grid
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    # 3. Instantiate Model
    in_channels = 2 if dual_head else 1
    model = ConvLSTMModel(in_channels=in_channels, dual_head=dual_head).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Composite Loss
    criterion_mse = nn.MSELoss()
    criterion_mae = nn.L1Loss()

    print(f"[+] Model loaded. Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print("-" * 65)

    os.makedirs("models/checkpoints", exist_ok=True)
    start_time = time.time()
    
    # Track the lowest loss to save the best model
    best_loss = float('inf')
    best_model_path = "models/checkpoints/convlstm_best_model.pth"

    for epoch in range(1, epochs + 1):
        # Print that the epoch has started
        print(f"\n[>>>] Starting Epoch {epoch}/{epochs} ...")
        
        model.train()
        epoch_loss = 0.0

        for step, (x_batch, y_batch) in enumerate(dataloader, 1):
            x_batch = x_batch.to(device)
            optimizer.zero_grad()

            if dual_head:
                y_rain, y_temp = y_batch[0].to(device), y_batch[1].to(device)
                pred_rain, pred_temp = model(x_batch)
                loss_rain = criterion_mse(pred_rain, y_rain) + 0.5 * criterion_mae(pred_rain, y_rain)
                loss_temp = criterion_mse(pred_temp, y_temp) + 0.5 * criterion_mae(pred_temp, y_temp)
                loss = loss_rain + loss_temp
            else:
                y_batch = y_batch.to(device)
                preds = model(x_batch)
                loss = criterion_mse(preds, y_batch) + 0.5 * criterion_mae(preds, y_batch)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        
        # UI Printout upon epoch completion
        print_str = f"[*] Epoch [{epoch:02d}/{epochs:02d}] Completed | Average Loss: {avg_loss:.4f}"
        
        # Save mechanism: Only save if it's the best performing epoch so far
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), best_model_path)
            print_str += "  <-- 🌟 New Best Model Saved!"
            
        print(print_str)

    total_time = (time.time() - start_time) / 60
    print("-" * 65)
    print(f"[!] Training complete in {total_time:.2f} minutes.")
    print(f"[+] Best checkpoint secured at: {best_model_path}")

if __name__ == "__main__":
    # Fire the 25-epoch training loop
    train_model(epochs=25, batch_size=8, lr=0.001, dual_head=False)