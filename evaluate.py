import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, precision_score, f1_score, confusion_matrix

# Add paths to avoid ModuleNotFoundError
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data.dataset import IMDWeatherDataset, _get_or_generate_test_data
from models.convlstm import ConvLSTMModel

def evaluate_model(threshold_mm=2.5):
    """
    Evaluates the model. 
    threshold_mm=2.5 is the standard IMD threshold to define a "Rainy Day".
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Running Evaluation Engine on: {device.type.upper()}")

    # 1. Load Data
    raw_stack = _get_or_generate_test_data()
    dataset = IMDWeatherDataset(raw_stack, input_window=7, target_window=3, is_dual_head=False)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=False)

    # 2. Load Model
    model = ConvLSTMModel(in_channels=1, dual_head=False).to(device)
    checkpoint_path = "models/checkpoints/convlstm_best_model.pth"
    
    if not os.path.exists(checkpoint_path):
        print(f"[!] Error: Could not find trained model at {checkpoint_path}")
        return

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()

    all_preds = []
    all_trues = []

    print(f"[*] Processing {len(dataset)} sequences. This will take a few seconds...")
    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.numpy() # True values
            
            preds = model(x_batch)
            preds = torch.clamp(preds, min=0.0).cpu().numpy() # Predicted values
            
            # Since data is log-scaled, convert back to real millimeters (mm)
            preds_mm = np.expm1(preds)
            y_batch_mm = np.expm1(y_batch)
            
            all_preds.append(preds_mm)
            all_trues.append(y_batch_mm)

    # Flatten the 5D arrays (Batch, Seq, C, H, W) into a flat 1D list of individual pixels
    y_true_flat = np.concatenate(all_trues).flatten()
    y_pred_flat = np.concatenate(all_preds).flatten()

    # --- A. REGRESSION METRICS (Continuous Rain in mm) ---
    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    rmse = np.sqrt(mean_squared_error(y_true_flat, y_pred_flat))

    # --- B. CLASSIFICATION METRICS (Rainy Day vs Dry Day) ---
    # Convert continuous numbers into binary categories: Rain (1) vs Dry (0)
    y_true_bin = (y_true_flat > threshold_mm).astype(int)
    y_pred_bin = (y_pred_flat > threshold_mm).astype(int)

    acc = accuracy_score(y_true_bin, y_pred_bin)
    prec = precision_score(y_true_bin, y_pred_bin, zero_division=0)
    f1 = f1_score(y_true_bin, y_pred_bin, zero_division=0)
    cm = confusion_matrix(y_true_bin, y_pred_bin)

    # --- PRINT RESULTS ---
    print("\n" + "="*50)
    print(" 📊 MODEL EVALUATION METRICS")
    print("="*50)
    print(f"1. REGRESSION (How close was the exact mm prediction?):")
    print(f"   - Mean Absolute Error (MAE): {mae:.2f} mm")
    print(f"   - Root Mean Squared Error (RMSE): {rmse:.2f} mm")
    print(f"\n2. CLASSIFICATION (Did it correctly predict Rain > {threshold_mm} mm?):")
    print(f"   - Accuracy:  {acc:.4f} ({acc*100:.1f}%)")
    print(f"   - Precision: {prec:.4f}")
    print(f"   - F1 Score:  {f1:.4f}")
    
    print("\n3. CONFUSION MATRIX:")
    # Prevent crash if confusion matrix is smaller than 2x2 (e.g. no rain in dataset)
    if cm.shape == (2, 2):
        print(f"   True Negatives (Correct Dry):  {cm[0][0]:,}")
        print(f"   False Positives (False Alarm): {cm[0][1]:,}")
        print(f"   False Negatives (Missed Rain): {cm[1][0]:,}")
        print(f"   True Positives (Correct Rain): {cm[1][1]:,}")
    else:
        print(f"   {cm}")
    print("="*50)

if __name__ == "__main__":
    evaluate_model(threshold_mm=2.5)