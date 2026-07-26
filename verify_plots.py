import numpy as np
import matplotlib.pyplot as plt
import os

def verify_and_plot():
    print("Loading normalized tensors...")
    # Load the training data we generated in prepare_tensors.py
    X_train = np.load('data/processed/X_train.npy')
    
    # X_train shape: (Sequences, Time, Channels, Lat, Lon)
    print(f"Loaded Tensor Shape: {X_train.shape}")
    
    # Select the very first sequence, and the first day of that sequence
    sample_seq = 0
    day = 0
    
    # Extract the 2D spatial maps for Rain, Max Temp, and Min Temp
    # Note: Our channel order is usually [Rain, Tmax, Tmin]
    rain = X_train[sample_seq, day, 0, :, :]
    tmax = X_train[sample_seq, day, 1, :, :]
    tmin = X_train[sample_seq, day, 2, :, :]
    
    print("Generating Matplotlib verification plots...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. Plot Rainfall
    im0 = axes[0].imshow(rain, cmap='Blues', origin='lower')
    axes[0].set_title("Normalized Rainfall (0.25° Grid)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].axis('off') # Hide axes for a cleaner map look
    
    # 2. Plot Max Temperature
    im1 = axes[1].imshow(tmax, cmap='hot', origin='lower')
    axes[1].set_title("Normalized Max Temp (Regridded)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].axis('off')
    
    # 3. Plot Min Temperature
    im2 = axes[2].imshow(tmin, cmap='coolwarm', origin='lower')
    axes[2].set_title("Normalized Min Temp (Regridded)")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    axes[2].axis('off')
    
    plt.suptitle("Phase 2 Visual Verification: Fused & Normalized Climate Tensors", fontsize=16)
    plt.tight_layout()
    
    # Save the deliverable
    output_path = 'data/processed/visual_verification.png'
    plt.savefig(output_path, dpi=300)
    print(f"\nSUCCESS: Saved visual verification plot to {output_path}")
    
    # If running in VS Code, this will pop up a window showing the plot
    plt.show()

if __name__ == "__main__":
    verify_and_plot()