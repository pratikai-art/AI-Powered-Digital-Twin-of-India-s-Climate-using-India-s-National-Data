import torch
import torch.nn as nn

class ConvLSTMCell(nn.Module):
    """
    A single ConvLSTM Cell that computes 4 gates (input, forget, cell, output)
    using Conv2D on concatenated (input + hidden state).
    """
    def __init__(self, in_channels, hidden_channels, kernel_size, padding):
        super(ConvLSTMCell, self).__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        
        # 4 gates * hidden_channels
        self.conv = nn.Conv2d(
            in_channels=in_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True
        )

    def forward(self, input_tensor, cur_state):
        h_cur, c_cur = cur_state
        
        # Concatenate along channel axis: (batch, in_channels + hidden_channels, H, W)
        combined = torch.cat([input_tensor, h_cur], dim=1)
        
        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_channels, dim=1)
        
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        
        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next

    def init_hidden(self, batch_size, image_size, device):
        height, width = image_size
        return (
            torch.zeros(batch_size, self.hidden_channels, height, width, device=device),
            torch.zeros(batch_size, self.hidden_channels, height, width, device=device)
        )


class ConvLSTMModel(nn.Module):
    """
    3-Layer ConvLSTM Network with Skip Connections, Regularization, and Multitask Heads.
    """
    def __init__(self, in_channels=1, hidden_channels=[64, 64, 64], kernel_size=3, dual_head=False):
        super(ConvLSTMModel, self).__init__()
        self.hidden_channels = hidden_channels
        self.dual_head = dual_head
        padding = kernel_size // 2
        
        # --- Encoder Layers ---
        self.cell1 = ConvLSTMCell(in_channels, hidden_channels[0], kernel_size, padding)
        
        self.bn1 = nn.BatchNorm2d(hidden_channels[0])
        self.drop1 = nn.Dropout2d(p=0.2)
        
        self.cell2 = ConvLSTMCell(hidden_channels[0], hidden_channels[1], kernel_size, padding)
        
        self.bn2 = nn.BatchNorm2d(hidden_channels[1])
        self.drop2 = nn.Dropout2d(p=0.2)
        
        # Layer 3 receives (hidden_2 + hidden_1) via skip connection
        self.cell3 = ConvLSTMCell(hidden_channels[1] + hidden_channels[0], hidden_channels[2], kernel_size, padding)
        
        self.bn3 = nn.BatchNorm2d(hidden_channels[2])
        self.drop3 = nn.Dropout2d(p=0.2)
        
        # --- Decoder Heads ---
        # Outputs 3 channels representing a 3-day forecast
        self.rain_head = nn.Conv2d(hidden_channels[2], out_channels=3, kernel_size=1)
        
        if self.dual_head:
            self.temp_head = nn.Conv2d(hidden_channels[2], out_channels=3, kernel_size=1)

    def forward(self, x):
        """
        x shape: (batch_size, seq_len, channels, height, width)
        """
        b, seq_len, _, h, w = x.size()
        device = x.device
        
        # Initialize internal states for all 3 layers
        h1, c1 = self.cell1.init_hidden(b, (h, w), device)
        h2, c2 = self.cell2.init_hidden(b, (h, w), device)
        h3, c3 = self.cell3.init_hidden(b, (h, w), device)
        
        # Process sequence step-by-step
        for t in range(seq_len):
            x_t = x[:, t, :, :, :]
            
            # Layer 1
            h1, c1 = self.cell1(x_t, (h1, c1))
            out1 = self.drop1(self.bn1(h1))
            
            # Layer 2
            h2, c2 = self.cell2(out1, (h2, c2))
            out2 = self.drop2(self.bn2(h2))
            
            # Layer 3 (with Skip Connection from Layer 1)
            skip_input = torch.cat([out2, out1], dim=1)
            h3, c3 = self.cell3(skip_input, (h3, c3))
            out3 = self.drop3(self.bn3(h3))
            
        # Decode the final timestep hidden state
        rain_pred = self.rain_head(out3)
        
        if self.dual_head:
            temp_pred = self.temp_head(out3)
            return rain_pred, temp_pred
            
        return rain_pred


def verify_shapes_and_summary():
    """
    Executes a dummy forward pass and prints parameter counts/shapes.
    """
    print("-" * 65)
    print("CONVLSTM MODEL SUMMARY & SHAPE VERIFICATION")
    print("-" * 65)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Grid specs matching IMD Pune rainfall dataset (129 lat, 135 lon)
    batch_size = 2
    seq_len = 7      # e.g., using 7 past days to predict next 3 days
    in_channels = 1
    h, w = 129, 135
    
    # Test Single Head (Rainfall Only)
    model_single = ConvLSTMModel(in_channels=1, dual_head=False).to(device)
    dummy_x = torch.randn(batch_size, seq_len, in_channels, h, w, device=device)
    
    out_single = model_single(dummy_x)
    params_single = sum(p.numel() for p in model_single.parameters() if p.requires_grad)
    
    print(f"Input Tensor Shape:       {tuple(dummy_x.shape)} (Batch, Seq, C, H, W)")
    print(f"Single-Head Output Shape: {tuple(out_single.shape)} (Batch, 3-Day Forecast, H, W)")
    print(f"Single-Head Parameters:   {params_single:,} (~{params_single/1e6:.2f}M)")
    
    assert out_single.shape == (batch_size, 3, h, w), "Shape mismatch in Single Head!"
    
    print("-" * 65)
    
    # Test Dual Head (Multitask: Rain + Temp)
    model_dual = ConvLSTMModel(in_channels=2, dual_head=True).to(device)
    dummy_x_dual = torch.randn(batch_size, seq_len, 2, h, w, device=device)
    
    out_rain, out_temp = model_dual(dummy_x_dual)
    params_dual = sum(p.numel() for p in model_dual.parameters() if p.requires_grad)
    
    print(f"Dual-Head Input Shape:    {tuple(dummy_x_dual.shape)}")
    print(f"Rainfall Head Out Shape:  {tuple(out_rain.shape)}")
    print(f"Temperature Head Out:     {tuple(out_temp.shape)}")
    print(f"Dual-Head Parameters:     {params_dual:,} (~{params_dual/1e6:.2f}M)")
    
    assert out_rain.shape == (batch_size, 3, h, w), "Shape mismatch in Dual Head (Rain)!"
    assert out_temp.shape == (batch_size, 3, h, w), "Shape mismatch in Dual Head (Temp)!"
    
    print("-" * 65)
    print("STATUS: All forward pass shapes verified successfully!")
    print("-" * 65)


if __name__ == "__main__":
    verify_shapes_and_summary()