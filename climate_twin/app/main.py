import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import sys
import os
import importlib.util

try:
    import folium
    from streamlit_folium import st_folium
    import plotly.graph_objects as go
except ImportError:
    st.error("Missing libraries! Run: `pip install folium streamlit-folium plotly`")
    st.stop()

# --- CONFIG & PATHS ---
st.set_page_config(page_title="WeatherWise ISRO", page_icon="⛅", layout="wide", initial_sidebar_state="collapsed")

CLIMATE_TWIN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ISRO_MAIN_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

for d in [CLIMATE_TWIN_DIR, ISRO_MAIN_DIR]:
    if d not in sys.path: sys.path.insert(0, d)

from models.convlstm import ConvLSTMModel
from digital_twin.twin import ReservoirTwin

# --- BULLETPROOF DATASET LOADER ---
dataset_path = os.path.join(CLIMATE_TWIN_DIR, 'data', 'dataset.py')
if not os.path.exists(dataset_path):
    dataset_path = os.path.join(ISRO_MAIN_DIR, 'data', 'dataset.py')

spec = importlib.util.spec_from_file_location("local_dataset", dataset_path)
local_dataset = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local_dataset)

IMDWeatherDataset = local_dataset.IMDWeatherDataset
_get_or_generate_test_data = local_dataset._get_or_generate_test_data

# --- DATA & MODEL LOADER ---
@st.cache_resource
def load_data_and_model():
    raw_stack = _get_or_generate_test_data()
    dataset = IMDWeatherDataset(raw_stack, input_window=7, target_window=3, is_dual_head=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ConvLSTMModel(in_channels=1, dual_head=False).to(device)
    
    chk_path_1 = os.path.join(CLIMATE_TWIN_DIR, "models", "checkpoints", "convlstm_best_model.pth")
    chk_path_2 = os.path.join(ISRO_MAIN_DIR, "models", "checkpoints", "convlstm_best_model.pth")
    checkpoint_path = chk_path_1 if os.path.exists(chk_path_1) else chk_path_2
    
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    model.eval()
    return dataset, model, device

dataset, model, device = load_data_and_model()

# --- CUSTOM CSS (GLASSMORPHISM & PREMIUM UI) ---
st.markdown("""
<style>
    header {visibility: hidden;}
    .block-container {padding-top: 1.5rem; max-width: 95%;}
    .glass-card {
        background: rgba(25, 25, 40, 0.45);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border-radius: 24px;
        padding: 25px;
        border: 1px solid rgba(255, 255, 255, 0.12);
        color: white;
        box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.4);
        margin-bottom: 20px;
    }
    h1, h2, h3, p { font-family: 'Helvetica Neue', sans-serif; font-weight: 300; color: white !important; }
    .huge-temp { font-size: 6.5rem; font-weight: 200; line-height: 1; margin: 0; }
    .weather-desc { font-size: 2.5rem; font-weight: 400; opacity: 0.95; margin-top: 5px; }
    .metric-value { font-size: 1.9rem; font-weight: 500; }
    .metric-label { font-size: 0.85rem; opacity: 0.7; text-transform: uppercase; letter-spacing: 1.5px; }
</style>
""", unsafe_allow_html=True)

# --- MAIN CONTROLS PANEL ---
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
st.markdown("### 🎛️ Simulation Control Desk & What-If Module")
st.caption("Adjust environmental parameters in real-time to observe cascading impacts on weather metrics and radar structures.")

c1, c2, c3, c4 = st.columns(4)
with c1:
    day_idx = st.slider("Historical Timeline Sequence", 0, len(dataset) - 1, len(dataset) - 1)
with c2:
    rain_modifier_pct = st.slider("🚨 Storm Intensity Modifier (%)", -100, 200, 0, step=10)
with c3:
    current_dam_pct = st.slider("🌊 Initial Dam Storage (%)", 40, 100, 75)
with c4:
    soil_wetness = st.slider("🌱 Soil Saturation Base (%)", 0, 100, 60)
st.markdown('</div>', unsafe_allow_html=True)

# --- AI & PHYSICS PROCESSING ---
x_tensor, _ = dataset[day_idx]
model_input = x_tensor.unsqueeze(0).to(device)

with torch.no_grad():
    raw_forecast = model(model_input)
    ai_forecast = torch.clamp(raw_forecast, min=0.0)
    
forecast_numpy = ai_forecast.cpu().numpy()[0]

multiplier = max(0.0, 1.0 + (rain_modifier_pct / 100.0))
forecast_mm = np.expm1(forecast_numpy) * multiplier
modified_forecast_numpy = np.log1p(forecast_mm)

twin = ReservoirTwin(max_capacity_mcm=1500.0)
initial_storage = 1500.0 * (current_dam_pct / 100.0)
sim_results = twin.simulate_catchment_inflow(modified_forecast_numpy, soil_wetness / 100.0, initial_storage)

avg_rain_day1 = np.mean(forecast_mm[0])
base_temp = 29 - (avg_rain_day1 * 0.45) 
wind_speed = 10 + (avg_rain_day1 * 1.8)
cloud_cover = min(100, 25 + (avg_rain_day1 * 6))

if avg_rain_day1 < 1.0:
    weather_state = "Clear Sky"
    bg_img = "https://images.unsplash.com/photo-1534088568595-a066f410bcda?q=80&w=2000"
elif avg_rain_day1 < 10.0:
    weather_state = "Partly Cloudy"
    bg_img = "https://images.unsplash.com/photo-1501630834273-4b5604d2ee31?q=80&w=2000"
elif avg_rain_day1 < 30.0:
    weather_state = "Heavy Monsoon Rain"
    bg_img = "https://images.unsplash.com/photo-1515694346937-94d85e41e6f0?q=80&w=2000"
else:
    weather_state = "Severe Thunderstorms"
    bg_img = "https://images.unsplash.com/photo-1605727216801-e27ce1d0ce3c?q=80&w=2000"

st.markdown(f"""
<style>
    .stApp {{
        background: linear-gradient(rgba(0,0,0,0.45), rgba(0,0,0,0.75)), url('{bg_img}');
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
</style>
""", unsafe_allow_html=True)

# --- DASHBOARD LAYOUT SYSTEM ---
st.markdown(f"""
<div style="margin-bottom: 30px; padding-left: 10px;">
    <div style="font-size: 1.1rem; opacity: 0.75; margin-bottom: 15px; letter-spacing: 0.5px;">📍 Bounding Coordinate Target: Western Ghats Basin, India</div>
    <div style="display: flex; align-items: flex-start; gap: 35px;">
        <div class="huge-temp">{int(base_temp)}°</div>
        <div style="margin-top: 15px;">
            <div class="weather-desc">{weather_state}</div>
            <div style="font-size: 1.1rem; opacity: 0.75; margin-top: 6px;">
                Est. High: {int(base_temp + 3)}° &nbsp;&nbsp;|&nbsp;&nbsp; Est. Low: {int(base_temp - 4)}°
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

col_chart, col_radar = st.columns([2, 1.2])

with col_chart:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 📈 7-Day Precipitation Trend Spline")
    
    days_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    rain_trend_data = [max(0, avg_rain_day1 - idx*2) for idx in range(4, 0, -1)] + [np.mean(forecast_mm[idx]) for idx in range(3)]
    
    plotly_fig = go.Figure()
    plotly_fig.add_trace(go.Scatter(
        x=days_labels, y=rain_trend_data, mode='lines+markers',
        line=dict(shape='spline', color='#00f2fe', width=4, smoothing=1.3),
        marker=dict(size=8, color='white', line=dict(color='#00f2fe', width=1)),
        fill='tozeroy', fillcolor='rgba(0, 242, 254, 0.08)'
    ))
    plotly_fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=10, r=10, t=15, b=10),
        xaxis=dict(showgrid=False, color='rgba(255,255,255,0.7)'),
        yaxis=dict(showgrid=False, visible=False),
        height=260
    )
    st.plotly_chart(plotly_fig, use_container_width=True, config={'displayModeBar': False})
    st.markdown('</div>', unsafe_allow_html=True)

with col_radar:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 🛰️ Live AI Droplet Radar Map")
    
    folium_map = folium.Map(location=[17.5, 73.5], zoom_start=6, tiles="CartoDB dark_matter", zoom_control=False)
    rain_grid = forecast_mm[0]
    
    latitude_axis = np.linspace(20.0, 15.0, rain_grid.shape[0])
    longitude_axis = np.linspace(72.0, 75.0, rain_grid.shape[1])
    
    intensity_threshold = np.percentile(rain_grid, 85)
    
    for row_idx in range(rain_grid.shape[0]):
        for col_idx in range(rain_grid.shape[1]):
            cell_intensity = rain_grid[row_idx, col_idx]
            
            # Draw glowing blue droplets where rain is detected
            if cell_intensity >= intensity_threshold and cell_intensity > 0.1:
                # FIX: Convert numpy float32 to standard Python float for JSON serialization
                computed_radius = float(max(2, min(12, cell_intensity * 3)))
                
                folium.CircleMarker(
                    location=[float(latitude_axis[row_idx]), float(longitude_axis[col_idx])],
                    radius=computed_radius,
                    color="#00f2fe",
                    fill=True,
                    fill_color="#4facfe",
                    fill_opacity=0.75,
                    weight=1,
                    tooltip=f"AI Forecast: {cell_intensity:.1f} mm"
                ).add_to(folium_map)
                
    st_folium(folium_map, height=260, use_container_width=True, returned_objects=[])
    st.markdown('</div>', unsafe_allow_html=True)

colA, colB, colC, colD = st.columns(4)

system_metrics = [
    ("🌪️ WIND VELOCITY", f"{int(wind_speed)} km/h", colA),
    ("☁️ ATMOSPHERIC CLOUDING", f"{int(cloud_cover)}%", colB),
    ("☔ TOTAL RUNOFF VOLUME", f"{sim_results[0]['rain_vol_mcm']} MCM", colC),
    ("🌊 RESERVOIR CAPACITY", f"{sim_results[0]['capacity_pct']}%", colD)
]

for metric_title, value_text, column_slot in system_metrics:
    with column_slot:
        alert_condition = "#ff4b4b" if ("RESERVOIR" in metric_title and sim_results[0]['spillway_active']) else "white"
        st.markdown(f"""
        <div class="glass-card" style="text-align: center; padding: 22px; margin-bottom: 0px;">
            <div class="metric-label">{metric_title}</div>
            <div class="metric-value" style="color: {alert_condition}; margin-top: 10px;">{value_text}</div>
        </div>
        """, unsafe_allow_html=True)

if sim_results[0]['spillway_active']:
    st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)
    st.error("⚠️ **CRITICAL AUTOMATED ALERT:** Storage exceeds safety baseline (95%). Emergency containment spillways successfully engaged to shed volume.")