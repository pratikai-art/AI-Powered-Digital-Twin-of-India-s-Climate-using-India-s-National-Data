import numpy as np

class ReservoirTwin:
    """
    Digital Twin physics layer calculating surface runoff and dam capacity.
    Based on a simplified Soil Conservation Service Curve Number (SCS-CN) logic.
    """
    def __init__(self, max_capacity_mcm=1500.0, grid_cell_area_sqkm=625.0):
        # MCM = Million Cubic Meters (standard dam measurement)
        # Koyna Dam max capacity is roughly ~2,797 MCM, we'll use 1500 for our 32x32 PoC.
        self.max_capacity_mcm = max_capacity_mcm
        self.grid_cell_area = grid_cell_area_sqkm

    def simulate_catchment_inflow(self, rain_forecast_3d, soil_saturation_pct, current_storage_mcm):
        """
        Takes the 3-day rainfall prediction tensor and calculates water accumulation.
        rain_forecast_3d: numpy array of shape (3, H, W) in millimeters
        soil_saturation_pct: float 0.0 to 1.0 (1.0 means ground is totally waterlogged)
        """
        # 1. Convert log-scaled tensor rain back to actual Millimeters!
        # Neural net output was log(1 + rain), so we do (exp(rain) - 1)
        rain_mm = np.expm1(rain_forecast_3d)
        
        # We only care about rain that actually hits our 32x32 PoC bounding box.
        # Get the AVERAGE rainfall depth across the entire spatial grid for each day.
        daily_basin_rain_mm = np.mean(rain_mm, axis=(1, 2))  # Shape: (3,)

        daily_results = []
        storage = current_storage_mcm
        
        for day, rain_mm in enumerate(daily_basin_rain_mm):
            # 2. Physics: Soil Absorption vs Runoff
            # If soil is dry (0%), it absorbs 80% of rain. If wet (100%), it absorbs 0%.
            runoff_coefficient = 0.2 + (0.8 * soil_saturation_pct)
            
            # 3. Volume Math: (Rain in meters) * (Area in sq meters) * Runoff Coefficient
            # 1 mm of rain over 1 sq km = 1,000 cubic meters.
            rain_meters = rain_mm / 1000.0
            basin_area_sqm = self.grid_cell_area * (rain_forecast_3d.shape[1] * rain_forecast_3d.shape[2]) * 1e6
            
            total_runoff_cubic_meters = rain_meters * basin_area_sqm * runoff_coefficient
            runoff_mcm = total_runoff_cubic_meters / 1e6  # Convert to Millions

            # 4. Dam Mechanics: Base environmental discharge (letting a little water out)
            base_discharge_mcm = 5.0
            
            # Calculate new storage
            storage = storage + runoff_mcm - base_discharge_mcm
            
            # Check for Flood Spillway Trigger (>95% capacity)
            spillway_active = False
            spilled_mcm = 0.0
            if storage > (self.max_capacity_mcm * 0.95):
                spillway_active = True
                spilled_mcm = storage - (self.max_capacity_mcm * 0.95)
                storage = self.max_capacity_mcm * 0.95 # Cap it at 95% because gates are open!

            daily_results.append({
                "day": day + 1,
                "rain_vol_mcm": round(runoff_mcm, 2),
                "storage_mcm": round(storage, 2),
                "capacity_pct": round((storage / self.max_capacity_mcm) * 100, 1),
                "spillway_active": spillway_active,
                "flood_risk": "CRITICAL" if spillway_active else "WARNING" if storage > (self.max_capacity_mcm * 0.85) else "SAFE"
            })
            
            # Ground gets wetter each day it rains
            soil_saturation_pct = min(1.0, soil_saturation_pct + (runoff_mcm * 0.001))

        return daily_results
