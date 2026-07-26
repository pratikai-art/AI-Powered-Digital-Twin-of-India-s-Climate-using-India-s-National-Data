# climate_twin

Project scaffold for IMD binary parsing, preprocessing, and climate twin training.

## Next steps
- Put downloaded IMD `.grd` files under `data/raw/rainfall/`
- Run `python data/parse_imd.py` to verify the parser against one file
- Continue with preprocessing after the first plot is confirmed

## Environment Setup & Verification

This project requires a dedicated virtual environment to manage PyTorch and geospatial dependencies. Do **not** run scripts using the global system Python.

### 1. Initialize Virtual Environment
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate