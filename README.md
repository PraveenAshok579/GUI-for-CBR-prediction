# CBR Screening Tool for Binder-Pozzolan Stabilised Soils

Uncertainty-aware gradient boosting model with normalized conformal prediction intervals
and an applicability-domain check. Preliminary screening aid; not a design tool.
Companion tool of the manuscript JPRT-D-26-00285R2 (International Journal of Pavement
Research and Technology).

## Files
| File | Purpose |
|---|---|
| `cbr_app.py` | Streamlit app (main file) |
| `model_builder.py` | Trains the final GBR, conformal calibration and applicability domain at start-up |
| `CBR Data.xlsx` | Database of 364 CBR tests (add this file) |
| `final_hyperparameters_final_v2.json` | Final hyperparameters (optional; the same values are built in) |
| `requirements.txt` | Python packages |
| `.streamlit/config.toml` | Colour theme |

The model is trained once when the app starts (about 30 s) and then cached.
No saved model file is used, so the app works with any scikit-learn version.

## Run locally
    py -m pip install -r requirements.txt
    py -m streamlit run cbr_app.py
