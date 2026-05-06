"""
model.py — ML on raw scaled data, inverse-scale predictions for display.
"""
import pandas as pd
import numpy as np
import os, joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

MODELS_DIR   = os.path.join(os.path.dirname(__file__), 'models')
MODEL_PATH   = os.path.join(MODELS_DIR, 'rf_model.pkl')
ENCODER_PATH = os.path.join(MODELS_DIR, 'encoders.pkl')


def train_model(raw_df: pd.DataFrame):
    os.makedirs(MODELS_DIR, exist_ok=True)
    df = raw_df.copy().dropna(subset=['Yield'])
    feat_cols = [c for c in ['Crop','Season','State','Area','Annual_Rainfall',
                              'Fertilizer','Pesticide','Crop_Year'] if c in df.columns]
    X = df[feat_cols].fillna(0)
    y = df['Yield']
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    rf_r2  = r2_score(y_te, rf.predict(X_te))

    lr = LinearRegression()
    lr.fit(X_tr, y_tr)
    lr_r2  = r2_score(y_te, lr.predict(X_te))

    print(f"[RF] R2={rf_r2:.4f}  [LR] R2={lr_r2:.4f}")
    best = rf if rf_r2 >= lr_r2 else lr
    enc  = {'feature_cols': feat_cols}
    joblib.dump(best, MODEL_PATH)
    joblib.dump(enc,  ENCODER_PATH)
    print(f"Model saved → {MODEL_PATH}")
    return best, enc


def load_or_train_model(raw_df):
    if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
        try:
            m = joblib.load(MODEL_PATH)
            e = joblib.load(ENCODER_PATH)
            if 'feature_cols' not in e: raise ValueError("stale")
            return m, e
        except Exception as ex:
            print(f"Retraining: {ex}")
            for p in [MODEL_PATH, ENCODER_PATH]:
                if os.path.exists(p): os.remove(p)
    return train_model(raw_df)


def predict_yield(model, enc_data, decoded_df, user_input,
                  CROP_MAP, STATE_MAP, SEASON_MAP,
                  CROP_REV, STATE_REV, SEASON_REV,
                  YIELD_MEAN, YIELD_STD, RAIN_MEAN, RAIN_STD,
                  yield_quality_fn):

    feat_cols = enc_data['feature_cols']

    state_str  = user_input.get('state',   '')
    season_str = user_input.get('season',  '')
    crop_str   = user_input.get('crop',    '')

    state_enc  = STATE_REV.get(state_str,   0)
    season_enc = SEASON_REV.get(season_str, 0)
    crop_enc   = CROP_REV.get(crop_str,     -1)   # -1 = not selected

    rainfall_real = float(user_input.get('rainfall', 1083) or 1083)
    area_real     = float(user_input.get('area',     10000) or 10000)
    crop_year     = int(user_input.get('year', 2020) or 2020)

    # Scale inputs back for model
    rain_scaled = (rainfall_real - RAIN_MEAN) / RAIN_STD
    # For Area: use median scaled (0.0) since we can't know true scale
    area_scaled = 0.0

    row = {
        'Crop':            crop_enc if crop_enc >= 0 else 0,
        'Season':          season_enc,
        'State':           state_enc,
        'Area':            area_scaled,
        'Annual_Rainfall': rain_scaled,
        'Fertilizer':      0.0,
        'Pesticide':       0.0,
        'Crop_Year':       crop_year,
    }
    X = pd.DataFrame([{c: row.get(c, 0) for c in feat_cols}])[feat_cols]
    scaled_pred = float(model.predict(X)[0])

    # Inverse-scale yield
    real_yield = max(0.0, scaled_pred * YIELD_STD + YIELD_MEAN)

    # Quality rating based on scaled prediction vs dataset percentiles
    quality = yield_quality_fn(scaled_pred)

    # Best crops for state+season (decoded, real yield)
    best = get_best_crops(decoded_df, state_str, season_str, top_n=5)

    # If selected crop is provided, also compute its quality vs top crops
    selected_crop_info = None
    if crop_str and crop_str != '' and crop_str in [b['crop'] for b in best]:
        sc_yield = next((b['avg_yield'] for b in best if b['crop'] == crop_str), None)
        if sc_yield is not None:
            # compare against best
            best_yield = best[0]['avg_yield'] if best else sc_yield
            pct = (sc_yield / best_yield * 100) if best_yield > 0 else 0
            selected_crop_info = {'crop': crop_str, 'yield': sc_yield, 'pct_of_best': round(pct, 1)}

    return {
        'predicted_yield':    round(real_yield, 4),
        'predicted_scaled':   round(scaled_pred, 6),
        'unit':               'tons/hectare',
        'quality':            quality,
        'best_crops':         best,
        'selected_crop_info': selected_crop_info,
        'input_summary': {
            'state':    state_str,
            'season':   season_str,
            'crop':     crop_str,
            'rainfall': rainfall_real,
            'area':     area_real,
        }
    }


def get_best_crops(decoded_df, state, season, top_n=5):
    if decoded_df.empty or 'Yield' not in decoded_df.columns:
        return []
    df = decoded_df.copy()
    if state and 'State' in df.columns:
        s = df[df['State'] == state]
        if not s.empty: df = s
    if season and 'Season' in df.columns:
        s = df[df['Season'] == season]
        if not s.empty: df = s
    top = df.groupby('Crop')['Yield'].mean().nlargest(top_n).reset_index()
    return [{'crop': str(r['Crop']), 'avg_yield': round(float(r['Yield']), 4)}
            for _, r in top.iterrows()]
