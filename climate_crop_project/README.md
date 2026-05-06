# 🌾 Climate Change Impact on Crop Patterns
### Final Year Project | ML + Flask + Chart.js

---

## 📁 Project Structure

```
climate_crop_project/
├── data/                          ← 📂 APNI CSV FILES YAHAN DAALO
│   ├── crop_data.csv
│   ├── crop_yield_preprocessed.csv
│   ├── Kerala.csv
│   ├── Punjab.csv
│   ├── Haryana.csv
│   └── ... (any state CSV)
├── static/
│   ├── css/main.css
│   └── js/
│       ├── main.js
│       ├── dashboard.js
│       ├── analysis.js
│       ├── climate.js
│       └── prediction.js
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   ├── analysis.html
│   ├── climate.html
│   └── prediction.html
├── models/                        ← Model yahan save hoga (auto-created)
├── app.py                         ← Flask backend
├── model.py                       ← ML code
├── requirements.txt
└── README.md
```

---

## ⚡ Steps to Run

### Step 1 – CSV files daalo
`data/` folder mein ye files daalo:
- `crop_data.csv`
- `crop_yield_preprocessed.csv`
- State-wise climate CSVs (e.g. `Kerala.csv`, `Punjab.csv`)

### Step 2 – Python environment setup
```bash
# Virtual environment banao (recommended)
python -m venv venv

# Activate karo
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### Step 3 – Dependencies install karo
```bash
pip install -r requirements.txt
```

### Step 4 – Server run karo
```bash
python app.py
```

### Step 5 – Browser mein kholo
```
http://localhost:5000
```

---

## 📊 Pages

| Page | URL | Description |
|------|-----|-------------|
| Home | `/` | Landing page with overview |
| Dashboard | `/dashboard` | Filtered charts & summary cards |
| Analysis | `/analysis` | Best crops, seasonal & rainfall analysis |
| Climate Trends | `/climate` | State-wise temperature/rainfall/humidity |
| ML Prediction | `/prediction` | Yield prediction + crop suggestion |

---

## 🧠 ML Model

- **Algorithm**: Random Forest Regressor (auto-trains on first run)
- **Features**: Crop, Season, State, Area, Annual_Rainfall, Fertilizer, Pesticide, Crop_Year
- **Target**: Yield (tons/hectare)
- **Saved at**: `models/rf_model.pkl`

Model pehli baar automatically train hoga jab aap `/prediction` page use karein.

---

## ⚠️ Important Notes

- CSV column names exactly match honei chahiye (case-sensitive)
- Climate CSV files mein `Year`, `Temperature`, `Rainfall`, `Humidity` columns hone chahiye
- File name hi State name ban jaata hai (e.g. `Kerala.csv` → State = "Kerala")

---

## 🛠️ Tech Stack

- **Backend**: Python, Flask
- **ML**: scikit-learn, pandas, numpy, joblib
- **Frontend**: HTML5, CSS3, JavaScript (ES6)
- **Charts**: Chart.js
- **Fonts**: Syne + DM Sans
