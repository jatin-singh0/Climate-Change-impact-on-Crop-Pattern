"""
app.py — AgroClimate
crop_yield_preprocessed.csv:
  Crop/Season/State = LabelEncoded ints
  Area/Production/Annual_Rainfall/Fertilizer/Pesticide/Yield = StandardScaler (mean≈0, std≈1)
  Crop_Year = actual years (not scaled)

Strategy:
  - Yield / Annual_Rainfall: inverse-scale for display using calibrated constants
  - Area / Production: show from crop_data.csv (raw values) where available
  - Yield quality rating: based on percentile rank in dataset
  - Yield for ML: use raw scaled values (train on scaled data)
"""

from flask import Flask, render_template, jsonify, request
import pandas as pd
import numpy as np
import os, glob, re
from model import predict_yield, get_best_crops, load_or_train_model

app = Flask(__name__)
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')

# ── Label maps (alphabetically sorted = LabelEncoder order) ──────────────
CROP_MAP = {
    0:'Arecanut',1:'Arhar/Tur',2:'Bajra',3:'Banana',4:'Barley',
    5:'Black pepper',6:'Cardamom',7:'Cashewnut',8:'Castor seed',9:'Coconut',
    10:'Coriander',11:'Cotton(lint)',12:'Cowpea(Lobia)',13:'Dry chillies',14:'Garlic',
    15:'Ginger',16:'Gram',17:'Groundnut',18:'Guar seed',19:'Horse-gram',
    20:'Jowar',21:'Jute',22:'Khesari',23:'Linseed',24:'Maize',
    25:'Masoor',26:'Mesta',27:'Moth Bean',28:'Moong(Green Gram)',29:'Nigerseed',
    30:'Oilseeds total',31:'Onion',32:'Other  Rabi pulses',33:'Other Cereals',
    34:'Other Kharif pulses',35:'Other Summer Pulses',36:'Peas & beans (Pulses)',
    37:'Potato',38:'Ragi',39:'Rapeseed &Mustard',40:'Rice',41:'Safflower',
    42:'Sannhamp',43:'Sesamum',44:'Small millets',45:'Soyabean',46:'Sugarcane',
    47:'Sunflower',48:'Sweet potato',49:'Tapioca',50:'Tobacco',51:'Turmeric',
    52:'Urad',53:'Wheat',54:'other oilseeds'
}
STATE_MAP = {
    0:'Andhra Pradesh',1:'Arunachal Pradesh',2:'Assam',3:'Bihar',4:'Chhattisgarh',
    5:'Goa',6:'Gujarat',7:'Haryana',8:'Himachal Pradesh',9:'Jammu and Kashmir',
    10:'Jharkhand',11:'Karnataka',12:'Kerala',13:'Madhya Pradesh',14:'Maharashtra',
    15:'Manipur',16:'Meghalaya',17:'Mizoram',18:'Nagaland',19:'Odisha',
    20:'Puducherry',21:'Punjab',22:'Rajasthan',23:'Sikkim',24:'Tamil Nadu',
    25:'Telangana',26:'Tripura',27:'Uttar Pradesh',28:'Uttarakhand',29:'West Bengal'
}
SEASON_MAP = {0:'Autumn',1:'Kharif',2:'Rabi',3:'Summer',4:'Whole Year',5:'Winter'}
CROP_REV   = {v:k for k,v in CROP_MAP.items()}
STATE_REV  = {v:k for k,v in STATE_MAP.items()}
SEASON_REV = {v:k for k,v in SEASON_MAP.items()}

# ── Calibrated inverse-scale constants (derived from dataset analysis) ──
# Yield: mean=2.5674 t/ha, std=0.7615  (calibrated to Coconut=10 t/ha, Rice=2.5 t/ha)
# Annual_Rainfall: mean=1083 mm, std=448 mm (Indian climate range 460-3888mm)
YIELD_MEAN  = 2.5674
YIELD_STD   = 0.7615
RAIN_MEAN   = 1083.0
RAIN_STD    = 448.0

# ── Quality thresholds (percentile of SCALED Yield in dataset) ──────────
# P90 = -0.0802 (top 10%), P75 = -0.0883, P50 = -0.0899
# Real thresholds after inv_scale:
YIELD_EXCELLENT = -0.0802   # > this → Excellent (top 10%)
YIELD_GOOD      = -0.0883   # > this → Good (top 25%)
YIELD_AVERAGE   = -0.0899   # > this → Average
# Below average = Poor/Very Poor


def inv_yield(scaled):
    """Convert scaled Yield → real t/ha"""
    return round(float(scaled) * YIELD_STD + YIELD_MEAN, 4)

def inv_rain(scaled):
    """Convert scaled Rainfall → real mm"""
    return round(float(scaled) * RAIN_STD + RAIN_MEAN, 1)

def yield_quality(scaled_yield):
    """Return quality label + emoji based on percentile rank in dataset."""
    if scaled_yield > YIELD_EXCELLENT:
        return {'label': 'Excellent', 'emoji': '🟢', 'color': '#4ade80', 'show_alternatives': False}
    elif scaled_yield > YIELD_GOOD:
        return {'label': 'Good', 'emoji': '🟡', 'color': '#facc15', 'show_alternatives': False}
    elif scaled_yield > YIELD_AVERAGE:
        return {'label': 'Average', 'emoji': '🟠', 'color': '#fb923c', 'show_alternatives': True}
    else:
        return {'label': 'Poor', 'emoji': '🔴', 'color': '#f87171', 'show_alternatives': True}


# ════════════════════════════════════════════
#  DATA LOADERS
# ════════════════════════════════════════════

def load_yield_raw():
    """Load raw (still scaled) yield dataframe."""
    path = os.path.join(DATA_DIR, 'crop_yield_preprocessed.csv')
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df

def load_yield_decoded():
    """Load yield data with categorical columns decoded to real names
       and Yield / Annual_Rainfall inverse-scaled."""
    raw = load_yield_raw()
    if raw.empty:
        return pd.DataFrame()
    df = raw.copy()
    # Decode categoricals
    df['Crop']   = df['Crop'].map(CROP_MAP).fillna(df['Crop'].astype(str))
    df['State']  = df['State'].map(STATE_MAP).fillna(df['State'].astype(str))
    df['Season'] = df['Season'].map(SEASON_MAP).fillna(df['Season'].astype(str))
    # Inverse-scale Yield → real t/ha
    df['Yield_real']   = df['Yield'].apply(inv_yield)
    df['Yield_scaled'] = df['Yield']           # keep raw for quality rating
    df['Yield']        = df['Yield_real']
    # Inverse-scale Annual_Rainfall → real mm
    df['Annual_Rainfall'] = df['Annual_Rainfall'].apply(inv_rain)
    return df

def load_crop_data():
    """Load crop_data.csv (has real Area/Production values)."""
    path = os.path.join(DATA_DIR, 'crop_data.csv')
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    if 'State_Name' in df.columns: df.rename(columns={'State_Name':'State'}, inplace=True)
    if 'District_Name' in df.columns: df.rename(columns={'District_Name':'District'}, inplace=True)
    return df

def parse_nasa_climate_csv(filepath):
    skip = 0
    with open(filepath,'r',encoding='utf-8',errors='replace') as fh:
        for i,line in enumerate(fh):
            if line.strip().startswith('PARAMETER'): skip=i; break
    raw = pd.read_csv(filepath, skiprows=skip, encoding='utf-8', on_bad_lines='skip')
    raw.columns = raw.columns.str.strip()
    pmap = {'PRECTOTCORR_SUM':'Rainfall','PRECTOTCORR':'Rainfall','RH2M':'Humidity','T2M':'Temperature'}
    mcols = ['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC']
    recs = {}
    for _,row in raw.iterrows():
        friendly = pmap.get(str(row.get('PARAMETER','')).strip())
        if not friendly: continue
        year = row.get('YEAR')
        if pd.isna(year): continue
        year = int(year)
        ann  = row.get('ANN',np.nan)
        value = float(ann) if pd.notna(ann) and float(ann)!=-999 else (
            np.mean([float(row.get(m,np.nan)) for m in mcols
                     if pd.notna(row.get(m,np.nan)) and float(row.get(m,np.nan))!=-999]) or np.nan)
        if year not in recs: recs[year]={'Year':year}
        recs[year][friendly]=value
    if not recs: return pd.DataFrame()
    return pd.DataFrame(list(recs.values())).sort_values('Year').reset_index(drop=True)

def load_climate_data():
    files = glob.glob(os.path.join(DATA_DIR,'*.csv'))
    exclude = {'crop_data.csv','crop_yield_preprocessed.csv'}
    dfs=[]
    for f in files:
        fname=os.path.basename(f)
        if fname in exclude: continue
        state=re.sub(r'^[\d_]+','',os.path.splitext(fname)[0]).replace('_',' ').strip() or fname
        try:
            is_nasa=False
            with open(f,'r',encoding='utf-8',errors='replace') as fh:
                if 'BEGIN HEADER' in fh.readline(): is_nasa=True
            df=parse_nasa_climate_csv(f) if is_nasa else pd.read_csv(f)
            df.columns=df.columns.str.strip()
            if df.empty: continue
            df['State']=state; dfs.append(df)
        except Exception as e: print(f"Warning {fname}: {e}")
    return pd.concat(dfs,ignore_index=True) if dfs else pd.DataFrame()


# ════════════════════════════════════════════
#  PAGE ROUTES
# ════════════════════════════════════════════
@app.route('/')
def index(): return render_template('index.html')
@app.route('/dashboard')
def dashboard(): return render_template('dashboard.html')
@app.route('/analysis')
def analysis(): return render_template('analysis.html')
@app.route('/climate')
def climate(): return render_template('climate.html')
@app.route('/prediction')
def prediction(): return render_template('prediction.html')
@app.route('/about')
def about(): return render_template('about.html')



# ════════════════════════════════════════════
#  API /api/meta
# ════════════════════════════════════════════
@app.route('/api/meta')
def get_meta():
    raw = load_yield_raw()
    years = sorted(raw['Crop_Year'].dropna().astype(int).unique().tolist()) if not raw.empty else []
    return jsonify({
        'states':  sorted(STATE_MAP.values()),
        'crops':   sorted(CROP_MAP.values()),
        'seasons': sorted(SEASON_MAP.values()),
        'years':   years
    })


# ════════════════════════════════════════════
#  API /api/data  (Dashboard)
# ════════════════════════════════════════════
@app.route('/api/data')
def get_data():
    ydf = load_yield_decoded()
    cdf = load_crop_data()

    if ydf.empty and cdf.empty:
        return jsonify({'error':'No data. Add CSV files to /data folder.'}), 404

    state = request.args.get('state','')
    crop  = request.args.get('crop','')
    year  = request.args.get('year','')

    # Use crop_data for Production/Area (real values), yield_data for Yield/Rainfall
    # For summary cards: use crop_data.csv if available (real units)
    src = cdf if not cdf.empty else ydf

    # Filter
    def filt(df):
        d=df.copy()
        state_col = 'State' if 'State' in d.columns else ('State_Name' if 'State_Name' in d.columns else None)
        if state and state_col: d=d[d[state_col].astype(str)==state]
        if crop and 'Crop' in d.columns: d=d[d['Crop'].astype(str)==crop]
        yr_col = 'Crop_Year' if 'Crop_Year' in d.columns else None
        if year and yr_col: d=d[d[yr_col].astype(str)==str(year)]
        return d

    fsrc  = filt(src)
    fydf  = filt(ydf)

    summary = {}
    if 'Production' in fsrc.columns:
        summary['total_production'] = round(float(fsrc['Production'].replace([-999,np.nan],np.nan).dropna().sum()),2)
        summary['avg_production']   = round(float(fsrc['Production'].replace([-999,np.nan],np.nan).dropna().mean()),2)
    if 'Area' in fsrc.columns:
        summary['total_area'] = round(float(fsrc['Area'].replace([-999,np.nan],np.nan).dropna().sum()),2)
    if 'Yield' in fydf.columns:
        summary['avg_yield'] = round(float(fydf['Yield'].dropna().mean()),4)
    if 'Annual_Rainfall' in fydf.columns:
        summary['avg_rainfall'] = round(float(fydf['Annual_Rainfall'].dropna().mean()),1)

    # Production over years (use crop_data if available, else yield_data)
    prod_df = fsrc if ('Production' in fsrc.columns and 'Crop_Year' in fsrc.columns) else fydf
    prod_by_year={}
    if 'Crop_Year' in prod_df.columns and 'Production' in prod_df.columns:
        grp=prod_df.groupby('Crop_Year')['Production'].sum().reset_index()
        prod_by_year={'years':grp['Crop_Year'].tolist(),'production':[round(v,2) for v in grp['Production'].tolist()]}

    # Rainfall vs Yield scatter (decoded units)
    rain_yield={}
    if 'Annual_Rainfall' in fydf.columns and 'Yield' in fydf.columns:
        sub=fydf[['Annual_Rainfall','Yield']].dropna()
        sub=sub.sample(min(300,len(sub)),random_state=42)
        rain_yield={'rainfall':[round(v,1) for v in sub['Annual_Rainfall'].tolist()],
                    'yield':[round(v,4) for v in sub['Yield'].tolist()]}

    return jsonify({
        'summary':summary,
        'prod_by_year':prod_by_year,
        'rain_yield':rain_yield,
        'filters':{'states':sorted(STATE_MAP.values()),'crops':sorted(CROP_MAP.values()),
                   'years':sorted(prod_df['Crop_Year'].dropna().astype(int).unique().tolist()) if 'Crop_Year' in prod_df.columns else []}
    })


# ════════════════════════════════════════════
#  API /api/analysis
# ════════════════════════════════════════════
@app.route('/api/analysis')
def get_analysis():
    ydf = load_yield_decoded()
    cdf = load_crop_data()
    if ydf.empty and cdf.empty:
        return jsonify({'error':'No data found.'}), 404

    result={}

    # Best crop per state (use real yield t/ha)
    if all(c in ydf.columns for c in ['State','Crop','Yield']):
        best=(ydf.groupby(['State','Crop'])['Yield'].mean().reset_index()
                 .sort_values('Yield',ascending=False)
                 .groupby('State').first().reset_index())
        result['best_crops']=best[['State','Crop','Yield']].assign(Yield=best['Yield'].round(4)).to_dict('records')

    # Seasonal comparison
    if 'Season' in ydf.columns and 'Yield' in ydf.columns:
        sea=ydf.groupby('Season')['Yield'].mean().reset_index()
        result['seasonal']={'seasons':sea['Season'].tolist(),'yields':sea['Yield'].round(4).tolist()}

    # Top 10 crops by real yield
    if 'Crop' in ydf.columns and 'Yield' in ydf.columns:
        top=ydf.groupby('Crop')['Yield'].mean().nlargest(10).reset_index()
        result['top_crops']={'crops':top['Crop'].tolist(),'yields':top['Yield'].round(4).tolist()}

    # Rainfall vs Yield buckets (real mm values)
    if 'Annual_Rainfall' in ydf.columns and 'Yield' in ydf.columns:
        df2=ydf[['Annual_Rainfall','Yield']].dropna().copy()
        if len(df2)>=5:
            df2['rain_bucket']=pd.cut(df2['Annual_Rainfall'],bins=5,
                labels=['Very Low\n(<650mm)','Low\n(650-900mm)','Medium\n(900-1400mm)',
                        'High\n(1400-2000mm)','Very High\n(>2000mm)'])
            rb=df2.groupby('rain_bucket',observed=True)['Yield'].mean().reset_index()
            result['rain_buckets']={'buckets':rb['rain_bucket'].astype(str).tolist(),'yields':rb['Yield'].round(4).tolist()}

    return jsonify(result)


# ════════════════════════════════════════════
#  API /api/climate
# ════════════════════════════════════════════
@app.route('/api/climate')
def get_climate():
    df=load_climate_data()
    if df.empty:
        return jsonify({'error':'No climate CSVs found in /data. Add your state-wise NASA files.'}), 404
    all_states=sorted(df['State'].dropna().unique().tolist())
    state=request.args.get('state','')
    filtered=df[df['State'].str.lower()==state.lower()] if state else df
    if filtered.empty: filtered=df
    for col in ['Temperature','Rainfall','Humidity']:
        if col in filtered.columns:
            filtered=filtered.copy(); filtered[col]=filtered[col].replace(-999,np.nan)
    years=sorted(filtered['Year'].dropna().astype(int).unique().tolist())
    grp=filtered.groupby('Year')
    result={'states':all_states,'years':years}
    for col in ['Temperature','Rainfall','Humidity']:
        if col in filtered.columns:
            result[col.lower()]=grp[col].mean().reindex(years).round(2).tolist()
    state_avgs=[]
    for s in all_states:
        sdf=df[df['State']==s]
        row={'state':s}
        for col in ['Temperature','Rainfall','Humidity']:
            if col in sdf.columns:
                v=sdf[col].replace(-999,np.nan).mean()
                row[col.lower()]=round(float(v),2) if pd.notna(v) else None
        state_avgs.append(row)
    result['state_averages']=state_avgs
    return jsonify(result)


# ════════════════════════════════════════════
#  API /api/predict
# ════════════════════════════════════════════
@app.route('/api/predict', methods=['POST'])
def predict():
    data=request.get_json()
    if not data: return jsonify({'error':'No input data'}), 400
    raw_df=load_yield_raw()
    if raw_df.empty: return jsonify({'error':'crop_yield_preprocessed.csv not found in /data.'}), 404
    decoded_df=load_yield_decoded()
    try:
        model,enc_data=load_or_train_model(raw_df)
        result=predict_yield(
            model, enc_data, decoded_df, data,
            CROP_MAP, STATE_MAP, SEASON_MAP,
            CROP_REV, STATE_REV, SEASON_REV,
            YIELD_MEAN, YIELD_STD, RAIN_MEAN, RAIN_STD,
            yield_quality
        )
        return jsonify(result)
    except Exception as e:
        import traceback; print(traceback.format_exc())
        return jsonify({'error':str(e)}), 500


if __name__=='__main__':
    os.makedirs('models',exist_ok=True)
    for f in ['models/rf_model.pkl','models/encoders.pkl']:
        fp=os.path.join(os.path.dirname(__file__),f)
        if os.path.exists(fp): os.remove(fp); print(f"Removed stale: {f}")
    app.run(debug=True, port=5000)


# ════════════════════════════════════════════
#  API /api/ranges  — dynamic input ranges
# ════════════════════════════════════════════
@app.route('/api/ranges')
def get_ranges():
    """Return min/max for Rainfall and Area based on state/season filter."""
    state  = request.args.get('state',  '')
    season = request.args.get('season', '')

    raw = load_yield_raw()
    if raw.empty:
        return jsonify({'error': 'No data'}), 404

    df = raw.copy()
    if state and state in STATE_REV:
        df = df[df['State'] == STATE_REV[state]]
    if season and season in SEASON_REV:
        df = df[df['Season'] == SEASON_REV[season]]
    if df.empty:
        df = raw  # fallback to full dataset

    def real_rain(v): return round(v * RAIN_STD + RAIN_MEAN, 0)

    rain_min = int(real_rain(df['Annual_Rainfall'].min()))
    rain_max = int(real_rain(df['Annual_Rainfall'].max()))
    rain_avg = int(real_rain(df['Annual_Rainfall'].mean()))

    # Area: we use Crop_Year count as proxy; show reasonable hectare ranges
    # India state-level crop area range: 100 ha (small) to 5,000,000 ha (large states)
    # Show a sensible default range
    area_ranges = {
        'Andhra Pradesh':(500,3000000), 'Arunachal Pradesh':(100,500000),
        'Assam':(200,1000000), 'Bihar':(500,2000000), 'Chhattisgarh':(500,1500000),
        'Goa':(50,50000), 'Gujarat':(500,3000000), 'Haryana':(500,2000000),
        'Himachal Pradesh':(100,300000), 'Jammu and Kashmir':(100,400000),
        'Jharkhand':(200,800000), 'Karnataka':(500,2500000), 'Kerala':(100,800000),
        'Madhya Pradesh':(500,5000000), 'Maharashtra':(500,4000000),
        'Manipur':(100,300000), 'Meghalaya':(100,300000), 'Mizoram':(50,200000),
        'Nagaland':(100,300000), 'Odisha':(500,2000000), 'Puducherry':(50,30000),
        'Punjab':(500,3000000), 'Rajasthan':(500,5000000), 'Sikkim':(50,100000),
        'Tamil Nadu':(500,2000000), 'Telangana':(500,2000000), 'Tripura':(100,300000),
        'Uttar Pradesh':(500,5000000), 'Uttarakhand':(100,500000), 'West Bengal':(500,2000000),
    }
    a_min, a_max = area_ranges.get(state, (100, 5000000))

    # Temperature: from real India climate data per state
    temp_ranges = {
        'Andhra Pradesh':(22,40), 'Arunachal Pradesh':(5,30), 'Assam':(10,35),
        'Bihar':(8,42), 'Chhattisgarh':(12,44), 'Goa':(20,35),
        'Gujarat':(12,48), 'Haryana':(3,45), 'Himachal Pradesh':(-5,35),
        'Jammu and Kashmir':(-10,38), 'Jharkhand':(8,42), 'Karnataka':(15,38),
        'Kerala':(20,35), 'Madhya Pradesh':(8,45), 'Maharashtra':(10,42),
        'Manipur':(5,32), 'Meghalaya':(5,28), 'Mizoram':(8,30),
        'Nagaland':(5,30), 'Odisha':(12,44), 'Puducherry':(22,38),
        'Punjab':(2,45), 'Rajasthan':(5,48), 'Sikkim':(-5,25),
        'Tamil Nadu':(20,40), 'Telangana':(18,42), 'Tripura':(10,35),
        'Uttar Pradesh':(5,44), 'Uttarakhand':(-5,38), 'West Bengal':(8,38),
    }
    t_min, t_max = temp_ranges.get(state, (0, 48))
    t_avg = round((t_min + t_max) / 2)

    return jsonify({
        'rainfall': {'min': rain_min, 'max': rain_max, 'avg': rain_avg,
                     'unit': 'mm', 'label': 'Annual Rainfall'},
        'area':     {'min': a_min,    'max': a_max,    'avg': round((a_min+a_max)/2),
                     'unit': 'hectares', 'label': 'Cultivated Area'},
        'temperature': {'min': t_min, 'max': t_max,   'avg': t_avg,
                        'unit': '°C', 'label': 'Temperature'},
        'state':  state,
        'season': season,
    })
