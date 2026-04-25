"""
====================================================================
        🧥 CLOSETCORE — Fashion Product Advisor v3.0
        AI + ML | 11 Features | Recommendations Engine
====================================================================
  Features 1–6  : UV, Allergen, MMI, Longevity, Static/Friction, Eco
  Features 7–11 : CPW Forecaster, Mood-Sync, EOL Pathing,
                  Microplastics / Ocean Health, Resale Predictor

  FIXES applied vs previous version:
    ✅ predict() function def line was missing — restored
    ✅ Features 7–11 now computed AND returned inside predict()
    ✅ Tabs 4–6 added for CPW / Mood+EOL / Ocean+Resale
    ✅ @st.cache_resource key is a string hash, not raw bytes
    ✅ Large CSV files read in chunks (safe up to ~200 MB)
    ✅ purchase_price input added to sidebar
    ✅ Welcome screen chips updated to show all 13 features
====================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from io import StringIO, BytesIO
import os
import gc

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder, StandardScaler, OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error

# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ClosetCore",
    page_icon="🧥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg-primary:#0f0f14; --bg-card:#16161f; --bg-card2:#1c1c28;
    --accent:#c9a96e; --accent2:#7c6aff; --accent3:#5ecfb1;
    --text-primary:#e8e4dc; --text-muted:#8a8699; --border:#2a2a38;
    --good:#5ecfb1; --warn:#f0b429; --bad:#f05454;
}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;background-color:var(--bg-primary);color:var(--text-primary);}
.stApp{background:linear-gradient(135deg,#0f0f14 0%,#13131c 50%,#0f1018 100%);}

/* Hero */
.hero-header{background:linear-gradient(135deg,#1a1630 0%,#16161f 60%,#1a1a2e 100%);border:1px solid var(--border);border-radius:20px;padding:2.5rem 3rem;margin-bottom:2rem;position:relative;overflow:hidden;}
.hero-header::before{content:'';position:absolute;top:-50%;right:-10%;width:300px;height:300px;background:radial-gradient(circle,rgba(124,106,255,.12) 0%,transparent 70%);border-radius:50%;}
.hero-header::after{content:'';position:absolute;bottom:-30%;left:5%;width:200px;height:200px;background:radial-gradient(circle,rgba(201,169,110,.1) 0%,transparent 70%);border-radius:50%;}
.hero-title{font-family:'Playfair Display',serif;font-size:2.6rem;font-weight:700;color:var(--text-primary);margin:0;line-height:1.2;}
.hero-title span{color:var(--accent);}
.hero-subtitle{color:var(--text-muted);font-size:1rem;margin-top:.5rem;font-weight:300;letter-spacing:.05em;}
.hero-badge{display:inline-block;background:linear-gradient(135deg,rgba(201,169,110,.15),rgba(124,106,255,.15));border:1px solid rgba(201,169,110,.3);color:var(--accent);font-size:.75rem;font-weight:500;padding:4px 12px;border-radius:20px;letter-spacing:.1em;text-transform:uppercase;margin-top:1rem;}

/* Cards */
.result-card{background:var(--bg-card);border:1px solid var(--border);border-radius:16px;padding:1.5rem;margin-bottom:1rem;position:relative;overflow:hidden;transition:border-color .3s;}
.result-card:hover{border-color:rgba(201,169,110,.3);}
.result-card-accent{border-left:3px solid var(--accent);}
.result-card-purple{border-left:3px solid var(--accent2);}
.result-card-green {border-left:3px solid var(--accent3);}
.result-card-red   {border-left:3px solid var(--bad);}
.card-title{font-size:.75rem;color:var(--text-muted);text-transform:uppercase;letter-spacing:.12em;margin-bottom:.6rem;}
.card-value{font-size:2rem;font-weight:600;color:var(--text-primary);line-height:1.1;}
.card-value-sm{font-size:1.1rem;font-weight:500;color:var(--text-primary);}
.card-sub{font-size:.85rem;color:var(--text-muted);margin-top:.25rem;}

/* Section */
.section-header{font-family:'Playfair Display',serif;font-size:1.3rem;color:var(--text-primary);margin:1.5rem 0 1rem 0;display:flex;align-items:center;gap:.5rem;}
.section-divider{height:1px;background:linear-gradient(90deg,var(--border),transparent);margin:1.5rem 0;}

/* Chips */
.metric-row{display:flex;gap:.75rem;flex-wrap:wrap;margin-bottom:1rem;}
.metric-chip{background:var(--bg-card2);border:1px solid var(--border);border-radius:10px;padding:.5rem 1rem;font-size:.85rem;color:var(--text-primary);display:inline-flex;align-items:center;gap:.4rem;}

/* Progress */
.progress-container{background:var(--bg-card2);border-radius:20px;height:10px;overflow:hidden;margin:.4rem 0;}
.progress-fill{height:100%;border-radius:20px;transition:width .6s ease;}
.progress-fill-good  {background:linear-gradient(90deg,#5ecfb1,#3fb89a);}
.progress-fill-warn  {background:linear-gradient(90deg,#f0b429,#e09000);}
.progress-fill-bad   {background:linear-gradient(90deg,#f05454,#cc3333);}
.progress-fill-purple{background:linear-gradient(90deg,#7c6aff,#9c8cff);}
.progress-fill-gold  {background:linear-gradient(90deg,#c9a96e,#e0c080);}
.progress-fill-teal  {background:linear-gradient(90deg,#5ecfb1,#7c6aff);}

/* Rec boxes */
.rec-box-green {background:linear-gradient(135deg,rgba(94,207,177,.08),rgba(94,207,177,.03));border:1px solid rgba(94,207,177,.25);border-radius:12px;padding:1.2rem 1.5rem;margin:.5rem 0;}
.rec-box-yellow{background:linear-gradient(135deg,rgba(240,180,41,.08),rgba(240,180,41,.03));border:1px solid rgba(240,180,41,.25);border-radius:12px;padding:1.2rem 1.5rem;margin:.5rem 0;}
.rec-box-red   {background:linear-gradient(135deg,rgba(240,84,84,.08),rgba(240,84,84,.03));border:1px solid rgba(240,84,84,.25);border-radius:12px;padding:1.2rem 1.5rem;margin:.5rem 0;}
.rec-box-gold  {background:linear-gradient(135deg,rgba(201,169,110,.1),rgba(201,169,110,.03));border:1px solid rgba(201,169,110,.3);border-radius:12px;padding:1.2rem 1.5rem;margin:.5rem 0;}
.rec-box-purple{background:linear-gradient(135deg,rgba(124,106,255,.1),rgba(124,106,255,.03));border:1px solid rgba(124,106,255,.3);border-radius:12px;padding:1.2rem 1.5rem;margin:.5rem 0;}
.rec-box-teal  {background:linear-gradient(135deg,rgba(94,207,177,.1),rgba(94,207,177,.03));border:1px solid rgba(94,207,177,.3);border-radius:12px;padding:1.2rem 1.5rem;margin:.5rem 0;}
.rec-label{font-size:1rem;font-weight:600;margin-bottom:.4rem;}
.rec-text {font-size:.875rem;color:var(--text-muted);line-height:1.6;}

/* Info rows */
.info-row{display:flex;justify-content:space-between;padding:.4rem 0;border-bottom:1px solid var(--border);}
.info-row:last-child{border-bottom:none;}
.info-row-label{color:var(--text-muted);font-size:.85rem;}
.info-row-value{font-size:.85rem;color:var(--text-primary);}

/* Sidebar */
[data-testid="stSidebar"]{background:var(--bg-card) !important;border-right:1px solid var(--border) !important;}
[data-testid="stSidebar"] .stMarkdown h2{font-family:'Playfair Display',serif;color:var(--accent);}
.sidebar-label{font-size:.8rem;text-transform:uppercase;letter-spacing:.1em;color:var(--text-muted);margin-bottom:.2rem;}

/* Streamlit overrides */
.stSelectbox>div>div{background:var(--bg-card2) !important;border:1px solid var(--border) !important;border-radius:10px !important;color:var(--text-primary) !important;}
.stButton>button{background:linear-gradient(135deg,#c9a96e,#b8954a) !important;color:#0f0f14 !important;font-family:'DM Sans',sans-serif !important;font-weight:600 !important;font-size:1rem !important;border:none !important;border-radius:12px !important;padding:.75rem 2.5rem !important;width:100% !important;letter-spacing:.05em;transition:all .2s !important;}
.stButton>button:hover{background:linear-gradient(135deg,#dbb87e,#c9a96e) !important;transform:translateY(-1px) !important;box-shadow:0 6px 20px rgba(201,169,110,.3) !important;}
.stNumberInput>div>div>input,.stTextInput>div>div>input{background:var(--bg-card2) !important;border:1px solid var(--border) !important;color:var(--text-primary) !important;border-radius:10px !important;}
div[data-testid="stMetricValue"]{font-family:'Playfair Display',serif;color:var(--accent) !important;}
.stTabs [data-baseweb="tab-list"]{background:var(--bg-card) !important;border-radius:12px !important;padding:4px !important;gap:4px !important;border:1px solid var(--border) !important;}
.stTabs [data-baseweb="tab"]{background:transparent !important;border-radius:8px !important;color:var(--text-muted) !important;font-family:'DM Sans',sans-serif !important;font-size:.85rem !important;}
.stTabs [aria-selected="true"]{background:var(--bg-card2) !important;color:var(--accent) !important;}
.stTabs [data-baseweb="tab-panel"]{padding-top:1.5rem !important;}
.stExpander{border:1px solid var(--border) !important;border-radius:12px !important;background:var(--bg-card) !important;}
h1,h2,h3{font-family:'Playfair Display',serif !important;}
.stMarkdown p{color:var(--text-primary);}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# FALLBACK DATASET (50 rows)
# ─────────────────────────────────────────────────────────────────
RAW_CSV_FALLBACK = """ID,Fabric Type,Weather Category,Skin Type,Usage Frequently (Monthly),Age (Months),Condition,Damage Type,Wash Count
1,Organic Cotton,Humid / Monsoon,Sensitive,12,8,Good,,24
2,Merino Wool,Crisp / Early Winter,Dry,4,14,Worn,Pilling,10
3,Polyester Blend,Humid / Monsoon,Oily,20,24,Damaged,Loose stitch,60
4,Bamboo Fabric,Transitional,Sensitive,8,6,Good,,12
5,Heavy Wool,Frigid / Deep Winter,Normal,2,36,Worn,Moth holes,5
6,Tencel (Lyocell),Humid / Monsoon,Sensitive,10,12,Good,,20
7,Denim (Light),Transitional,Normal,15,18,Worn,Fading,30
8,Linen,Scorching Summer,Oily,18,10,Good,,25
9,Fleece,Crisp / Early Winter,Normal,6,22,Worn,Thinning,15
10,Silk,Transitional,Dry,2,48,Damaged,Tear,4
11,Gore-Tex,Frigid / Deep Winter,Normal,3,30,Good,,6
12,Rayon Blend,Humid / Monsoon,Allergy-Prone,5,9,Good,,10
13,Corduroy,Crisp / Early Winter,Normal,4,24,Worn,Friction wear,12
14,Modal,Scorching Summer,Sensitive,14,5,Good,,15
15,Nylon,Humid / Monsoon,Oily,22,12,Worn,Elastic loss,40
16,Cashmere,Crisp / Early Winter,Dry,1,60,Damaged,Stain,3
17,Spandex Blend,Transitional,Oily,25,8,Worn,Overstretched,50
18,Cotton (Recycled),Transitional,Normal,10,14,Good,,28
19,Flannel,Crisp / Early Winter,Sensitive,5,36,Worn,Fuzzing,18
20,Microfiber,Humid / Monsoon,Normal,12,10,Good,,30
21,Viscose,Transitional,Allergy-Prone,7,4,Good,,6
22,Down (Goose),Frigid / Deep Winter,Normal,2,48,Worn,Feather leak,2
23,Chambray,Transitional,Sensitive,9,15,Good,,22
24,Hemp Fabric,Scorching Summer,Normal,11,20,Good,,40
25,Faux Fur,Frigid / Deep Winter,Sensitive,1,24,Damaged,Matting,1
26,Organic Cotton,Scorching Summer,Sensitive,15,2,Good,,6
27,Polyester,Humid / Monsoon,Oily,18,36,Damaged,Burn/Melt,70
28,Merino Wool,Frigid / Deep Winter,Dry,6,12,Good,,8
29,Bamboo Fabric,Humid / Monsoon,Allergy-Prone,8,7,Good,,14
30,Heavy Wool,Crisp / Early Winter,Normal,3,24,Worn,Loose stitch,6
31,Denim (Heavy),Crisp / Early Winter,Normal,12,60,Worn,Hem fray,100
32,Tencel,Transitional,Sensitive,6,18,Good,,24
33,Fleece,Frigid / Deep Winter,Normal,10,12,Good,,20
34,Modal,Humid / Monsoon,Sensitive,12,11,Good,,30
35,Rayon,Scorching Summer,Oily,14,9,Damaged,Discoloration,18
36,Silk,Crisp / Early Winter,Dry,2,36,Good,,5
37,Spandex,Transitional,Oily,30,6,Worn,Pilling,45
38,Corduroy,Transitional,Normal,5,14,Good,,10
39,Nylon,Scorching Summer,Oily,20,24,Damaged,Zipper snag,60
40,Cashmere,Frigid / Deep Winter,Sensitive,2,12,Good,,2
41,Flannel,Crisp / Early Winter,Dry,8,18,Worn,Thinning,15
42,Gore-Tex,Humid / Monsoon,Normal,4,48,Worn,Seam peel,12
43,Microfiber,Transitional,Normal,15,12,Good,,40
44,Linen,Humid / Monsoon,Oily,16,10,Worn,Wrinkle set,20
45,Recycled Wool,Frigid / Deep Winter,Normal,3,22,Good,,4
46,Bamboo Fabric,Scorching Summer,Sensitive,10,5,Good,,12
47,Denim (Light),Humid / Monsoon,Normal,12,30,Damaged,Mold/Mildew,50
48,Viscose,Transitional,Sensitive,6,8,Good,,12
49,Heavy Wool,Frigid / Deep Winter,Dry,4,72,Damaged,Hole,10
50,Organic Cotton,Transitional,Allergy-Prone,9,14,Good,,28"""

# ─────────────────────────────────────────────────────────────────
# KNOWLEDGE BASE
# ─────────────────────────────────────────────────────────────────
WEATHER_FABRICS = {
    "Scorching / Peak Summer": {"fabrics": ["Cotton (Organic Cotton)", "Linen", "Bamboo Fabric", "Modal", "Tencel (Lyocell)"],        "desc": "☀️ High heat (>30°C), high UV"},
    "Humid / Monsoon":         {"fabrics": ["Polyester (Moisture-wicking)", "Nylon", "Rayon Blends", "Spandex Blends", "Microfiber"], "desc": "🌧️ Damp, sticky, frequent rain"},
    "Transitional / Mild":     {"fabrics": ["Lightweight Wool (Merino)", "Cotton Blends", "Denim (Lightweight)", "Chambray", "Viscose"], "desc": "🌤️ 15–22°C, breezy"},
    "Crisp / Early Winter":    {"fabrics": ["Wool (Merino/Lambswool)", "Fleece", "Corduroy", "Cashmere", "Flannel"],                  "desc": "🍂 5–15°C, dry"},
    "Frigid / Deep Winter":    {"fabrics": ["Down (Goose/Duck)", "Heavy Wool (Tweed/Melton)", "Polyester Insulated Fabrics", "Gore-Tex", "Shearling / Faux Fur"], "desc": "❄️ Sub-zero, snow, wind chill"},
    # Legacy aliases kept so uploaded CSVs still work
    "Scorching Summer":        {"fabrics": ["Organic Cotton", "Linen", "Bamboo Fabric", "Modal", "Tencel (Lyocell)"], "desc": "☀️ High heat"},
    "Transitional":            {"fabrics": ["Merino Wool", "Cotton (Recycled)", "Denim (Light)", "Chambray", "Viscose"], "desc": "🌤️ Mild"},
    "Crisp / Early Winter (legacy)": {"fabrics": ["Merino Wool", "Fleece", "Corduroy", "Cashmere", "Flannel"], "desc": "🍂"},
    "Frigid / Deep Winter (legacy)": {"fabrics": ["Down (Goose)", "Heavy Wool", "Polyester Blend", "Gore-Tex", "Faux Fur"], "desc": "❄️"},
}

SKIN_FABRICS = {
    "Sensitive":       {"best": ["Cotton (Organic Cotton)", "Bamboo Fabric", "Modal"],              "avoid": ["Polyester", "Rough Wool", "Synthetic dyes"],          "brands": "Patagonia, Pact"},
    "Oily / Acne-Prone": {"best": ["Cotton (Organic Cotton)", "Linen", "Moisture-wicking blends"], "avoid": ["Tight synthetic fabrics that trap sweat"],             "brands": "Nike, Adidas"},
    "Dry":             {"best": ["Tencel (Lyocell)", "Cotton (Organic Cotton)", "Cashmere"],        "avoid": ["Rough / coarse wool"],                                "brands": "Uniqlo, Marks & Spencer"},
    "Normal":          {"best": ["Cotton Blends", "Denim (Lightweight)", "Most fabrics work"],      "avoid": ["—"],                                                  "brands": "Zara, H&M"},
    "Allergy-Prone":   {"best": ["Cotton (Organic Cotton)", "Bamboo Fabric", "Tencel (Lyocell)"],   "avoid": ["Synthetic dyes, chemically treated fabrics"],         "brands": "People Tree"},
    "Oily":            {"best": ["Organic Cotton", "Linen", "Moisture-wicking blends"],             "avoid": ["Tight synthetic fabrics"],                            "brands": "Nike, Adidas"},
}

# ─────────────────────────────────────────────────────────────────
# CARBON ENGINE
# ─────────────────────────────────────────────────────────────────
FIBER_INTENSITY = {
    "Cashmere":385.0,"Silk":75.0,"Heavy Wool":16.0,"Merino Wool":14.5,
    "Wool (Merino/Lambswool)":14.5,"Lightweight Wool (Merino)":14.5,
    "Heavy Wool (Tweed/Melton)":16.0,"Nylon":8.0,"Down (Goose)":6.0,"Down (Goose/Duck)":6.0,
    "Polyester":7.0,"Polyester Blend":5.46,"Polyester (Moisture-wicking)":7.0,
    "Polyester Insulated Fabrics":7.0,"Microfiber":7.0,"Spandex":7.0,
    "Spandex Blend":3.73,"Spandex Blends":3.73,"Viscose":5.75,"Rayon":5.75,
    "Rayon Blend":4.84,"Rayon Blends":4.84,"Denim (Heavy)":5.5,"Denim (Lightweight)":3.15,
    "Denim (Light)":3.15,"Corduroy":5.0,"Fleece":7.0,"Faux Fur":7.0,
    "Shearling / Faux Fur":7.0,"Tencel (Lyocell)":4.0,"Tencel":4.0,
    "Bamboo Fabric":4.0,"Modal":4.5,"Organic Cotton":3.15,"Cotton (Organic Cotton)":3.15,
    "Linen":2.5,"Hemp Fabric":2.5,"Recycled Wool":2.0,"Cotton (Recycled)":1.0,
    "Flannel":3.15,"Chambray":3.15,"Cotton Blends":4.0,"Gore-Tex":7.5,
}
GARMENT_WEIGHT_KG = {
    "Cashmere":0.25,"Silk":0.15,"Heavy Wool":0.80,"Merino Wool":0.35,
    "Wool (Merino/Lambswool)":0.35,"Lightweight Wool (Merino)":0.35,
    "Heavy Wool (Tweed/Melton)":0.80,"Down (Goose)":0.60,"Down (Goose/Duck)":0.60,
    "Nylon":0.30,"Recycled Wool":0.50,"Polyester":0.30,"Polyester Blend":0.35,
    "Polyester (Moisture-wicking)":0.30,"Polyester Insulated Fabrics":0.45,
    "Microfiber":0.25,"Spandex":0.20,"Spandex Blend":0.25,"Spandex Blends":0.25,
    "Viscose":0.25,"Rayon":0.25,"Rayon Blend":0.25,"Rayon Blends":0.25,
    "Corduroy":0.50,"Tencel (Lyocell)":0.25,"Tencel":0.25,"Bamboo Fabric":0.28,
    "Organic Cotton":0.35,"Cotton (Organic Cotton)":0.35,"Linen":0.35,
    "Hemp Fabric":0.40,"Cotton (Recycled)":0.35,"Flannel":0.40,"Chambray":0.28,
    "Denim (Light)":0.30,"Denim (Lightweight)":0.30,"Denim (Heavy)":0.80,
    "Fleece":0.45,"Faux Fur":0.55,"Shearling / Faux Fur":0.55,
    "Modal":0.25,"Gore-Tex":0.60,"Cotton Blends":0.35,
}
DYEING_SURCHARGE = {
    "Gore-Tex":1.75,"Denim (Heavy)":0.80,"Denim (Light)":0.40,"Denim (Lightweight)":0.40,
    "Faux Fur":0.50,"Shearling / Faux Fur":0.50,"Microfiber":0.30,
}

# ─────────────────────────────────────────────────────────────────
# FEATURE KNOWLEDGE BASES (1–6)
# ─────────────────────────────────────────────────────────────────
UPF_SCORES = {
    "Organic Cotton":25,"Cotton (Organic Cotton)":25,"Merino Wool":40,
    "Wool (Merino/Lambswool)":40,"Lightweight Wool (Merino)":40,
    "Polyester Blend":50,"Polyester (Moisture-wicking)":50,"Polyester Insulated Fabrics":50,
    "Bamboo Fabric":30,"Heavy Wool":50,"Heavy Wool (Tweed/Melton)":50,
    "Tencel (Lyocell)":20,"Tencel":20,"Denim (Light)":25,"Denim (Lightweight)":25,
    "Denim (Heavy)":50,"Linen":15,"Fleece":50,"Silk":10,"Gore-Tex":50,
    "Rayon Blend":15,"Rayon Blends":15,"Corduroy":40,"Modal":20,"Nylon":50,
    "Cashmere":30,"Spandex Blend":45,"Spandex Blends":45,"Cotton (Recycled)":22,
    "Cotton Blends":22,"Flannel":35,"Microfiber":50,"Viscose":15,
    "Down (Goose)":50,"Down (Goose/Duck)":50,"Chambray":20,"Hemp Fabric":50,
    "Faux Fur":50,"Shearling / Faux Fur":50,"Polyester":50,"Rayon":12,
    "Spandex":45,"Recycled Wool":40,
}
FABRIC_ALLERGEN_BASE = {
    "Organic Cotton":1,"Cotton (Organic Cotton)":1,"Merino Wool":5,
    "Wool (Merino/Lambswool)":5,"Lightweight Wool (Merino)":5,
    "Polyester Blend":6,"Polyester (Moisture-wicking)":6,"Polyester Insulated Fabrics":6,
    "Bamboo Fabric":2,"Heavy Wool":7,"Heavy Wool (Tweed/Melton)":7,
    "Tencel (Lyocell)":1,"Tencel":1,"Denim (Light)":4,"Denim (Lightweight)":4,
    "Denim (Heavy)":4,"Linen":2,"Fleece":5,"Silk":2,"Gore-Tex":6,
    "Rayon Blend":6,"Rayon Blends":6,"Corduroy":4,"Modal":2,"Nylon":5,
    "Cashmere":4,"Spandex Blend":7,"Spandex Blends":7,"Cotton (Recycled)":3,
    "Cotton Blends":3,"Flannel":3,"Microfiber":5,"Viscose":6,
    "Down (Goose)":7,"Down (Goose/Duck)":7,"Chambray":3,"Hemp Fabric":1,
    "Faux Fur":7,"Shearling / Faux Fur":7,"Polyester":6,"Rayon":6,
    "Spandex":7,"Recycled Wool":5,
}
SKIN_SENSITIVITY = {
    "Sensitive":1.8,"Allergy-Prone":2.0,"Dry":1.4,
    "Normal":1.0,"Oily / Acne-Prone":0.9,"Oily":0.9,
}
WICKING_SCORE = {
    "Organic Cotton":5,"Cotton (Organic Cotton)":5,"Merino Wool":8,
    "Wool (Merino/Lambswool)":8,"Lightweight Wool (Merino)":8,
    "Polyester Blend":9,"Polyester (Moisture-wicking)":9,"Polyester Insulated Fabrics":8,
    "Bamboo Fabric":7,"Heavy Wool":6,"Heavy Wool (Tweed/Melton)":6,
    "Tencel (Lyocell)":7,"Tencel":7,"Denim (Light)":3,"Denim (Lightweight)":3,
    "Denim (Heavy)":2,"Linen":8,"Fleece":7,"Silk":5,"Gore-Tex":9,
    "Rayon Blend":4,"Rayon Blends":4,"Corduroy":3,"Modal":7,"Nylon":8,
    "Cashmere":6,"Spandex Blend":8,"Spandex Blends":8,"Cotton (Recycled)":5,
    "Cotton Blends":5,"Flannel":4,"Microfiber":9,"Viscose":4,
    "Down (Goose)":3,"Down (Goose/Duck)":3,"Chambray":6,"Hemp Fabric":7,
    "Faux Fur":2,"Shearling / Faux Fur":2,"Polyester":9,"Rayon":4,
    "Spandex":8,"Recycled Wool":6,
}
BREATHABILITY_SCORE = {
    "Organic Cotton":7,"Cotton (Organic Cotton)":7,"Merino Wool":8,
    "Wool (Merino/Lambswool)":8,"Lightweight Wool (Merino)":8,
    "Polyester Blend":5,"Polyester (Moisture-wicking)":5,"Polyester Insulated Fabrics":4,
    "Bamboo Fabric":8,"Heavy Wool":5,"Heavy Wool (Tweed/Melton)":5,
    "Tencel (Lyocell)":8,"Tencel":8,"Denim (Light)":4,"Denim (Lightweight)":4,
    "Denim (Heavy)":3,"Linen":9,"Fleece":6,"Silk":7,"Gore-Tex":8,
    "Rayon Blend":5,"Rayon Blends":5,"Corduroy":4,"Modal":7,"Nylon":5,
    "Cashmere":7,"Spandex Blend":4,"Spandex Blends":4,"Cotton (Recycled)":7,
    "Cotton Blends":7,"Flannel":5,"Microfiber":5,"Viscose":6,
    "Down (Goose)":4,"Down (Goose/Duck)":4,"Chambray":7,"Hemp Fabric":9,
    "Faux Fur":1,"Shearling / Faux Fur":1,"Polyester":5,"Rayon":6,
    "Spandex":4,"Recycled Wool":6,
}
FABRIC_MAX_LIFE = {
    "Organic Cotton":48,"Cotton (Organic Cotton)":48,"Merino Wool":72,
    "Wool (Merino/Lambswool)":72,"Lightweight Wool (Merino)":72,
    "Polyester Blend":60,"Polyester (Moisture-wicking)":60,"Polyester Insulated Fabrics":60,
    "Bamboo Fabric":36,"Heavy Wool":96,"Heavy Wool (Tweed/Melton)":96,
    "Tencel (Lyocell)":42,"Tencel":42,"Denim (Light)":60,"Denim (Lightweight)":60,
    "Denim (Heavy)":84,"Linen":72,"Fleece":36,"Silk":36,"Gore-Tex":60,
    "Rayon Blend":30,"Rayon Blends":30,"Corduroy":60,"Modal":42,"Nylon":72,
    "Cashmere":84,"Spandex Blend":36,"Spandex Blends":36,"Cotton (Recycled)":48,
    "Cotton Blends":48,"Flannel":48,"Microfiber":48,"Viscose":30,
    "Down (Goose)":84,"Down (Goose/Duck)":84,"Chambray":48,"Hemp Fabric":84,
    "Faux Fur":24,"Shearling / Faux Fur":24,"Polyester":60,"Rayon":30,
    "Spandex":30,"Recycled Wool":60,
}
STATIC_SCORE = {
    "Organic Cotton":1,"Cotton (Organic Cotton)":1,"Merino Wool":3,
    "Wool (Merino/Lambswool)":3,"Lightweight Wool (Merino)":3,
    "Polyester Blend":9,"Polyester (Moisture-wicking)":9,"Polyester Insulated Fabrics":9,
    "Bamboo Fabric":2,"Heavy Wool":4,"Heavy Wool (Tweed/Melton)":4,
    "Tencel (Lyocell)":2,"Tencel":2,"Denim (Light)":2,"Denim (Lightweight)":2,
    "Denim (Heavy)":2,"Linen":1,"Fleece":10,"Silk":4,"Gore-Tex":7,
    "Rayon Blend":5,"Rayon Blends":5,"Corduroy":3,"Modal":2,"Nylon":9,
    "Cashmere":3,"Spandex Blend":8,"Spandex Blends":8,"Cotton (Recycled)":2,
    "Cotton Blends":2,"Flannel":3,"Microfiber":7,"Viscose":4,
    "Down (Goose)":2,"Down (Goose/Duck)":2,"Chambray":2,"Hemp Fabric":1,
    "Faux Fur":9,"Shearling / Faux Fur":9,"Polyester":9,"Rayon":5,
    "Spandex":8,"Recycled Wool":4,
}
FRICTION_SCORE = {
    "Organic Cotton":4,"Cotton (Organic Cotton)":4,"Merino Wool":3,
    "Wool (Merino/Lambswool)":3,"Lightweight Wool (Merino)":3,
    "Polyester Blend":5,"Polyester (Moisture-wicking)":5,"Polyester Insulated Fabrics":5,
    "Bamboo Fabric":2,"Heavy Wool":8,"Heavy Wool (Tweed/Melton)":8,
    "Tencel (Lyocell)":2,"Tencel":2,"Denim (Light)":6,"Denim (Lightweight)":6,
    "Denim (Heavy)":8,"Linen":5,"Fleece":4,"Silk":1,"Gore-Tex":6,
    "Rayon Blend":3,"Rayon Blends":3,"Corduroy":7,"Modal":2,"Nylon":5,
    "Cashmere":2,"Spandex Blend":4,"Spandex Blends":4,"Cotton (Recycled)":4,
    "Cotton Blends":4,"Flannel":5,"Microfiber":3,"Viscose":3,
    "Down (Goose)":5,"Down (Goose/Duck)":5,"Chambray":4,"Hemp Fabric":6,
    "Faux Fur":5,"Shearling / Faux Fur":5,"Polyester":5,"Rayon":3,
    "Spandex":4,"Recycled Wool":6,
}

# ─────────────────────────────────────────────────────────────────
# FEATURE 7 — CPW FORECASTER
# ─────────────────────────────────────────────────────────────────
def _ai_cpw_forecaster(purchase_price, usage_monthly, months_left, fabric_type, condition):
    total_future_wears = max(1, usage_monthly * months_left)
    cpw = round(purchase_price / total_future_wears, 2)
    if cpw < 5:      inv, cls, detail = 95, "💎 Guilt-Free Luxury",       "High value-for-money. Smart long-term investment."
    elif cpw < 20:   inv, cls, detail = 75, "✅ Smart Buy",               "Good per-wear economics. Keep caring for this fashion product."
    elif cpw < 50:   inv, cls, detail = 55, "🟡 Average Investment",      "Acceptable CPW. Increasing usage frequency will improve economics."
    elif cpw < 100:  inv, cls, detail = 35, "🟠 Borderline Fast Fashion", "Higher per-wear cost than ideal. Is this truly used enough?"
    else:            inv, cls, detail = 15, "🔴 Fast Fashion Trap",       "Very high cost-per-wear — underused or near end-of-life."
    break_even = int(purchase_price / 5)
    value_rem  = round(purchase_price * (months_left / max(1, months_left + 6)), 2)
    if condition == "Good" and months_left >= 12 and cpw > 50:
        fa = "💡 Consider Selling — high resale value window is now."
    elif cpw < 10 and months_left >= 6:
        fa = "✅ Keep & Wear — excellent economics; maximise usage."
    else:
        fa = "🔄 Neutral — continue using as normal."
    return {"cpw": cpw, "classification": cls, "tag_detail": detail,
            "investment_score": inv, "total_future_wears": int(total_future_wears),
            "break_even_wears": break_even, "value_remaining": value_rem,
            "financial_action": fa}

# ─────────────────────────────────────────────────────────────────
# FEATURE 8 — MOOD-SYNC
# ─────────────────────────────────────────────────────────────────
MOOD_FABRIC_GROUPS = {
    "natural_soft":   {"Organic Cotton","Cotton (Organic Cotton)","Bamboo Fabric","Modal",
                       "Tencel (Lyocell)","Tencel","Linen","Chambray","Cotton Blends"},
    "power_warm":     {"Heavy Wool","Heavy Wool (Tweed/Melton)","Merino Wool",
                       "Wool (Merino/Lambswool)","Lightweight Wool (Merino)","Cashmere","Flannel","Corduroy"},
    "performance":    {"Gore-Tex","Nylon","Polyester","Polyester Blend",
                       "Polyester (Moisture-wicking)","Polyester Insulated Fabrics",
                       "Spandex","Spandex Blend","Spandex Blends","Fleece","Microfiber"},
    "expressive":     {"Silk","Viscose","Rayon","Rayon Blend","Rayon Blends",
                       "Faux Fur","Shearling / Faux Fur"},
    "sustainable":    {"Hemp Fabric","Cotton (Recycled)","Recycled Wool",
                       "Denim (Light)","Denim (Lightweight)","Denim (Heavy)"},
    "cozy_insulated": {"Down (Goose)","Down (Goose/Duck)"},
}
MOOD_MATRIX = {
    ("natural_soft",  "Scorching / Peak Summer"): ("Relaxed / Creative",      +15,"Breathable comfort unlocks creative thinking and calm focus."),
    ("natural_soft",  "Humid / Monsoon"):          ("Calm / Adaptive",         +10,"Natural fibers in humidity keep irritability low and patience high."),
    ("natural_soft",  "Transitional / Mild"):      ("Optimistic / Open",       +12,"Light natural fabrics mirror a fresh, open-minded outlook."),
    ("natural_soft",  "Crisp / Early Winter"):     ("Grounded / Warm",         +10,"Soft naturals in cool air create a sense of warmth and belonging."),
    ("natural_soft",  "Frigid / Deep Winter"):     ("Vulnerable / Gentle",      +5,"Light naturals in extreme cold may reduce confidence slightly."),
    ("power_warm",    "Crisp / Early Winter"):     ("Authoritative / Secure",  +18,"Structured wool in cool air signals strength and leadership."),
    ("power_warm",    "Frigid / Deep Winter"):     ("Resilient / Determined",  +20,"Heavy wool against harsh cold builds a 'conquer anything' mindset."),
    ("power_warm",    "Transitional / Mild"):      ("Confident / Polished",    +15,"Warm fabrics in mild weather project composure and command."),
    ("power_warm",    "Scorching / Peak Summer"):  ("Restless / Overheated",    -5,"Heavy fabrics in heat create discomfort, reducing patience."),
    ("power_warm",    "Humid / Monsoon"):          ("Anxious / Restless",       -8,"Dense warm fibers in humidity amplify irritability."),
    ("performance",   "Humid / Monsoon"):          ("Energised / Focused",     +18,"Performance fabrics in rain signal readiness and agility."),
    ("performance",   "Scorching / Peak Summer"):  ("Driven / Athletic",       +15,"Moisture-wicking synthetics in heat boost a competitive mindset."),
    ("performance",   "Transitional / Mild"):      ("Alert / Ready",           +12,"Performance gear in mild weather keeps you mentally sharp."),
    ("performance",   "Crisp / Early Winter"):     ("Disciplined / Tough",     +14,"Technical fabrics in cold weather evoke discipline and resilience."),
    ("performance",   "Frigid / Deep Winter"):     ("Resilient / Warrior",     +16,"Gore-Tex/Fleece in deep winter activates survival-mode clarity."),
    ("expressive",    "Transitional / Mild"):      ("Charismatic / Creative",  +18,"Fluid expressive fabrics in mild weather amplify personal magnetism."),
    ("expressive",    "Scorching / Peak Summer"):  ("Playful / Sensual",       +14,"Light silks and rayons in summer evoke freedom and self-expression."),
    ("expressive",    "Crisp / Early Winter"):     ("Dramatic / Bold",         +12,"Lush fabrics in cooler weather create a memorable, bold impression."),
    ("expressive",    "Frigid / Deep Winter"):     ("Extravagant / Theatrical", +8,"Statement pieces in harsh conditions demand attention."),
    ("expressive",    "Humid / Monsoon"):          ("Adventurous / Daring",     +8,"Flowing fabrics in rain signal a carefree, adventurous spirit."),
    ("sustainable",   "Transitional / Mild"):      ("Purposeful / Values-Led", +16,"Conscious fabric choices signal integrity and intentionality."),
    ("sustainable",   "Scorching / Peak Summer"):  ("Earth-Connected / Mindful",+14,"Natural durable fabrics in summer ground and centre the mind."),
    ("sustainable",   "Humid / Monsoon"):          ("Pragmatic / Principled",  +12,"Durable eco-fabrics in wet weather signal practical wisdom."),
    ("sustainable",   "Crisp / Early Winter"):     ("Rooted / Thoughtful",     +14,"Recycled or hemp fabrics in crisp air feel intentional and strong."),
    ("sustainable",   "Frigid / Deep Winter"):     ("Stoic / Steadfast",       +10,"Durable eco-fabrics in winter project quiet, principled strength."),
    ("cozy_insulated","Frigid / Deep Winter"):     ("Cocooned / Safe",         +20,"Maximum insulation activates a primal sense of protection and calm."),
    ("cozy_insulated","Crisp / Early Winter"):     ("Nurturing / Warm",        +15,"Down in crisp air creates a nest-like security and warmth."),
    ("cozy_insulated","Transitional / Mild"):      ("Relaxed / Indulgent",     +10,"Puffy insulation in mild weather feels pleasantly indulgent."),
    ("cozy_insulated","Scorching / Peak Summer"):  ("Overwhelmed / Irritable", -10,"Heavy insulation in summer amplifies discomfort and irritability."),
    ("cozy_insulated","Humid / Monsoon"):          ("Uncomfortable / Stressed", -8,"Down/fill in humidity creates heavy, anxious feelings."),
    # Legacy aliases
    ("natural_soft",  "Scorching Summer"):         ("Relaxed / Creative",      +15,"Breathable comfort unlocks creative thinking."),
    ("natural_soft",  "Transitional"):             ("Optimistic / Open",       +12,"Light natural fabrics mirror a fresh, open-minded outlook."),
    ("power_warm",    "Transitional"):             ("Confident / Polished",    +15,"Warm fabrics in mild weather project composure."),
    ("performance",   "Scorching Summer"):         ("Driven / Athletic",       +15,"Moisture-wicking synthetics in heat boost competitive mindset."),
    ("performance",   "Transitional"):             ("Alert / Ready",           +12,"Performance gear in mild weather keeps you mentally sharp."),
    ("expressive",    "Transitional"):             ("Charismatic / Creative",  +18,"Fluid expressive fabrics amplify personal magnetism."),
    ("sustainable",   "Transitional"):             ("Purposeful / Values-Led", +16,"Conscious fabric choices signal integrity."),
    ("cozy_insulated","Transitional"):             ("Relaxed / Indulgent",     +10,"Puffy insulation feels pleasantly indulgent."),
}

def _get_fabric_group(fabric):
    for grp, fabrics in MOOD_FABRIC_GROUPS.items():
        if fabric in fabrics:
            return grp
    return "natural_soft"

def _ai_mood_sync(fabric_type, weather_category):
    grp = _get_fabric_group(fabric_type)
    trait, boost, desc = MOOD_MATRIX.get(
        (grp, weather_category),
        ("Balanced / Neutral", 0, "This fabric-weather combo has a neutral psychological profile."))
    vibe = max(0, min(100, 50 + boost))
    if vibe >= 80:   lbl, tip = "🌟 Peak State",   "You're dressed for success! Tackle high-stakes tasks today."
    elif vibe >= 65: lbl, tip = "✅ High Energy",  "Great setup — ideal for creative or social activities."
    elif vibe >= 50: lbl, tip = "🟡 Balanced",     "Neutral-positive mindset. Add a pop of colour to uplift."
    elif vibe >= 35: lbl, tip = "🟠 Subdued",      "Comfort mismatch possible. Consider layering for regulation."
    else:            lbl, tip = "🔴 Low Resonance","Fabric-weather mismatch. Change outfit or adjust environment."
    return {"trait": trait, "vibe_boost": boost, "daily_vibe": vibe,
            "vibe_label": lbl, "description": desc, "vibe_tip": tip, "fabric_group": grp}

# ─────────────────────────────────────────────────────────────────
# FEATURE 9 — EOL PATHING
# ─────────────────────────────────────────────────────────────────
EOL_PATHS = {
    "Organic Cotton":              ("🌱 Industrial Compost",      "Compostable","100% biodegradable; return to earth via industrial compost or garden mulch."),
    "Cotton (Organic Cotton)":     ("🌱 Industrial Compost",      "Compostable","100% biodegradable; return to earth via industrial compost or garden mulch."),
    "Linen":                       ("🌱 Industrial Compost",      "Compostable","Plant-based flax; excellent for composting or garden mulch."),
    "Hemp Fabric":                 ("🌱 Industrial Compost",      "Compostable","Fast-growing natural fiber; compost in 3–6 months."),
    "Cotton (Recycled)":           ("♻️ Mechanical Recycling",   "Mechanical", "Already recycled once; suitable for mechanical shredding into insulation or rags."),
    "Bamboo Fabric":               ("🌱 Industrial Compost",      "Compostable","If unblended, bamboo is biodegradable. Confirm no synthetic blend."),
    "Chambray":                    ("🌱 Industrial Compost",      "Compostable","Lightweight cotton; compostable if free of synthetics."),
    "Flannel":                     ("🌱 Industrial Compost",      "Compostable","Brushed cotton; compostable or repurpose as cleaning rags."),
    "Tencel (Lyocell)":            ("🌱 Industrial Compost",      "Compostable","Closed-loop lyocell; certified biodegradable under industrial composting."),
    "Tencel":                      ("🌱 Industrial Compost",      "Compostable","Same as Lyocell — biodegradable under industrial composting conditions."),
    "Modal":                       ("🌱 Industrial Compost",      "Compostable","Beechwood-derived semi-synthetic; compostable if unblended."),
    "Viscose":                     ("🎨 Creative Repurposing",    "Repurpose",  "Chemical processing makes composting unreliable; repurpose as household rags."),
    "Rayon":                       ("🎨 Creative Repurposing",    "Repurpose",  "Repurpose as fabric scraps or donate to schools for art projects."),
    "Rayon Blend":                 ("🎨 Creative Repurposing",    "Repurpose",  "Blend complicates recycling; creative repurposing is best use."),
    "Rayon Blends":                ("🎨 Creative Repurposing",    "Repurpose",  "Blend complicates recycling; creative repurposing is best use."),
    "Polyester":                   ("🔄 Chemical Fiber Recovery", "Chemical",   "PET chemical recycling. Drop off at H&M, Zara, or Patagonia take-back."),
    "Polyester Blend":             ("🔄 Chemical Fiber Recovery", "Chemical",   "Chemical depolymerisation separates fibers — use specialist recyclers."),
    "Polyester (Moisture-wicking)":("🔄 Chemical Fiber Recovery", "Chemical",   "PET-based; recyclable via brand take-back programmes."),
    "Polyester Insulated Fabrics": ("🔄 Chemical Fiber Recovery", "Chemical",   "Insulated polyester; send to specialist facility or brand take-back."),
    "Nylon":                       ("🔄 Chemical Fiber Recovery", "Chemical",   "Nylon 6 is chemically recyclable via Econyl process."),
    "Spandex":                     ("🎨 Creative Repurposing",    "Repurpose",  "Elastomers are not recyclable; repurpose as stretch bands or padding."),
    "Spandex Blend":               ("🎨 Creative Repurposing",    "Repurpose",  "Spandex content prevents recycling; repurpose for home insulation or crafts."),
    "Spandex Blends":              ("🎨 Creative Repurposing",    "Repurpose",  "Spandex content prevents recycling; repurpose for home insulation or crafts."),
    "Microfiber":                  ("🔄 Chemical Fiber Recovery", "Chemical",   "Polyester/nylon microfiber; chemical recovery possible."),
    "Fleece":                      ("🔄 Chemical Fiber Recovery", "Chemical",   "Polyester pile; recyclable via PET recovery. Use Guppyfriend bag for remaining washes."),
    "Gore-Tex":                    ("🔄 Chemical Fiber Recovery", "Chemical",   "Laminated technical fabric; send to specialist recycler (e.g., Bluesign partners)."),
    "Faux Fur":                    ("🎨 Creative Repurposing",    "Repurpose",  "Acrylic/polyester pile; repurpose as toy stuffing or pet bedding."),
    "Shearling / Faux Fur":        ("🎨 Creative Repurposing",    "Repurpose",  "Acrylic/polyester pile; repurpose as toy stuffing or pet bedding."),
    "Merino Wool":                 ("♻️ Mechanical Recycling",   "Mechanical", "Premium wool; mechanically shred for new yarn or insulation."),
    "Wool (Merino/Lambswool)":     ("♻️ Mechanical Recycling",   "Mechanical", "Premium wool; mechanically shred for new yarn or insulation."),
    "Lightweight Wool (Merino)":   ("♻️ Mechanical Recycling",   "Mechanical", "Premium wool; mechanically shred for new yarn or insulation."),
    "Heavy Wool":                  ("♻️ Mechanical Recycling",   "Mechanical", "Thick wool; excellent for mechanical fibre recovery into blankets or insulation."),
    "Heavy Wool (Tweed/Melton)":   ("♻️ Mechanical Recycling",   "Mechanical", "Thick wool; excellent for mechanical fibre recovery."),
    "Cashmere":                    ("♻️ Mechanical Recycling",   "Mechanical", "Rare luxury fiber; mechanically recycled cashmere commands high value."),
    "Recycled Wool":               ("♻️ Mechanical Recycling",   "Mechanical", "Already recycled once; still recyclable for low-grade insulation or padding."),
    "Silk":                        ("🎨 Creative Repurposing",    "Repurpose",  "Delicate protein fiber; best repurposed as scarves, art, or lining."),
    "Down (Goose)":                ("🎨 Creative Repurposing",    "Repurpose",  "Down can be washed and reused. Donate to animal shelters for bedding."),
    "Down (Goose/Duck)":           ("🎨 Creative Repurposing",    "Repurpose",  "Down can be washed and reused. Donate to animal shelters for bedding."),
    "Denim (Light)":               ("♻️ Mechanical Recycling",   "Mechanical", "Cotton denim; shredded into housing insulation (Blue Jean Goes Green programme)."),
    "Denim (Lightweight)":         ("♻️ Mechanical Recycling",   "Mechanical", "Cotton denim; shredded into housing insulation (Blue Jean Goes Green programme)."),
    "Denim (Heavy)":               ("♻️ Mechanical Recycling",   "Mechanical", "Heavy cotton denim; ideal for mechanical recycling into industrial insulation."),
    "Corduroy":                    ("♻️ Mechanical Recycling",   "Mechanical", "Cotton pile weave; mechanically recyclable. Check local textile bank."),
    "Cotton Blends":               ("♻️ Mechanical Recycling",   "Mechanical", "Cotton-dominant blend; mechanical recycling viable via local textile bank."),
}
RECYCLING_STREAMS = {
    "Compostable":{"label":"🌱 BIN: COMPOST",    "method":"Industrial Composting / Home Garden Mulch",         "tip":"Remove all synthetic buttons, zippers and labels before composting.",         "partner":"TerraCycle, local garden composting centres"},
    "Mechanical": {"label":"♻️ BIN: MECHANICAL", "method":"Mechanical Fibre Shredding → Insulation / New Yarn","tip":"Clean and dry before dropping off. Remove non-fabric components.",            "partner":"I:CO, Worn Again, Blue Jean Goes Green, local textile banks"},
    "Chemical":   {"label":"⚗️ BIN: CHEMICAL",   "method":"Depolymerisation / Dissolution → Virgin-equivalent","tip":"Use brand take-back programmes (H&M, Patagonia, Adidas) for easiest drop-off.","partner":"Renewlane, Evrnu, Econyl, Worn Again Technologies"},
    "Repurpose":  {"label":"🎨 BIN: REPURPOSE",  "method":"Not currently recyclable — extend life via creative reuse","tip":"Cut into cleaning rags, donate to craft schools, or use as home insulation.","partner":"Local shelters, art schools, community textile swaps"},
}

def _ai_eol_pathing(fabric_type, months_left, condition):
    nl, sk, guidance = EOL_PATHS.get(fabric_type, ("🎨 Creative Repurposing","Repurpose","No specific stream identified — repurpose or donate."))
    si = RECYCLING_STREAMS[sk]
    if months_left <= 0:    urg = "🔴 Act Now — fashion product has exceeded its useful life"
    elif months_left <= 6:  urg = "🟠 Plan Ahead — start researching drop-off points now"
    elif months_left <= 12: urg = "🟡 On Radar — note the end-of-life plan for later"
    else:                   urg = "🟢 Not Yet — fashion product still has good life remaining"
    if condition == "Good" and months_left >= 6:
        mid = "💚 Donate First — fashion product is still wearable; offer to charity or swap event."
    elif condition == "Worn" and months_left >= 3:
        mid = "🔧 Repair or Upcycle — extend life before committing to end-of-life."
    else:
        mid = "➡️ Proceed to End-of-Life Stream — condition and remaining life too low to donate."
    return {"next_life":nl,"stream":sk,"stream_label":si["label"],"method":si["method"],
            "stream_tip":si["tip"],"partner_orgs":si["partner"],"guidance":guidance,
            "urgency":urg,"intermediate":mid}

# ─────────────────────────────────────────────────────────────────
# FEATURE 10 — MICROPLASTICS
# ─────────────────────────────────────────────────────────────────
MICROPLASTIC_SHED = {
    "Fleece":728,"Microfiber":650,"Faux Fur":600,"Shearling / Faux Fur":600,
    "Spandex":420,"Spandex Blend":380,"Spandex Blends":380,
    "Polyester":350,"Polyester Blend":310,"Polyester (Moisture-wicking)":310,
    "Polyester Insulated Fabrics":320,"Nylon":290,"Gore-Tex":260,
    "Rayon Blend":80,"Rayon Blends":80,"Viscose":40,"Rayon":40,
}
FISH_THRESHOLDS = [
    (0.0,  0.5,  "🟢 Safe",     "Negligible microplastic release — ocean-friendly fashion product."),
    (0.5,  2.0,  "🟡 Low",      "Minor contributor. Use a cold, short cycle to reduce shed."),
    (2.0,  5.0,  "🟠 Moderate", "Moderate microplastic load. A Guppyfriend wash bag is recommended."),
    (5.0, 15.0,  "🔴 High",     "Significant contributor. Use Guppyfriend + cold wash always."),
    (15.0, 9999, "⛔ Critical", "Severe ocean polluter. Phase out this fashion product."),
]

def _ai_ocean_impact(fabric_type, wash_count):
    shed = MICROPLASTIC_SHED.get(fabric_type, 0)
    total = round((shed * wash_count) / 1000, 3)
    rating, msg = "🟢 Safe", "Negligible microplastic release — ocean-friendly fashion product."
    for lo, hi, r, m in FISH_THRESHOLDS:
        if lo <= total < hi:
            rating, msg = r, m
            break
    is_syn = shed > 0
    if not is_syn:
        advice = ["✅ No microplastic concern — natural or biodegradable fibers only.",
                  "Use eco-certified detergent to protect waterways."]
    elif total < 2.0:
        advice = ["Use a short, cold wash cycle to minimise fibre release.",
                  "Air-dry instead of tumble-drying."]
    elif total < 5.0:
        advice = ["🛍️ Use a Guppyfriend wash bag or Cora Ball for every wash.",
                  "Switch to cold water and a gentle cycle.",
                  "Wash less frequently — spot-clean where possible."]
    else:
        advice = ["🚨 Install a washing machine microfibre filter (e.g., PlanetCare, LINT LUV-R).",
                  "🛍️ Always use a Guppyfriend wash bag.",
                  "Wash in cold water, shortest possible cycle.",
                  "Consider phasing out in favour of natural-fiber alternatives."]
    fibres = int(shed * wash_count / 0.3) if is_syn else 0  # shed is mg; 0.3 mg per fibre
    ctx = (f"~{fibres:,} synthetic fibres released to wastewater ({total:.2f}g total). "
           f"Many pass through sewage treatment to reach rivers and oceans."
           ) if is_syn else "Natural fibers shed biodegradable particles that don't accumulate in marine food chains."
    return {"shed_mg_per_wash":shed,"total_shed_g":total,"fish_safety_rating":rating,
            "fish_message":msg,"is_synthetic":is_syn,"wash_advice":advice,"ocean_context":ctx}

# ─────────────────────────────────────────────────────────────────
# FEATURE 11 — RESALE PREDICTOR
# ─────────────────────────────────────────────────────────────────
SCARCITY_MULT = {
    "Cashmere":1.40,"Silk":1.30,"Merino Wool":1.20,"Wool (Merino/Lambswool)":1.20,
    "Lightweight Wool (Merino)":1.20,"Down (Goose)":1.15,"Down (Goose/Duck)":1.15,
    "Gore-Tex":1.25,"Denim (Heavy)":1.20,"Denim (Light)":1.10,"Denim (Lightweight)":1.10,
    "Linen":1.05,"Hemp Fabric":1.10,"Organic Cotton":1.05,"Cotton (Organic Cotton)":1.05,
    "Fleece":0.90,"Polyester":0.75,"Polyester Blend":0.80,"Polyester (Moisture-wicking)":0.80,
    "Polyester Insulated Fabrics":0.85,"Nylon":0.85,"Microfiber":0.75,"Spandex":0.60,
    "Spandex Blend":0.65,"Spandex Blends":0.65,"Rayon":0.80,"Rayon Blend":0.80,
    "Rayon Blends":0.80,"Viscose":0.80,"Faux Fur":0.85,"Shearling / Faux Fur":0.85,
    "Corduroy":0.95,"Flannel":0.90,"Bamboo Fabric":1.00,"Tencel (Lyocell)":1.05,
    "Tencel":1.05,"Modal":1.00,"Chambray":0.95,"Cotton (Recycled)":1.00,
    "Recycled Wool":1.05,"Heavy Wool":1.10,"Heavy Wool (Tweed/Melton)":1.10,"Cotton Blends":0.95,
}
COND_SCORE = {"Good":0.75,"Worn":0.35,"Damaged":0.10}

def _ai_resale_predictor(fabric_type, condition, age_months, purchase_price, months_left):
    sc = SCARCITY_MULT.get(fabric_type, 1.0)
    cs = COND_SCORE.get(condition, 0.35)
    ad = round(np.exp(-0.15 * (age_months / 12)), 4)
    rv = round(purchase_price * sc * cs * ad, 2)
    rp = min(100.0, round((rv / max(1, purchase_price)) * 100, 1))
    if age_months <= 6 and sc >= 1.20:
        t, tn = "🕰️ Hold — Value may still appreciate", "Wait 6–12 months; let the item settle into its best resale window."
    elif age_months <= 24 and condition == "Good" and sc >= 1.10:
        t, tn = "📈 Sell Now — You're at peak resale value", f"Selling now could recover ~{rp:.0f}% of your purchase price."
    elif condition == "Good" and sc >= 1.0 and months_left >= 12:
        t, tn = "⏳ Sell Soon — Value will decline with age", "You have 6–12 months before significant value erosion begins."
    elif condition in ("Worn","Damaged") or rp < 10:
        t, tn = "🗑️ Liquidate / Donate — Below resale threshold", "Value is too low for formal resale. Donate, upcycle, or recycle."
    else:
        t, tn = "🔄 Neutral — Hold and use", "Resale value exists but not urgently at risk. Continue using."
    pl = ("Vestiaire Collective, The RealReal, eBay (luxury)" if sc >= 1.20
          else "Depop, Vinted, ThredUp, Facebook Marketplace" if sc >= 1.0
          else "Charity shops, local swaps, or fabric recycling")
    return {"resale_value":rv,"resale_pct":rp,"scarcity_mult":sc,"condition_score":cs,
            "age_decay":ad,"timing":t,"timing_note":tn,"platforms":pl}

# ─────────────────────────────────────────────────────────────────
# FEATURE COMPUTE FUNCTIONS (1–6)
# ─────────────────────────────────────────────────────────────────
def compute_upf(fabric):
    s = UPF_SCORES.get(fabric, 20)
    lbl = ("⭐ Excellent (UPF 50+)" if s >= 50 else "✅ Very Good (UPF 40–49)" if s >= 40
           else "🟡 Good (UPF 25–39)" if s >= 25 else "🟠 Moderate (UPF 15–24)" if s >= 15 else "🔴 Minimal (<15)")
    return s, lbl

def compute_allergen_risk(fabric, skin_type):
    score = min(10.0, round(FABRIC_ALLERGEN_BASE.get(fabric, 5) * SKIN_SENSITIVITY.get(skin_type, 1.0), 1))
    adv = ("🟢 Minimal risk" if score <= 2 else "🟡 Low risk" if score <= 4
           else "🟠 Moderate risk" if score <= 6 else "🔴 High risk" if score <= 8 else "⛔ Very high risk")
    return score, adv

def compute_mmi(fabric):
    w = WICKING_SCORE.get(fabric, 5); b = BREATHABILITY_SCORE.get(fabric, 5)
    mmi = round(w * 0.55 + b * 0.45, 1)
    cat = ("💧 Elite Performance" if mmi >= 8.5 else "✅ High Performance" if mmi >= 7.0
           else "🟡 Moderate" if mmi >= 5.5 else "🟠 Low" if mmi >= 3.5 else "🔴 Poor")
    return mmi, w, b, cat

def compute_longevity(fabric, age_months, usage_monthly, wash_count):
    ml = FABRIC_MAX_LIFE.get(fabric, 48)
    eff = age_months + max(0, (usage_monthly - 10)) * 0.3 + max(0, wash_count - age_months * (usage_monthly / 2)) * 0.05
    rem = max(0, round(ml - eff, 1)); pct = min(100, round((eff / ml) * 100, 1))
    sts = ("🟢 Excellent — long life ahead" if rem >= 24 else "🟡 Good — over a year remaining" if rem >= 12
           else "🟠 Aging — approaching end of life" if rem >= 6 else "🔴 Near end — plan replacement" if rem > 0 else "⛔ Life exceeded")
    return rem, pct, ml, sts

def compute_static_friction(fabric):
    s = STATIC_SCORE.get(fabric, 5); f = FRICTION_SCORE.get(fabric, 5)
    sl = "🔴 High" if s >= 7 else "🟡 Moderate" if s >= 4 else "🟢 Low"
    fl = "🔴 High" if f >= 7 else "🟡 Moderate" if f >= 4 else "🟢 Low"
    return s, f, sl, fl

def compute_carbon(fabric, gw=None):
    fi = FIBER_INTENSITY.get(fabric, 5.0)
    wu = gw if gw else GARMENT_WEIGHT_KG.get(fabric, 0.35)
    gs = round(fi * wu, 3); dy = DYEING_SURCHARGE.get(fabric, 0.0)
    return round(gs + dy, 2), fi, wu, dy, gs

def compute_eco_score(fabric, carbon_total, months_left, age_months, usage_monthly, wash_count):
    cp = 25 if carbon_total < 2 else 20 if carbon_total < 5 else 15 if carbon_total < 12 else 10 if carbon_total < 30 else 5
    sust = {"Cotton (Organic Cotton)","Organic Cotton","Bamboo Fabric","Tencel (Lyocell)","Tencel","Linen","Hemp Fabric","Recycled Wool","Cotton (Recycled)","Chambray","Cotton Blends"}
    anim = {"Cashmere","Silk","Heavy Wool","Heavy Wool (Tweed/Melton)","Merino Wool","Wool (Merino/Lambswool)","Lightweight Wool (Merino)","Down (Goose)","Down (Goose/Duck)"}
    synt = {"Polyester","Polyester Blend","Polyester (Moisture-wicking)","Polyester Insulated Fabrics","Nylon","Microfiber","Spandex","Spandex Blend","Spandex Blends","Fleece","Faux Fur","Shearling / Faux Fur","Gore-Tex"}
    op = 25 if fabric in sust else 10 if fabric in anim else 15 if fabric in synt else 20
    lp = 25 if months_left >= 24 else 20 if months_left >= 12 else 15 if months_left >= 6 else 10 if months_left > 0 else 5
    we = max(0, 10 - (wash_count / (age_months + 1)))
    wp = 25 if we >= 7 else 20 if we >= 5 else 15 if we >= 3 else 10
    return cp + op + lp + wp, cp, op, lp, wp

# ─────────────────────────────────────────────────────────────────
# DATA LOADING — CHUNKED FOR LARGE FILES (~200 MB)
# ─────────────────────────────────────────────────────────────────
USAGE_FREQ_MAP = {"Daily":30,"Weekly":4,"Bi-Weekly":2,"Monthly":1,"Occasional":0.5}
WEATHER_NORM   = {"Scorching Summer":"Scorching / Peak Summer","Scorching / Peak Summer":"Scorching / Peak Summer",
                  "Humid / Monsoon":"Humid / Monsoon","Transitional":"Transitional / Mild",
                  "Transitional / Mild":"Transitional / Mild","Crisp / Early Winter":"Crisp / Early Winter",
                  "Frigid / Deep Winter":"Frigid / Deep Winter"}
SKIN_NORM      = {"Oily":"Oily / Acne-Prone"}

FEATURES     = ["Fabric Type","Weather Category","Skin Type",
                "Usage Frequently (Monthly)","Age (Months)","Wash Count","Wear Intensity","Wash Ratio"]
CAT_FEATURES = ["Fabric Type","Weather Category","Skin Type"]
NUM_FEATURES = ["Usage Frequently (Monthly)","Age (Months)","Wash Count","Wear Intensity","Wash Ratio"]

def build_preprocessor():
    return ColumnTransformer([
        ("cat", Pipeline([("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), CAT_FEATURES),
        ("num", Pipeline([("scaler", StandardScaler())]), NUM_FEATURES),
    ])

def _read_csv_chunked(file_bytes, chunk_size=50_000):
    """Memory-safe chunked read — handles files up to ~200 MB."""
    try:
        chunks = []
        for chunk in pd.read_csv(BytesIO(file_bytes), chunksize=chunk_size,
                                 low_memory=True, dtype=str):
            chunks.append(chunk)
            gc.collect()
        return pd.concat(chunks, ignore_index=True)
    except Exception as e:
        st.warning(f"⚠️ Chunked read failed ({e}), trying single-pass read…")
        return pd.read_csv(BytesIO(file_bytes), low_memory=False, dtype=str)

def _engineer(df):
    for alias, canon in [("Garment Age (Months)","Age (Months)"),("Product Age (Months)","Age (Months)")]:
        if alias in df.columns and "Age (Months)" not in df.columns:
            df.rename(columns={alias: "Age (Months)"}, inplace=True)
    if "Usage Frequency" in df.columns and "Usage Frequently (Monthly)" not in df.columns:
        df["Usage Frequently (Monthly)"] = df["Usage Frequency"].map(USAGE_FREQ_MAP).fillna(4)
    for col, default in [("Age (Months)",12),("Usage Frequently (Monthly)",4),("Wash Count",20)]:
        df[col] = pd.to_numeric(df.get(col, default), errors="coerce").fillna(default)
    if "Weather Category" in df.columns:
        df["Weather Category"] = df["Weather Category"].map(WEATHER_NORM).fillna(df["Weather Category"])
    if "Skin Type" in df.columns:
        df["Skin Type"] = df["Skin Type"].replace(SKIN_NORM)
    if "Condition" not in df.columns:
        df["Condition"] = "Good"
    df["Condition"] = df["Condition"].fillna("Good")
    df["Comfort Score"]  = df.apply(
        lambda r: np.random.uniform(7.5, 10.0)
        if r.get("Fabric Type","") in WEATHER_FABRICS.get(r.get("Weather Category",""),{}).get("fabrics",[])
        else np.random.uniform(3.0, 6.5), axis=1)
    df["Carbon Score"]   = df["Fabric Type"].apply(lambda f: compute_carbon(str(f))[0])
    df["Wear Intensity"] = df["Usage Frequently (Monthly)"] * df["Age (Months)"]
    df["Wash Ratio"]     = df["Wash Count"] / (df["Age (Months)"] + 1)
    np.random.seed(42); n = len(df)
    base = np.random.randint(24, 84, size=n).astype(float)
    for fab, mod in [("Cashmere",-12),("Heavy Wool",12),("Heavy Wool (Tweed/Melton)",12),
                     ("Merino Wool",6),("Organic Cotton",8),("Cotton (Organic Cotton)",8),
                     ("Hemp Fabric",10),("Faux Fur",-8),("Shearling / Faux Fur",-8)]:
        base[df["Fabric Type"] == fab] += mod
    base -= df["Usage Frequently (Monthly)"].values * 0.5
    base -= df["Wash Count"].values * 0.1
    base += df["Condition"].map({"Good":0,"Worn":-12,"Damaged":-24}).fillna(0).values
    df["Months Until Next Damage"] = np.clip(base - df["Age (Months)"].values, 1, None)
    df["Months Until Next Damage"] += np.random.randint(-5, 5, size=n)
    df["Months Until Next Damage"] = df["Months Until Next Damage"].clip(lower=1)
    return df

# NOTE: cache key is a STRING (hash), never raw bytes — fixes @st.cache_resource crash
@st.cache_data(max_entries=2, show_spinner=False)
def load_and_engineer(cache_key: str, file_bytes=None):
    dfs = []
    if file_bytes is not None:
        dfs.append(_read_csv_chunked(file_bytes))
    dfs.append(pd.read_csv(StringIO(RAW_CSV_FALLBACK)))
    df = pd.concat(dfs, ignore_index=True)
    return _engineer(df)

@st.cache_resource(max_entries=2, show_spinner=False)
def train_models(cache_key: str, file_bytes=None):
    """cache_key must be a string; raw bytes are NOT hashable by st.cache_resource."""
    df = load_and_engineer(cache_key, file_bytes)
    le = LabelEncoder()
    X  = df[FEATURES]
    yc = le.fit_transform(df["Condition"])
    Xtr,Xte,yc_tr,yc_te,yco_tr,yco_te,yca_tr,yca_te,yli_tr,yli_te = train_test_split(
        X, yc, df["Comfort Score"], df["Carbon Score"], df["Months Until Next Damage"],
        test_size=0.2, random_state=42, stratify=yc)

    def p_clf(): return Pipeline([("pre",build_preprocessor()),("clf",RandomForestClassifier(n_estimators=200,max_depth=8,random_state=42))])
    def p_reg(): return Pipeline([("pre",build_preprocessor()),("reg",GradientBoostingRegressor(n_estimators=150,max_depth=4,random_state=42))])

    clf = p_clf(); clf.fit(Xtr, yc_tr);          acc  = accuracy_score(yc_te, clf.predict(Xte))
    rc  = p_reg(); rc.fit(Xtr, yco_tr);          mc   = mean_absolute_error(yco_te, rc.predict(Xte))
    rca = p_reg(); rca.fit(Xtr, yca_tr);         mca  = mean_absolute_error(yca_te, rca.predict(Xte))
    rl  = p_reg(); rl.fit(Xtr, yli_tr);          ml   = mean_absolute_error(yli_te, rl.predict(Xte))

    metrics = {"condition_accuracy":acc,"comfort_mae":mc,"carbon_mae":mca,"lifespan_mae":ml,
               "train_size":len(Xtr),"test_size":len(Xte),"total_records":len(df),"classes":list(le.classes_)}
    return clf, rc, rca, rl, le, metrics, df

# ─────────────────────────────────────────────────────────────────
# MASTER PREDICT  ← THIS WAS THE MISSING def LINE
# ─────────────────────────────────────────────────────────────────
def predict(fabric_type, weather_category, skin_type,
            usage_monthly, age_months, wash_count,
            garment_weight_kg, purchase_price,
            clf, reg_comfort, label_enc):

    row = pd.DataFrame([{
        "Fabric Type":fabric_type, "Weather Category":weather_category,
        "Skin Type":skin_type, "Usage Frequently (Monthly)":usage_monthly,
        "Age (Months)":age_months, "Wash Count":wash_count,
        "Wear Intensity":usage_monthly * age_months,
        "Wash Ratio":wash_count / (age_months + 1),
    }])

    cond_enc  = clf.predict(row)[0]
    condition = label_enc.inverse_transform([cond_enc])[0]
    confidence= round(float(max(clf.predict_proba(row)[0])) * 100, 1)
    comfort   = round(float(reg_comfort.predict(row)[0]), 2)

    # ── Features 1–6 ──────────────────────────────────────────
    carbon_total, fiber_score, weight_used, dyeing, garment_score = compute_carbon(fabric_type, garment_weight_kg)
    upf_score,   upf_label                  = compute_upf(fabric_type)
    allergen_score, allergen_advisory        = compute_allergen_risk(fabric_type, skin_type)
    mmi, wick, breath, mmi_category          = compute_mmi(fabric_type)
    months_left, pct_used, max_life, l_status= compute_longevity(fabric_type, age_months, usage_monthly, wash_count)
    static, friction, s_lbl, f_lbl           = compute_static_friction(fabric_type)
    eco_score, cp, op, lp, wp                = compute_eco_score(fabric_type, carbon_total, months_left, age_months, usage_monthly, wash_count)

    # Action
    if condition == "Good":
        action, action_reason = "✅ No Action Needed", "Your fashion product is in excellent condition."
    elif condition == "Damaged":
        action, action_reason = (("🔴 Replace", f"Critical damage after {age_months} months / {wash_count} washes. Repair not cost-effective.")
                                  if age_months > 48 or wash_count > 80
                                  else ("🟡 Repair", "Damage is repairable. Visit a tailor or use a fabric repair kit."))
    else:
        action, action_reason = (("🔴 Replace", f"Fashion product is {age_months} months old with {wash_count} washes. Time to replace.")
                                  if age_months > 36 or wash_count > 60
                                  else ("🟠 Monitor", "Condition is Worn but not critical. Monitor after next 5 uses."))

    # Labels
    carbon_label = ("🟢 Very Low" if carbon_total < 2 else "🟡 Low" if carbon_total < 5
                    else "🟠 Moderate" if carbon_total < 12 else "🔴 High" if carbon_total < 30 else "⛔ Very High")
    eco_rating   = ("🌟 Platinum" if eco_score >= 90 else "✅ Gold" if eco_score >= 75
                    else "🟡 Silver" if eco_score >= 60 else "🟠 Bronze" if eco_score >= 45 else "🔴 Needs Improvement")

    # ── Features 7–11 ─────────────────────────────────────────
    cpw_r    = _ai_cpw_forecaster(purchase_price, usage_monthly, months_left, fabric_type, condition)
    mood_r   = _ai_mood_sync(fabric_type, weather_category)
    eol_r    = _ai_eol_pathing(fabric_type, months_left, condition)
    ocean_r  = _ai_ocean_impact(fabric_type, wash_count)
    resale_r = _ai_resale_predictor(fabric_type, condition, age_months, purchase_price, months_left)

    return {
        # ML
        "condition":condition, "confidence":confidence, "comfort":comfort,
        # Carbon
        "carbon_total":carbon_total, "carbon_label":carbon_label,
        "fiber_score":fiber_score, "weight_used":weight_used, "dyeing":dyeing, "garment_score":garment_score,
        # Action
        "action":action, "action_reason":action_reason,
        # Recs
        "weather_fabrics": WEATHER_FABRICS.get(weather_category, {}).get("fabrics", []),
        "skin_info": SKIN_FABRICS.get(skin_type, SKIN_FABRICS.get("Normal", {})),
        # Features 1–6
        "upf_score":upf_score, "upf_label":upf_label,
        "allergen_score":allergen_score, "allergen_advisory":allergen_advisory,
        "mmi":mmi, "wick":wick, "breath":breath, "mmi_category":mmi_category,
        "months_left":months_left, "pct_used":pct_used, "max_life":max_life, "longevity_status":l_status,
        "static":static, "friction":friction, "static_lbl":s_lbl, "friction_lbl":f_lbl,
        "eco_score":eco_score, "eco_rating":eco_rating,
        "eco_carbon_pts":cp, "eco_origin_pts":op, "eco_long_pts":lp, "eco_wash_pts":wp,
        # Features 7–11
        "cpw":cpw_r, "mood":mood_r, "eol":eol_r, "ocean":ocean_r, "resale":resale_r,
        "purchase_price":purchase_price,
    }

# ─────────────────────────────────────────────────────────────────
# PLOTLY HELPERS
# ─────────────────────────────────────────────────────────────────
_BG = "rgba(0,0,0,0)"; _FC = "#e8e4dc"; _GC = "rgba(42,42,56,0.8)"

def gauge_chart(value, max_val, title, color="#c9a96e", show_number=True):
    fig = go.Figure(go.Indicator(
        mode="gauge+number" if show_number else "gauge", value=value,
        number={"font":{"color":_FC,"size":26,"family":"DM Sans"}},
        title={"text":title,"font":{"color":"#8a8699","size":11,"family":"DM Sans"}},
        gauge={"axis":{"range":[0,max_val],"tickcolor":"#8a8699","tickfont":{"size":9}},
               "bar":{"color":color,"thickness":.35},"bgcolor":"#16161f","borderwidth":0,
               "steps":[{"range":[0,max_val*.33],"color":"rgba(42,42,56,.5)"},
                        {"range":[max_val*.33,max_val*.66],"color":"rgba(42,42,56,.3)"},
                        {"range":[max_val*.66,max_val],"color":"rgba(42,42,56,.1)"}]}))
    fig.update_layout(paper_bgcolor=_BG,plot_bgcolor=_BG,
                      margin=dict(l=20,r=20,t=50,b=10),height=175,
                      font={"family":"DM Sans","color":_FC})
    return fig

def radar_chart(cats, vals):
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=vals+[vals[0]],theta=cats+[cats[0]],fill="toself",
                                  fillcolor="rgba(201,169,110,.15)",line=dict(color="#c9a96e",width=2)))
    fig.update_layout(polar=dict(bgcolor="rgba(22,22,31,.8)",
                                 radialaxis=dict(visible=True,range=[0,10],tickfont=dict(size=8,color="#8a8699"),gridcolor=_GC,linecolor=_GC),
                                 angularaxis=dict(tickfont=dict(size=10,color=_FC),gridcolor=_GC)),
                      paper_bgcolor=_BG,margin=dict(l=40,r=40,t=40,b=40),height=280,showlegend=False,
                      font={"family":"DM Sans","color":_FC})
    return fig

def bar_chart_eco(labels, values, colors):
    fig = go.Figure(go.Bar(x=labels,y=values,marker_color=colors,
                           text=values,textposition="outside",textfont=dict(color=_FC,size=11)))
    fig.update_layout(paper_bgcolor=_BG,plot_bgcolor=_BG,margin=dict(l=10,r=10,t=20,b=10),height=210,
                      yaxis=dict(range=[0,30],gridcolor=_GC,tickfont=dict(color="#8a8699")),
                      xaxis=dict(tickfont=dict(color=_FC)),font={"family":"DM Sans"},bargap=.4)
    return fig

# ─────────────────────────────────────────────────────────────────
# TINY HTML HELPERS
# ─────────────────────────────────────────────────────────────────
def pbar(pct, cls="progress-fill-good"):
    return f'<div class="progress-container"><div class="progress-fill {cls}" style="width:{min(100,max(0,pct))}%"></div></div>'

def irow(label, val):
    return f'<div class="info-row"><span class="info-row-label">{label}</span><span class="info-row-value">{val}</span></div>'

def rbox(css, label, text):
    return f'<div class="{css}"><div class="rec-label">{label}</div><div class="rec-text">{text}</div></div>'

# ─────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────
def main():
    # ── Sidebar: upload ────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 📂 Upload Training Data")
        uploaded_csv = st.file_uploader(
            "Upload CSV (up to ~200 MB)",
            type=["csv"],
            help="Large files are read in 50 k-row chunks for memory safety.")
        file_bytes  = None
        cache_key   = "fallback"
        if uploaded_csv is not None:
            file_bytes = uploaded_csv.read()
            # Use first-4KB hash as string cache key — bytes are NOT hashable by st.cache_resource
            cache_key  = str(hash(file_bytes[:4096]))
            size_mb    = len(file_bytes) / 1_048_576
            st.success(f"✅ **{uploaded_csv.name}** ({size_mb:.1f} MB)")
        st.markdown("---")

    # ── Train ──────────────────────────────────────────────────
    with st.spinner("🔧 Training ClosetCore…"):
        clf, reg_comfort, reg_carbon, reg_lifespan, label_enc, metrics, df = \
            train_models(cache_key, file_bytes)

    # ── Hero ───────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-header">
        <div class="hero-title">🧥 <span>ClosetCore</span></div>
        <div class="hero-subtitle">AI-Powered Sustainable Wardrobe Intelligence System</div>
        <div class="hero-badge">v3.0 — 11 Features · ML + Rule-based AI · Large Dataset Ready</div>
    </div>""", unsafe_allow_html=True)

    # ── Model banner ───────────────────────────────────────────
    b1, b2, b3, b4 = st.columns(4)
    for col, t, v, s, css in [
        (b1,"📊 Training Records", f"{metrics['total_records']:,}", "Combined dataset",    "result-card result-card-accent"),
        (b2,"🎯 Model Accuracy",   f"{metrics['condition_accuracy']*100:.1f}%","Condition classifier","result-card result-card-purple"),
        (b3,"🌡️ Comfort MAE",     f"{metrics['comfort_mae']:.2f}",    "Mean abs error",  "result-card result-card-green"),
        (b4,"⏳ Lifespan MAE",    f"{metrics['lifespan_mae']:.1f}",  "Months, MAE",      "result-card result-card-accent"),
    ]:
        col.markdown(f'<div class="{css}"><div class="card-title">{t}</div>'
                     f'<div class="card-value">{v}</div><div class="card-sub">{s}</div></div>',
                     unsafe_allow_html=True)

    st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)

    # ── Sidebar: inputs ────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 👕 Garment Profile")
        st.markdown("<div class='sidebar-label'>Fabric Type</div>", unsafe_allow_html=True)
        all_fabrics = sorted(df["Fabric Type"].dropna().astype(str).unique().tolist())
        fabric_type = st.selectbox("", all_fabrics, label_visibility="collapsed")

        st.markdown("<div class='sidebar-label'>Weather Category</div>", unsafe_allow_html=True)
        weather_category = st.selectbox(" ",
            ["Scorching / Peak Summer","Humid / Monsoon","Transitional / Mild",
             "Crisp / Early Winter","Frigid / Deep Winter"], label_visibility="collapsed")

        st.markdown("<div class='sidebar-label'>Skin Type</div>", unsafe_allow_html=True)
        skin_type = st.selectbox("  ",
            ["Sensitive","Oily / Acne-Prone","Dry","Normal","Allergy-Prone"],
            label_visibility="collapsed")

        st.markdown("---")
        st.markdown("### 📏 Garment Details")
        usage_monthly  = st.slider("🔁 Uses per month",  1, 60,  10)
        age_months     = st.slider("📅 Age (months)",    0, 120, 12)
        wash_count     = st.slider("🧼 Wash count",      0, 300, 30)
        default_wt     = GARMENT_WEIGHT_KG.get(fabric_type, 0.35)
        garment_weight = st.number_input(f"⚖️ Weight (kg) — default: {default_wt}",
                                         min_value=0.05, max_value=3.0, value=default_wt, step=0.05)
        st.markdown("---")
        st.markdown("### 💰 Financial")
        purchase_price = st.number_input("Purchase price (₹)", min_value=50.0, max_value=500000.0,
                                         value=1000.0, step=50.0)
        st.markdown("---")
        analyse_btn = st.button("✨ Analyse Fashion Product")
        st.markdown("---")
        st.markdown("### 📂 Dataset")
        st.markdown(f"- **Records:** {metrics['total_records']:,}")
        st.markdown(f"- **Fabrics:** {df['Fabric Type'].nunique()}")
        st.markdown(f"- **Train:** {metrics['train_size']:,}  |  **Test:** {metrics['test_size']:,}")
        st.markdown(f"- **Classes:** {', '.join(metrics['classes'])}")

    # ══════════════════════════════════════════════════════════
    # RESULTS
    # ══════════════════════════════════════════════════════════
    if analyse_btn:
        with st.spinner("🔮 Analysing your fashion product…"):
            r = predict(fabric_type, weather_category, skin_type,
                        usage_monthly, age_months, wash_count,
                        garment_weight, purchase_price,
                        clf, reg_comfort, label_enc)

        st.markdown("## 📋 Analysis Results")

        # KPI strip
        k1,k2,k3,k4,k5 = st.columns(5)
        cond_css = {"Good":"result-card-green","Worn":"result-card-accent","Damaged":"result-card-red"}.get(r["condition"],"")
        for col,t,v,s,css in [
            (k1,"🤖 Condition",   r["condition"],               f"{r['confidence']}% confidence",  f"result-card {cond_css}"),
            (k2,"😊 Comfort",     r["comfort"],                 "out of 10",                        "result-card result-card-purple"),
            (k3,"🌱 Eco Score",   r["eco_score"],               r["eco_rating"],                    "result-card result-card-green"),
            (k4,"🌍 Carbon",      f"{r['carbon_total']:.2f} kg",r["carbon_label"],                  "result-card result-card-accent"),
            (k5,"📅 Life Left",   f"{r['months_left']:.0f}",   "months remaining",                 "result-card result-card-purple"),
        ]:
            col.markdown(f'<div class="{css}"><div class="card-title">{t}</div>'
                         f'<div class="card-value-sm">{v}</div><div class="card-sub">{s}</div></div>',
                         unsafe_allow_html=True)

        # ── Tabs ────────────────────────────────────────────────
        tab1,tab2,tab3,tab4,tab5,tab6,tab7 = st.tabs([
            "🤖 ML Insights", "🌍 Carbon & Eco", "💧 Fabric Properties",
            "💰 CPW Financial", "🧘 Mood & EOL", "🌊 Ocean & Resale", "📊 Data Explorer"
        ])

        # ── TAB 1: ML INSIGHTS ──────────────────────────────────
        with tab1:
            cl, cr = st.columns(2)
            with cl:
                st.markdown("<div class='section-header'>🤖 ML Predictions</div>", unsafe_allow_html=True)
                st.plotly_chart(gauge_chart(r["comfort"], 10, "Comfort Score", "#7c6aff"), use_container_width=True)
                cats = ["UV Protection","Moisture Mgmt","Breathability","Longevity","Allergen Safety","Anti-Static"]
                vals = [r["upf_score"]/5, r["mmi"], r["breath"],
                        min(10, r["months_left"] / max(1, r["max_life"]/10)),
                        max(0, 10-r["allergen_score"]), max(0, 10-r["static"])]
                st.plotly_chart(radar_chart(cats, vals), use_container_width=True)
            with cr:
                st.markdown("<div class='section-header'>🧠 AI Decision</div>", unsafe_allow_html=True)
                a_css = ("rec-box-green" if "No Action" in r["action"]
                         else "rec-box-yellow" if r["action"] in ("🟡 Repair","🟠 Monitor")
                         else "rec-box-red")
                st.markdown(rbox(a_css, r["action"], r["action_reason"]), unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                pct = r["pct_used"]
                bc  = "progress-fill-good" if pct<50 else "progress-fill-warn" if pct<80 else "progress-fill-bad"
                st.markdown(f"""<div class="result-card">
                    <div class="card-title">📅 Fabric Longevity</div>
                    {pbar(pct, bc)}
                    <div style="display:flex;justify-content:space-between;margin-top:.3rem">
                        <span style="font-size:.8rem;color:#8a8699">Used: {pct}%</span>
                        <span style="font-size:.8rem;color:#8a8699">~{r['months_left']:.0f} / {r['max_life']} months</span>
                    </div>
                    <div class="card-sub" style="margin-top:.4rem">{r['longevity_status']}</div>
                </div>""", unsafe_allow_html=True)
                st.markdown(f"""<div class="result-card">
                    <div class="card-title">⚡ Static & Friction</div>
                    <div style="display:flex;gap:2rem;margin-top:.5rem">
                        <div>
                            <div class="card-sub">Static ({r['static']}/10)</div>
                            {pbar(r['static']*10, 'progress-fill-bad' if r['static']>=7 else 'progress-fill-warn' if r['static']>=4 else 'progress-fill-good')}
                            <div style="font-size:.85rem;margin-top:3px">{r['static_lbl']}</div>
                        </div>
                        <div>
                            <div class="card-sub">Friction ({r['friction']}/10)</div>
                            {pbar(r['friction']*10, 'progress-fill-bad' if r['friction']>=7 else 'progress-fill-warn' if r['friction']>=4 else 'progress-fill-good')}
                            <div style="font-size:.85rem;margin-top:3px">{r['friction_lbl']}</div>
                        </div>
                    </div>
                </div>""", unsafe_allow_html=True)

        # ── TAB 2: CARBON & ECO ─────────────────────────────────
        with tab2:
            cl, cr = st.columns(2)
            with cl:
                st.markdown("<div class='section-header'>🌍 Carbon Footprint</div>", unsafe_allow_html=True)
                st.plotly_chart(gauge_chart(r["carbon_total"], 30, "Total CO₂e (kg)", "#f05454", show_number=False), use_container_width=True)
                st.markdown(f"""<div class="result-card">
                    <div class="card-title">Cradle-to-Grave (2026 Standard)</div>
                    {irow("Fiber Intensity",   f"{r['fiber_score']:.2f} kg CO₂e/kg")}
                    {irow("Garment Weight",    f"{r['weight_used']:.2f} kg")}
                    {irow("Garment Score",     f"{r['garment_score']:.3f} kg CO₂e")}
                    {irow("Dyeing Surcharge",  f"+{r['dyeing']:.2f} kg CO₂e")}
                    {irow("Total Footprint",   f"<strong style='color:#c9a96e'>{r['carbon_total']:.2f} kg CO₂e</strong>")}
                    <div class="card-sub" style="margin-top:.6rem">
                        ≈ {int(r['carbon_total']/0.21)} km by car &nbsp;|&nbsp; {r['carbon_total']/255:.3f}× short-haul flights
                    </div>
                </div>""", unsafe_allow_html=True)
            with cr:
                st.markdown("<div class='section-header'>🌱 Eco Score Dimensions</div>", unsafe_allow_html=True)
                st.plotly_chart(bar_chart_eco(
                    ["🌍 Carbon","🌱 Origin","📅 Longevity","💧 Wash"],
                    [r["eco_carbon_pts"],r["eco_origin_pts"],r["eco_long_pts"],r["eco_wash_pts"]],
                    ["#f05454","#5ecfb1","#7c6aff","#c9a96e"]), use_container_width=True)
                st.markdown(f"""<div class="rec-box-gold">
                    <div class="rec-label" style="font-size:2rem;color:#c9a96e">{r['eco_score']} / 100</div>
                    <div class="rec-label">{r['eco_rating']}</div>
                    <div class="rec-text" style="margin-top:.5rem">
                        Carbon: {r['eco_carbon_pts']}/25 &nbsp;·&nbsp;
                        Origin: {r['eco_origin_pts']}/25 &nbsp;·&nbsp;
                        Longevity: {r['eco_long_pts']}/25 &nbsp;·&nbsp;
                        Wash: {r['eco_wash_pts']}/25
                    </div>
                </div>""", unsafe_allow_html=True)

        # ── TAB 3: FABRIC PROPERTIES ────────────────────────────
        with tab3:
            cl, cr = st.columns(2)
            with cl:
                st.markdown("<div class='section-header'>☀️ UV Protection</div>", unsafe_allow_html=True)
                st.plotly_chart(gauge_chart(r["upf_score"], 50, "UPF Score", "#f0b429", show_number=False), use_container_width=True)
                spf_note = ('<span style="color:#5ecfb1">✔️ Adequate UV protection.</span>'
                            if r["upf_score"] >= 25
                            else '<span style="color:#f0b429">⚠️ Limited UV — apply SPF 30+.</span>')
                st.markdown(f'<div class="result-card"><div class="card-title">UV Rating</div>'
                            f'<div class="card-value-sm">{r["upf_label"]}</div>'
                            f'<div class="card-sub" style="margin-top:.4rem">{spf_note}</div></div>',
                            unsafe_allow_html=True)
                st.markdown("<div class='section-header'>🌿 Allergen Risk</div>", unsafe_allow_html=True)
                al = "progress-fill-good" if r["allergen_score"]<=4 else "progress-fill-warn" if r["allergen_score"]<=7 else "progress-fill-bad"
                st.markdown(f'<div class="result-card"><div class="card-title">Risk Score — {r["allergen_score"]} / 10</div>'
                            f'{pbar(r["allergen_score"]*10, al)}'
                            f'<div class="card-sub" style="margin-top:.4rem">{r["allergen_advisory"]}</div></div>',
                            unsafe_allow_html=True)
            with cr:
                st.markdown("<div class='section-header'>💧 Moisture Management</div>", unsafe_allow_html=True)
                st.plotly_chart(gauge_chart(r["mmi"], 10, "MMI Score", "#5ecfb1", show_number=False), use_container_width=True)
                st.markdown(f"""<div class="result-card">
                    <div class="card-title">MMI — {r['mmi_category']}</div>
                    <div style="display:flex;gap:2rem;margin-top:.8rem">
                        <div><div class="card-sub">Wicking ({r['wick']}/10)</div>{pbar(r['wick']*10,'progress-fill-purple')}</div>
                        <div><div class="card-sub">Breathability ({r['breath']}/10)</div>{pbar(r['breath']*10,'progress-fill-teal')}</div>
                    </div>
                </div>""", unsafe_allow_html=True)
                st.markdown("<div class='section-header'>👗 Fabric Recommendations</div>", unsafe_allow_html=True)
                st.markdown(f"**For {weather_category}:**")
                for i, fab in enumerate(r["weather_fabrics"][:5], 1):
                    st.markdown(f'<div class="metric-chip" style="margin:3px 0">{"⭐ " if i==1 else ""}{i}. {fab}</div>', unsafe_allow_html=True)
                si = r["skin_info"]
                st.markdown(f"**For {skin_type} skin:**")
                for b in si.get("best",[])[:3]:
                    st.markdown(f'<div class="metric-chip" style="margin:3px 0;border-color:rgba(94,207,177,.35)">✅ {b}</div>', unsafe_allow_html=True)

        # ── TAB 4: CPW FINANCIAL (Feature 7) ───────────────────
        with tab4:
            cpw = r["cpw"]
            st.markdown("<div class='section-header'>💰 Cost-Per-Wear Financial Forecaster</div>", unsafe_allow_html=True)
            f1,f2,f3,f4 = st.columns(4)
            for col,t,v,s,css in [
                (f1,"₹ Cost Per Wear",     f"₹{cpw['cpw']:.2f}",              "per wear",                             "result-card result-card-accent"),
                (f2,"📈 Investment Score",  f"{cpw['investment_score']}",       "out of 100",                           "result-card result-card-purple"),
                (f3,"👗 Future Wears",      f"{cpw['total_future_wears']:,}",   "estimated remaining",                  "result-card result-card-green"),
                (f4,"💵 Value Remaining",   f"₹{cpw['value_remaining']:,.0f}",  f"of ₹{purchase_price:,.0f} purchase",  "result-card result-card-accent"),
            ]:
                col.markdown(f'<div class="{css}"><div class="card-title">{t}</div>'
                             f'<div class="card-value-sm">{v}</div><div class="card-sub">{s}</div></div>',
                             unsafe_allow_html=True)
            cl, cr = st.columns(2)
            with cl:
                inv = cpw["investment_score"]
                ic  = "progress-fill-good" if inv>=70 else "progress-fill-warn" if inv>=40 else "progress-fill-bad"
                st.markdown(f"""<div class="result-card">
                    <div class="card-title">Investment Quality</div>
                    <div class="card-value-sm">{cpw['classification']}</div>
                    {pbar(inv, ic)}
                    <div class="card-sub" style="margin-top:.5rem">{cpw['tag_detail']}</div>
                </div>""", unsafe_allow_html=True)
                st.markdown(f"""<div class="result-card">
                    <div class="card-title">Financial Breakdown</div>
                    {irow("Purchase Price",      f"₹{purchase_price:,.2f}")}
                    {irow("Cost Per Wear",        f"₹{cpw['cpw']:.2f} / wear")}
                    {irow("Break-even Wears",    f"{cpw['break_even_wears']} wears at ₹5/wear")}
                    {irow("Est. Future Wears",   f"{cpw['total_future_wears']:,}")}
                    {irow("Value Remaining",     f"₹{cpw['value_remaining']:,.2f}")}
                </div>""", unsafe_allow_html=True)
            with cr:
                fa_css = ("rec-box-green"  if "Keep" in cpw["financial_action"]
                          else "rec-box-yellow" if "Consider" in cpw["financial_action"]
                          else "rec-box-teal")
                st.markdown(rbox(fa_css, "💡 Financial Action", cpw["financial_action"]), unsafe_allow_html=True)
                st.markdown("""<div class="result-card" style="margin-top:1rem">
                    <div class="card-title">How CPW Works</div>
                    <div class="card-sub" style="line-height:1.8">
                        <strong>CPW = Purchase Price ÷ (Uses/Month × Months Remaining)</strong><br>
                        Low CPW = smart investment. High CPW = "Fast Fashion Trap".<br>
                        Extending garment life directly lowers CPW — best eco + financial outcome.
                    </div>
                </div>""", unsafe_allow_html=True)

        # ── TAB 5: MOOD-SYNC + EOL (Features 8 & 9) ────────────
        with tab5:
            mood = r["mood"]; eol = r["eol"]
            cl, cr = st.columns(2)
            with cl:
                st.markdown("<div class='section-header'>🧘 Psychographic Mood-Sync</div>", unsafe_allow_html=True)
                vibe = mood["daily_vibe"]
                vc   = "#5ecfb1" if vibe>=65 else "#f0b429" if vibe>=40 else "#f05454"
                st.plotly_chart(gauge_chart(vibe, 100, "Daily Vibe Score", vc), use_container_width=True)
                v_css = "rec-box-green" if vibe>=65 else "rec-box-yellow" if vibe>=40 else "rec-box-red"
                st.markdown(f"""<div class="{v_css}">
                    <div class="rec-label">{mood['vibe_label']}</div>
                    <div class="rec-text">
                        <strong>Trait:</strong> {mood['trait']}<br>
                        <strong>Vibe Boost:</strong> {'+' if mood['vibe_boost']>=0 else ''}{mood['vibe_boost']}%<br>
                        <strong>Fabric Group:</strong> {mood['fabric_group'].replace('_',' ').title()}<br><br>
                        {mood['description']}
                    </div>
                </div>""", unsafe_allow_html=True)
                st.markdown(rbox("rec-box-purple","💡 Recommendation", mood["vibe_tip"]), unsafe_allow_html=True)
                st.markdown("""<div class="result-card">
                    <div class="card-title">Science Behind Mood-Sync</div>
                    <div class="card-sub" style="line-height:1.8">
                        Based on <em>Enclothed Cognition</em> (Adam & Galinsky, 2012): the clothes you
                        wear physically affect psychological state and cognitive performance.
                    </div>
                </div>""", unsafe_allow_html=True)
            with cr:
                st.markdown("<div class='section-header'>♻️ End-of-Life Pathing</div>", unsafe_allow_html=True)
                u_css = ("rec-box-red"    if "Act Now" in eol["urgency"]
                         else "rec-box-yellow" if any(x in eol["urgency"] for x in ("Plan","On Radar"))
                         else "rec-box-green")
                st.markdown(rbox(u_css, eol["urgency"], eol["intermediate"]), unsafe_allow_html=True)
                st.markdown(f"""<div class="result-card" style="margin-top:1rem">
                    <div class="card-title">Digital Bin Label</div>
                    <div class="card-value-sm" style="color:#c9a96e;margin-bottom:.5rem">{eol['stream_label']}</div>
                    {irow("Next Life",     eol['next_life'])}
                    {irow("Method",        eol['method'])}
                    {irow("Partner Orgs",  eol['partner_orgs'])}
                </div>""", unsafe_allow_html=True)
                st.markdown(f"""<div class="result-card">
                    <div class="card-title">Guidance</div>
                    <div class="card-sub" style="line-height:1.8">{eol['guidance']}</div>
                    <div style="margin-top:.8rem;padding:.6rem;background:rgba(201,169,110,.07);border-radius:8px">
                        <div style="font-size:.8rem;color:#8a8699;margin-bottom:.3rem">CARE TIP</div>
                        <div class="card-sub">{eol['stream_tip']}</div>
                    </div>
                </div>""", unsafe_allow_html=True)

        # ── TAB 6: OCEAN HEALTH + RESALE (Features 10 & 11) ────
        with tab6:
            ocean = r["ocean"]; resale = r["resale"]
            cl, cr = st.columns(2)
            with cl:
                st.markdown("<div class='section-header'>🌊 Microplastic / Ocean Health</div>", unsafe_allow_html=True)
                if ocean["is_synthetic"]:
                    sp = min(100, (ocean["total_shed_g"] / 15) * 100)
                    sc = ("progress-fill-good" if ocean["total_shed_g"]<0.5
                          else "progress-fill-warn" if ocean["total_shed_g"]<5 else "progress-fill-bad")
                    st.markdown(f"""<div class="result-card">
                        <div class="card-title">Microplastic Shedding</div>
                        <div class="card-value-sm" style="color:#f05454">{ocean['shed_mg_per_wash']} mg / wash</div>
                        {pbar(sp, sc)}
                        <div style="display:flex;justify-content:space-between;margin-top:.3rem">
                            <span class="card-sub">Total shed: {ocean['total_shed_g']:.3f} g</span>
                            <span class="card-sub">Over {wash_count} washes</span>
                        </div>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(rbox("rec-box-green","🌿 Natural Fiber — Zero Microplastics",
                                     "This fabric sheds 0 mg of synthetic microplastics per wash. Ocean-friendly."),
                                unsafe_allow_html=True)
                fish_css = ("rec-box-green"  if "Safe" in ocean["fish_safety_rating"]
                            else "rec-box-yellow" if any(x in ocean["fish_safety_rating"] for x in ("Low","Moderate"))
                            else "rec-box-red")
                st.markdown(rbox(fish_css,
                                 f"🐟 Fish Safety Rating: {ocean['fish_safety_rating']}",
                                 ocean["fish_message"]), unsafe_allow_html=True)
                st.markdown(f"""<div class="result-card">
                    <div class="card-title">Ocean Context</div>
                    <div class="card-sub" style="line-height:1.8">{ocean['ocean_context']}</div>
                    <div style="margin-top:.8rem">
                        <div class="card-title">Wash Advice</div>
                        {''.join(f'<div class="card-sub" style="padding:.2rem 0">• {tip}</div>' for tip in ocean['wash_advice'])}
                    </div>
                </div>""", unsafe_allow_html=True)

            with cr:
                st.markdown("<div class='section-header'>📈 Resale Value Predictor</div>", unsafe_allow_html=True)
                rp   = min(100, resale["resale_pct"])
                rc   = "progress-fill-good" if rp>=50 else "progress-fill-warn" if rp>=20 else "progress-fill-bad"
                st.markdown(f"""<div class="result-card">
                    <div class="card-title">Estimated Resale Value</div>
                    <div class="card-value" style="color:#c9a96e">₹{resale['resale_value']:,.2f}</div>
                    <div class="card-sub">{resale['resale_pct']:.1f}% of original ₹{purchase_price:,.0f}</div>
                    {pbar(rp, rc)}
                </div>""", unsafe_allow_html=True)
                t_css = ("rec-box-green"  if any(x in resale["timing"] for x in ("Hold","Sell Now"))
                         else "rec-box-yellow" if any(x in resale["timing"] for x in ("Soon","Neutral"))
                         else "rec-box-red")
                st.markdown(rbox(t_css, resale["timing"], resale["timing_note"]), unsafe_allow_html=True)
                st.markdown(f"""<div class="result-card">
                    <div class="card-title">Valuation Breakdown</div>
                    {irow("Original Price",        f"₹{purchase_price:,.2f}")}
                    {irow("Scarcity Multiplier",   f"{resale['scarcity_mult']:.2f}×")}
                    {irow("Condition Factor",       f"{resale['condition_score']:.2f}")}
                    {irow("Age Decay (e⁻⁰·¹⁵ˣ)",  f"{resale['age_decay']:.4f}")}
                    {irow("Est. Resale Value",      f"<strong style='color:#c9a96e'>₹{resale['resale_value']:,.2f}</strong>")}
                    {irow("Best Platforms",         resale['platforms'])}
                </div>""", unsafe_allow_html=True)

        # ── TAB 7: DATA EXPLORER ────────────────────────────────
        with tab7:
            st.markdown("<div class='section-header'>📊 Dataset Explorer</div>", unsafe_allow_html=True)
            dc1, dc2 = st.columns(2)
            with dc1:
                cc = df["Condition"].value_counts()
                fig = go.Figure(go.Pie(labels=cc.index,values=cc.values,hole=.55,
                                       marker_colors=["#5ecfb1","#c9a96e","#f05454"],textfont=dict(color=_FC)))
                fig.update_layout(title=dict(text="Condition Distribution",font=dict(color=_FC,size=13)),
                                  paper_bgcolor=_BG,font=dict(color=_FC,family="DM Sans"),
                                  legend=dict(font=dict(color=_FC)),margin=dict(l=20,r=20,t=50,b=20),height=260)
                st.plotly_chart(fig, use_container_width=True)
            with dc2:
                tf = df["Fabric Type"].value_counts().head(10)
                fig2 = go.Figure(go.Bar(x=tf.values,y=tf.index,orientation="h",marker_color="#7c6aff",
                                        text=tf.values,textposition="outside",textfont=dict(color=_FC,size=10)))
                fig2.update_layout(title=dict(text="Top 10 Fabrics",font=dict(color=_FC,size=13)),
                                   paper_bgcolor=_BG,plot_bgcolor=_BG,
                                   xaxis=dict(gridcolor=_GC,tickfont=dict(color="#8a8699")),
                                   yaxis=dict(tickfont=dict(color=_FC)),font=dict(color=_FC,family="DM Sans"),
                                   margin=dict(l=20,r=60,t=50,b=20),height=260)
                st.plotly_chart(fig2, use_container_width=True)
            wc = df["Weather Category"].value_counts()
            fig3 = go.Figure(go.Bar(x=wc.index,y=wc.values,
                                    marker_color=["#f05454","#5ecfb1","#c9a96e","#7c6aff","#f0b429"],
                                    text=wc.values,textposition="outside",textfont=dict(color=_FC)))
            fig3.update_layout(title=dict(text="Records by Weather Category",font=dict(color=_FC,size=13)),
                               paper_bgcolor=_BG,plot_bgcolor=_BG,
                               xaxis=dict(tickfont=dict(color=_FC,size=10)),
                               yaxis=dict(gridcolor=_GC,tickfont=dict(color="#8a8699")),
                               font=dict(color=_FC,family="DM Sans"),
                               margin=dict(l=20,r=20,t=50,b=80),height=260)
            st.plotly_chart(fig3, use_container_width=True)
            with st.expander("🔍 View Raw Dataset Sample (first 100 rows)"):
                st.dataframe(df.head(100), use_container_width=True)

    # ── Welcome screen ────────────────────────────────────────
    else:
        st.markdown("""
        <div class="result-card" style="text-align:center;padding:3rem 2rem;background:linear-gradient(135deg,#16161f,#1c1c28)">
            <div style="font-size:4rem;margin-bottom:1rem">🧥</div>
            <div class="section-header" style="justify-content:center;font-size:1.5rem">
                Your ClosetCore Advisor is Ready
            </div>
            <div style="color:#8a8699;max-width:560px;margin:0 auto;line-height:1.9">
                Fill in your garment details in the <strong style="color:#c9a96e">sidebar</strong>
                and click <strong style="color:#c9a96e">✨ Analyse Fashion Product</strong>.
            </div>
            <div class="metric-row" style="justify-content:center;margin-top:2rem;flex-wrap:wrap">
                <div class="metric-chip">🤖 ML Condition</div>
                <div class="metric-chip">🌍 Carbon Footprint</div>
                <div class="metric-chip">☀️ UV Protection</div>
                <div class="metric-chip">💧 Moisture Mgmt</div>
                <div class="metric-chip">🌿 Allergen Risk</div>
                <div class="metric-chip">📅 Longevity</div>
                <div class="metric-chip">⚡ Static & Friction</div>
                <div class="metric-chip">🌱 Eco Score</div>
                <div class="metric-chip">💰 CPW Forecaster</div>
                <div class="metric-chip">🧘 Mood-Sync</div>
                <div class="metric-chip">♻️ EOL Pathing</div>
                <div class="metric-chip">🌊 Microplastics</div>
                <div class="metric-chip">📈 Resale Value</div>
            </div>
        </div>""", unsafe_allow_html=True)
        st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)
        st.markdown("### 📊 Quick Dataset Overview")
        oc1, oc2, oc3 = st.columns(3)
        cc = df["Condition"].value_counts()
        fig_c = go.Figure(go.Pie(labels=cc.index,values=cc.values,hole=.5,marker_colors=["#5ecfb1","#c9a96e","#f05454"]))
        fig_c.update_layout(paper_bgcolor=_BG,font=dict(color=_FC,family="DM Sans"),legend=dict(font=dict(color=_FC)),
                            margin=dict(l=10,r=10,t=30,b=10),height=220,title=dict(text="Condition Split",font=dict(color=_FC)))
        oc1.plotly_chart(fig_c, use_container_width=True)
        wc2 = df["Weather Category"].value_counts()
        fig_w = go.Figure(go.Bar(x=wc2.values,y=wc2.index,orientation="h",marker_color="#7c6aff"))
        fig_w.update_layout(paper_bgcolor=_BG,plot_bgcolor=_BG,font=dict(color=_FC,family="DM Sans"),
                            xaxis=dict(gridcolor=_GC,tickfont=dict(color="#8a8699")),
                            yaxis=dict(tickfont=dict(color=_FC,size=9)),
                            margin=dict(l=10,r=20,t=30,b=10),height=220,title=dict(text="By Weather",font=dict(color=_FC)))
        oc2.plotly_chart(fig_w, use_container_width=True)
        sc = df["Skin Type"].value_counts()
        fig_s = go.Figure(go.Bar(x=sc.index,y=sc.values,marker_color="#c9a96e"))
        fig_s.update_layout(paper_bgcolor=_BG,plot_bgcolor=_BG,font=dict(color=_FC,family="DM Sans"),
                            xaxis=dict(tickfont=dict(color=_FC,size=8)),
                            yaxis=dict(gridcolor=_GC,tickfont=dict(color="#8a8699")),
                            margin=dict(l=10,r=10,t=30,b=10),height=220,title=dict(text="By Skin Type",font=dict(color=_FC)))
        oc3.plotly_chart(fig_s, use_container_width=True)


if __name__ == "__main__":
    main()