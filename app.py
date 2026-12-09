import streamlit as st
import requests
import pandas as pd
import time
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# 1. PAGE SETUP & BLYNK API CONFIGURATION
# ==========================================
st.set_page_config(page_title="IoT Breast Pre-Screening ML", layout="wide")
st.title("🩺 IoT & ML Dual-Modal Breast Pre-Screening System")
st.markdown("**Live Blynk Cloud Telemetry + Random Forest Tissue Classifier**")

BLYNK_TOKEN = "TFFckrqLE_D1OTgCPQBwkdK_RC1QEaEW"
BLYNK_URL = f"https://blynk.cloud{BLYNK_TOKEN}&V0&V1"

# ==========================================
# 2. TRAIN RANDOM FOREST ML MODEL
# ==========================================
@st.cache_resource
def train_model():
    # Normal (0): Baseline Temp (28-32.5°C), Normal Contour Distance (6.8 - 8.5 cm)
    # Abnormal (1): Elevated Temp (>33.5°C), Raised Lump Closer to Sensor (4.0 - 6.0 cm)
    data = {
        'temp':  [28.5, 29.5, 30.5, 31.5, 32.2, 30.0,   34.0, 35.0, 36.0, 34.5, 37.0, 35.5],
        'dist':  [7.5,  7.2,  8.0,  6.9,  7.1,  7.8,    5.2,  4.8,  4.5,  5.5,  4.2,  5.0],
        'label': [0,    0,    0,    0,    0,    0,      1,    1,    1,    1,    1,    1]
    }
    df = pd.DataFrame(data)
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(df[['temp', 'dist']], df['label'])
    return clf

model = train_model()

# ==========================================
# 3. FETCH LIVE SENSOR DATA FROM BLYNK
# ==========================================
def get_blynk_data():
    try:
        res = requests.get(BLYNK_URL, timeout=3).json()
        temp = float(res.get("V0", 30.0))
        dist = float(res.get("V1", 7.5))
        return temp, dist, True
    except Exception:
        return 30.0, 7.5, False

temp, dist, connected = get_blynk_data()

# Run Machine Learning Prediction
sample = pd.DataFrame([[temp, dist]], columns=['temp', 'dist'])
pred = model.predict(sample)[0]
conf = model.predict_proba(sample)[0][pred] * 100

# ==========================================
# 4. DISPLAY DASHBOARD & 4-QUADRANT MAP
# ==========================================
col1, col2 = st.columns([1, 1.2])

with col1:
    st.subheader("📡 Live Sensor Readings (via Blynk)")
    if connected:
        st.success("Connected to NodeMCU via Blynk Cloud")
    else:
        st.warning("Waiting for NodeMCU online data (showing fallback values)")

    m1, m2 = st.columns(2)
    m1.metric(label="Thermal Sensor (V0)", value=f"{temp:.1f} °C")
    m2.metric(label="Contour Distance (V1)", value=f"{dist:.1f} cm")

    st.divider()
    st.subheader("🧠 Random Forest ML Diagnosis")
    if pred == 1:
        st.error(f"🚨 **ANOMALY DETECTED — CLINICAL CONSULTATION ADVISED**\n\nML Confidence: **{conf:.1f}%**")
    else:
        st.success(f"✅ **NORMAL TISSUE BASELINE**\n\nML Confidence: **{conf:.1f}%**")

with col2:
    st.subheader("🎯 Active Scan Quadrant Map (Upper-Outer Target)")
    uo_color = "#ff4d4d" if pred == 1 else "#4dff88"
    uo_text = "ANOMALY<br>FLAGGED" if pred == 1 else "NORMAL"

    quadrant_html = f"""
    <div style="display:grid; grid-template-columns: 1fr 1fr; gap:12px; max-width:360px; margin:auto; text-align:center; font-family:sans-serif; font-weight:bold;">
        <div style="background:{uo_color}; padding:45px 15px; border-radius:60px 10px 10px 10px; color:#111; border:3px solid #333;">
            UPPER-OUTER<br>(Active Scan)<br><br>{uo_text}
        </div>
        <div style="background:#4dff88; padding:45px 15px; border-radius:10px 60px 10px 10px; color:#111; border:2px solid #ccc;">
            UPPER-INNER<br><br>NORMAL
        </div>
        <div style="background:#4dff88; padding:45px 15px; border-radius:10px 10px 10px 60px; color:#111; border:2px solid #ccc;">
            LOWER-OUTER<br><br>NORMAL
        </div>
        <div style="background:#4dff88; padding:45px 15px; border-radius:10px 10px 60px 10px; color:#111; border:2px solid #ccc;">
            LOWER-INNER<br><br>NORMAL
        </div>
    </div>
    """
    st.markdown(quadrant_html, unsafe_allow_html=True)

# Auto-refresh every 2 seconds for live monitoring
time.sleep(2)
st.rerun()
