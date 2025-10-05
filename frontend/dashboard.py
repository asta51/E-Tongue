import streamlit as st
import pandas as pd
import requests
import plotly.graph_objects as go
import plotly.express as px
from streamlit_autorefresh import st_autorefresh

# --- Configuration ---
st.set_page_config(layout="wide", page_title="E-Tongue Dashboard")
API_URL = "http://127.0.0.1:5000"
TASTE_CATEGORIES = ['Sweet', 'Sour', 'Salty', 'Bitter', 'Umami']

# --- Helper Functions ---
def fetch_historical_data():
    """Fetches historical data from the backend API."""
    try:
        response = requests.get(f"{API_URL}/sensor-data")
        response.raise_for_status()
        df = pd.DataFrame(response.json())
        if not df.empty:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except requests.exceptions.RequestException:
        return pd.DataFrame()

# --- Visualization ---
def create_hexagon_chart(probabilities):
    """Creates the polar chart for taste profiles."""
    if not probabilities:
        probabilities = {cat: 0 for cat in TASTE_CATEGORIES}
    r_values = [probabilities.get(cat, 0) for cat in TASTE_CATEGORIES]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=r_values + [r_values[0]],
        theta=TASTE_CATEGORIES + [TASTE_CATEGORIES[0]],
        fill='toself', name='Taste Profile', line=dict(color='deepskyblue')
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1]), angularaxis=dict(tickfont_size=12)),
        showlegend=False, title="Taste Profile Visualization", template="plotly_dark"
    )
    return fig

# --- UI Layout ---
st.title("🧪 E-Tongue: AI-Powered Taste Detection System")

# --- Sidebar ---
with st.sidebar:
    st.header("🔬 Input & Control")
    
    st.subheader("Dashboard Refresh")
    if st.button("Refresh Now"):
        st.rerun()
    
    if st.checkbox("Enable Live Refresh (every 1s)", value=True):
        st_autorefresh(interval=1000, key="data_refresher")

    st.header("Manual Prediction")
    with st.form("manual_input_form"):
        avg_tds = st.number_input("Average TDS", value=400.0, format="%.2f")
        peak_tds = st.number_input("Peak TDS", value=450.0, format="%.2f")
        std_tds = st.number_input("Std Dev TDS", value=50.0, format="%.2f")
        avg_mq135 = st.number_input("Average MQ-135", value=500.0, format="%.2f")
        peak_mq135 = st.number_input("Peak MQ-135", value=560.0, format="%.2f")
        std_mq135 = st.number_input("Std Dev MQ-135", value=60.0, format="%.2f")
        submit_button = st.form_submit_button("Predict Taste")

    if submit_button:
        input_data = {
            "avg_tds": avg_tds, "peak_tds": peak_tds, "std_tds": std_tds,
            "avg_mq135": avg_mq135, "peak_mq135": peak_mq135, "std_mq135": std_mq135
        }
        prediction = requests.post(f"{API_URL}/predict", json=input_data).json()
        st.success(f"Prediction: {prediction['prediction']} (Confidence: {prediction['confidence']:.2%})")
        st.rerun()

# --- Main Dashboard Area ---
with st.spinner("Loading dashboard data..."):
    df_hist = fetch_historical_data()
    
    # --- FIX: Added logic to extract and display the confidence level ---
    if not df_hist.empty:
        latest_pred = df_hist.iloc[0]['prediction']
        latest_conf = df_hist.iloc[0]['confidence']
        st.metric("Latest Prediction", latest_pred, f"Confidence: {latest_conf:.2%}")
    else:
        latest_pred = "N/A"
        st.metric("Latest Prediction", latest_pred)


    # Hexagon Chart
    if not df_hist.empty:
        latest_probabilities = df_hist.iloc[0]['probabilities']
        st.plotly_chart(create_hexagon_chart(latest_probabilities), use_container_width=True)
    else:
        st.plotly_chart(create_hexagon_chart(None), use_container_width=True)

    # Historical Data Table and Chart
    st.subheader("📜 Historical Sensor Readings")
    if not df_hist.empty:
        display_df = df_hist.drop(columns=['probabilities'], errors='ignore')
        st.dataframe(display_df)
        
        st.subheader("📊 Prediction Trends Over Time")
        taste_counts = df_hist['prediction'].value_counts()
        fig_bar = px.bar(taste_counts,
                         x=taste_counts.index,
                         y=taste_counts.values,
                         labels={'x':'Taste', 'y':'Count'})
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info("No historical data available yet. Click 'Refresh Now' or enable live refresh.")
