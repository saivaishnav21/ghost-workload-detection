# ============================
# Streamlit Dashboard — Ghost Workload Detector (Final Version)
# ============================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import time

st.set_page_config(page_title="Ghost Workload Detector", layout="wide")
st.title("👻 AI-Powered Ghost Workload Detection Dashboard")
st.markdown("Upload dataset or use default cleaned dataset. Detect ghosts, choose how many to remove, then confirm removal.")

# ----------------------------
# Load trained model
# ----------------------------
@st.cache_resource
def load_model():
    return joblib.load("ghost_detector.pkl")

model = load_model()
st.sidebar.success("Model loaded")

# ----------------------------
# Dataset: default or upload
# ----------------------------
st.sidebar.header("Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV (optional)", type=["csv"])
if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success("Custom dataset loaded")
    except Exception as e:
        st.sidebar.error(f"Error reading uploaded file: {e}")
        st.stop()
else:
    try:
        df = pd.read_csv("cleaned_ghost_workload_dataset (1).csv")
    except FileNotFoundError:
        st.error("Default dataset 'cleaned_ghost_workload_dataset.csv' not found in the app folder. Please upload a CSV.")
        st.stop()
    st.sidebar.info("Using default cleaned dataset")

st.subheader("Dataset preview")
st.dataframe(df.head())

# ----------------------------
# Validate required columns
# ----------------------------
required = ['cpu_usage', 'memory_usage', 'power_consumption', 'energy_efficiency']
missing = [c for c in required if c not in df.columns]
if missing:
    st.error(f"Missing required columns: {missing}. Please upload a CSV with these columns.")
    st.stop()

# Prepare feature dataframe (coerce numeric)
df_features = df[required].copy()
df_features = df_features.apply(pd.to_numeric, errors='coerce')
valid_idx = df_features.dropna().index
if len(valid_idx) < len(df):
    st.warning(f"{len(df) - len(valid_idx)} rows had invalid/missing numeric feature values and will be ignored for prediction.")

# working copy for predictions
if 'df_work' not in st.session_state:
    st.session_state['df_work'] = None
if 'detected' not in st.session_state:
    st.session_state['detected'] = False
if 'remove_pct' not in st.session_state:
    st.session_state['remove_pct'] = 100
if 'removed' not in st.session_state:
    st.session_state['removed'] = None
if 'mitigated_df' not in st.session_state:
    st.session_state['mitigated_df'] = None

df_work = df.loc[valid_idx].reset_index(drop=True).copy()
X = df_work[required].astype(float)

# ----------------------------
# Detect Ghost Workloads (button)
# ----------------------------
st.markdown("---")
st.subheader("🔎 Detect Ghost Workloads")

if st.button("🚀 Detect Ghost Workloads") or st.session_state['detected']:
    # If detection not yet done on this session, run and store
    if not st.session_state['detected']:
        proba = model.predict_proba(X)[:, 1]
        threshold = 0.55
        df_work['pred_prob_ghost'] = proba
        df_work['predicted_status'] = np.where(proba >= threshold, 'Ghost', 'Active')
        st.session_state['df_work'] = df_work
        st.session_state['detected'] = True
        # clear previous mitigation
        st.session_state['removed'] = None
        st.session_state['mitigated_df'] = None
    else:
        # reload from session
        df_work = st.session_state['df_work']

    # show summary & energy
    total_power_w = df_work['power_consumption'].sum()
    ghost_power_w = df_work.loc[df_work['predicted_status'] == 'Ghost', 'power_consumption'].sum()
    total_before_kwh = total_power_w / 1000.0
    ghost_before_kwh = ghost_power_w / 1000.0
    savings_pct = (ghost_power_w / total_power_w * 100) if total_power_w > 0 else 0.0

    st.write("### Prediction Summary")
    st.write(df_work['predicted_status'].value_counts())

    st.markdown("### 🔋 Energy Summary (assumes 1-hour sampling => convert W → kWh)")
    st.write(f"Total energy (kWh): **{total_before_kwh:,.2f} kWh**")
    st.write(f"Energy by predicted Ghosts (kWh): **{ghost_before_kwh:,.2f} kWh**")
    st.write(f"Potential savings if all predicted Ghosts removed: **{savings_pct:.2f}%**")
    st.caption("Note: kWh conversion assumes each row represents approx. one hour (illustrative).")

    # Plot energy by status
    fig, ax = plt.subplots(figsize=(6, 4))
    energy_by_status = df_work.groupby('predicted_status')['power_consumption'].sum() / 1000.0
    energy_by_status.plot(kind='bar', ax=ax, color=['#4cb5f5', '#ef476f'])
    ax.set_ylabel("Energy (kWh)")
    ax.set_title("Energy by Predicted Status")
    st.pyplot(fig)

    # mitigation UI
    st.markdown("---")
    st.subheader("🧹 Ghost Mitigation Simulator (Confirm to apply)")
    ghost_count = (df_work['predicted_status'] == 'Ghost').sum()
    st.write(f"Predicted Ghost count: **{ghost_count}**")

    # slider stored in session_state so changes persist across reruns
    st.session_state['remove_pct'] = st.slider(
        "Select percentage of predicted Ghost workloads to remove",
        0, 100, st.session_state['remove_pct'], step=5
    )
    st.write(f"Chosen removal percentage: **{st.session_state['remove_pct']}%**")

    # Confirm button
    if st.button("✅ Confirm Removal & Apply"):
        remove_pct = st.session_state['remove_pct']
        ghost_df = df_work[df_work['predicted_status'] == 'Ghost'].copy()
        active_df = df_work[df_work['predicted_status'] == 'Active'].copy()
        num_to_remove = int(len(ghost_df) * (remove_pct / 100.0))

        if num_to_remove > 0 and len(ghost_df) > 0:
            # remove highest-confidence ghosts first
            ghost_df_sorted = ghost_df.sort_values('pred_prob_ghost', ascending=False)
            removed = ghost_df_sorted.head(num_to_remove).copy()
            remaining_ghosts = ghost_df_sorted.tail(len(ghost_df_sorted) - num_to_remove).copy()
        else:
            removed = ghost_df.iloc[0:0].copy()
            remaining_ghosts = ghost_df.copy()

        mitigated_df = pd.concat([active_df, remaining_ghosts], axis=0).reset_index(drop=True)

        # store results in session_state
        st.session_state['removed'] = removed
        st.session_state['mitigated_df'] = mitigated_df

        # compute and display new energy
        total_after_w = mitigated_df['power_consumption'].sum()
        total_after_kwh = total_after_w / 1000.0
        total_before_kwh = total_power_w / 1000.0 if 'total_power_w' in locals() else (df_work['power_consumption'].sum()/1000.0)
        savings_after_pct = ((df_work['power_consumption'].sum() - total_after_w) / df_work['power_consumption'].sum() * 100) if df_work['power_consumption'].sum() > 0 else 0.0

        st.success(f"Removed {len(removed)} Ghost workloads ({remove_pct}%).")
        st.write(f"New total energy: **{total_after_kwh:,.2f} kWh**")
        st.write(f"Estimated savings after removal: **{savings_after_pct:.2f}%**")

        # Before vs After plot
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.bar(['Before (kWh)', 'After (kWh)'], [total_before_kwh, total_after_kwh], color=['#ef476f', '#06d6a0'])
        ax2.set_ylabel("Energy (kWh)")
        ax2.set_title("Energy Before vs After Ghost Removal")
        for i, val in enumerate([total_before_kwh, total_after_kwh]):
            ax2.text(i, val * 1.01, f"{val:,.1f}", ha='center')
        st.pyplot(fig2)

        # Download buttons
        if len(removed) > 0:
            csv_removed = removed.to_csv(index=False).encode('utf-8')
            st.download_button("⬇️ Download Removed Ghosts (CSV)", data=csv_removed,
                               file_name=f"removed_ghosts_{remove_pct}pct.csv", mime="text/csv")
        else:
            st.info("No Ghost workloads removed (nothing to download).")

        csv_mitigated = mitigated_df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇️ Download Mitigated Dataset (CSV)", data=csv_mitigated,
                           file_name=f"mitigated_dataset_{remove_pct}pct.csv", mime="text/csv")


# If detection not yet run, prompt user
if not st.session_state['detected']:
    st.info("Click 'Detect Ghost Workloads' to run the model on the dataset.")
