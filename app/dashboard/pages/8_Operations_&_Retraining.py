"""Operations, Retraining & MQTT Ingestion Page — SentinelPM Dashboard."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure SentinelPM project root is always at the head of sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
DASHBOARD_DIR = Path(__file__).resolve().parents[1]
while str(DASHBOARD_DIR) in sys.path:
    sys.path.remove(str(DASHBOARD_DIR))

import pandas as pd
import streamlit as st

from app.core.config import get_settings
from app.dashboard.components import (
    render_api_status_banner,
    render_auth_sidebar,
    render_header,
    render_simulated_data_disclaimer,
)

st.set_page_config(page_title="Operations & Retraining — SentinelPM", page_icon="⚙️", layout="wide")

settings = get_settings()
api_url = os.getenv("SENTINELPM_API_URL", settings.api_url)
client = render_auth_sidebar(api_url)
is_connected = client.is_available()

render_header(
    "Automated Retraining & Real-Time MQTT Ingestion",
    "Manage champion-challenger model retraining and monitor live IoT sensor streams",
)
render_simulated_data_disclaimer()
render_api_status_banner(is_connected, api_url)

if not is_connected:
    st.stop()

st.subheader("1. Real-Time MQTT Sensor Ingestion")
try:
    mqtt_status = client.get_mqtt_status()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MQTT Enabled", "YES" if mqtt_status.get("enabled") else "NO")
    m2.metric("Broker Connected", "ONLINE" if mqtt_status.get("connected") else "OFFLINE")
    m3.metric("Messages Processed", f"{mqtt_status.get('messages_processed', 0):,}")
    m4.metric("Messages Failed", f"{mqtt_status.get('messages_failed', 0):,}")
    st.caption(
        f"Broker: `{mqtt_status.get('broker_host')}:{mqtt_status.get('broker_port')}` | "
        f"Topic: `{mqtt_status.get('topic')}` | Last Machine: `{mqtt_status.get('last_machine_id')}`"
    )
except Exception as exc:
    st.error(f"Could not fetch MQTT status: {exc}")

with st.expander("Simulate Live Telemetry Event (MQTT Ingestion Pipeline)"):
    with st.form("simulate_mqtt_form"):
        sim_machine = st.text_input("Machine ID", value="M14860")
        sim_type = st.selectbox("Type", options=["L", "M", "H"], index=0)
        sim_air = st.number_input(
            "Air temperature [K]", value=302.1, min_value=290.0, max_value=310.0
        )
        sim_proc = st.number_input(
            "Process temperature [K]", value=311.0, min_value=300.0, max_value=320.0
        )
        sim_rpm = st.number_input(
            "Rotational speed [rpm]", value=1300, min_value=1000, max_value=3000
        )
        sim_torque = st.number_input("Torque [Nm]", value=65.0, min_value=0.0, max_value=100.0)
        sim_wear = st.number_input("Tool wear [min]", value=220, min_value=0, max_value=300)
        send_sim = st.form_submit_button("Ingest Telemetry Event")

    if send_sim:
        try:
            res = client.ingest_telemetry(
                topic=f"sentinelpm/sensors/{sim_machine}/telemetry",
                payload={
                    "machine_id": sim_machine,
                    "Type": sim_type,
                    "Air temperature [K]": sim_air,
                    "Process temperature [K]": sim_proc,
                    "Rotational speed [rpm]": sim_rpm,
                    "Torque [Nm]": sim_torque,
                    "Tool wear [min]": sim_wear,
                },
            )
            st.success(
                f"Ingested telemetry for `{res['machine_id']}` -> "
                f"Risk: **{res['prediction']['risk_level'].upper()}** "
                f"({res['prediction']['failure_probability']:.2%})"
            )
        except Exception as exc:
            st.error(f"Telemetry ingestion failed: {exc}")

st.markdown("---")
st.subheader("2. Automated Model Retraining (Admin)")

c1, c2 = st.columns([1, 2])
with c1:
    force_promote = st.checkbox("Force promotion if CV floor passes", value=False)
    fast_mode = st.checkbox("Fast retraining grid", value=True)
    if st.button("Trigger Automated Retraining", type="primary"):
        with st.spinner("Running champion-challenger retraining pipeline..."):
            try:
                outcome = client.trigger_retrain(
                    trigger_reason="dashboard-manual",
                    force=force_promote,
                    fast=fast_mode,
                )
                if outcome.get("promoted"):
                    st.success(outcome.get("message", "Model promoted!"))
                else:
                    st.warning(outcome.get("message", "Candidate not promoted."))
            except Exception as exc:
                st.error(f"Retraining failed: {exc}")

with c2:
    st.markdown("##### Retraining Audit History")
    try:
        retrain_hist = client.get_retrain_history(limit=25)
        runs = retrain_hist.get("items", [])
        if runs:
            st.dataframe(pd.DataFrame(runs), use_container_width=True)
        else:
            st.info("No automated retraining runs recorded yet.")
    except Exception as exc:
        st.error(f"Failed to load retraining history: {exc}")
