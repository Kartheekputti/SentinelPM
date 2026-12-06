"""Machines & Prediction History Page — SentinelPM Industrial Dashboard."""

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

st.set_page_config(page_title="Machines & History — SentinelPM", page_icon="⚙️", layout="wide")

settings = get_settings()
api_url = os.getenv("SENTINELPM_API_URL", settings.api_url)
client = render_auth_sidebar(api_url)
is_connected = client.is_available()

render_header(
    "Machine Fleet & Prediction History",
    "PostgreSQL-backed asset registry and immutable failure scoring ledger",
)
render_simulated_data_disclaimer()
render_api_status_banner(is_connected, api_url)

if not is_connected:
    st.stop()

col_left, col_right = st.columns([1.1, 1.9])

with col_left:
    st.subheader("Register / Update Machine")
    with st.form("upsert_machine_form"):
        machine_id = st.text_input("Machine ID", value="M14860")
        name = st.text_input("Display Name", value="CNC Milling Spindle #1")
        machine_type = st.selectbox("Variant Type", options=["L", "M", "H"], index=1)
        location = st.text_input("Factory Location", value="Bay A - Line 2")
        status_val = st.selectbox(
            "Operational Status",
            options=["operational", "maintenance", "warning", "offline"],
            index=0,
        )
        submitted = st.form_submit_button("Save Machine Record")

    if submitted:
        try:
            saved = client.upsert_machine(
                {
                    "machine_id": machine_id,
                    "name": name,
                    "machine_type": machine_type,
                    "location": location,
                    "status": status_val,
                }
            )
            st.success(f"Saved machine `{saved['machine_id']}` ({saved['status']}).")
        except Exception as exc:
            st.error(f"Could not save machine: {exc}")

with col_right:
    st.subheader("Registered Machine Fleet")
    try:
        machines = client.get_machines(limit=200)
        if machines:
            st.dataframe(pd.DataFrame(machines), use_container_width=True)
        else:
            st.info(
                "No machines registered yet. Register one on the left or stream MQTT telemetry."
            )
    except Exception as exc:
        st.error(f"Failed to load machines: {exc}")

st.markdown("---")
st.subheader("Prediction History Ledger")

f1, f2, f3 = st.columns(3)
with f1:
    filter_machine = st.text_input("Filter by Machine ID", value="")
with f2:
    filter_risk = st.selectbox("Filter by Risk Level", options=["", "low", "medium", "high"])
with f3:
    filter_source = st.selectbox("Filter by Source", options=["", "api", "batch", "mqtt"])

try:
    history = client.get_prediction_history(
        machine_id=filter_machine.strip() or None,
        risk_level=filter_risk or None,
        source=filter_source or None,
        limit=200,
    )
    items = history.get("items", [])
    st.caption(f"Showing {len(items)} persisted prediction record(s).")
    if items:
        st.dataframe(pd.DataFrame(items), use_container_width=True)
    else:
        st.info("No persisted prediction records match the selected filters.")
except Exception as exc:
    st.error(f"Failed to load prediction history: {exc}")
