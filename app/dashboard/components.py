"""Reusable UI components and charts for the SentinelPM Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.dashboard.client import ApiClient


def render_auth_sidebar(api_url: str) -> ApiClient:
    """Render sidebar JWT login/logout controls and return an authenticated ApiClient."""
    token = st.session_state.get("auth_token")
    username = st.session_state.get("auth_username")
    role = st.session_state.get("auth_role")
    client = ApiClient(base_url=api_url, token=token)

    with st.sidebar.expander("🔐 Account & RBAC Session", expanded=token is None):
        if token and username:
            st.success(f"Signed in as **{username}** (`{role}`)")
            if st.button("Sign Out", key="sentinelpm_logout_btn"):
                st.session_state.pop("auth_token", None)
                st.session_state.pop("auth_username", None)
                st.session_state.pop("auth_role", None)
                st.rerun()
        else:
            login_user = st.text_input("Username", value="admin", key="sentinelpm_login_user")
            login_pass = st.text_input(
                "Password", value="Admin@123!", type="password", key="sentinelpm_login_pass"
            )
            if st.button("Sign In", key="sentinelpm_login_btn"):
                try:
                    auth_data = client.login(login_user, login_pass)
                    st.session_state["auth_token"] = auth_data["access_token"]
                    st.session_state["auth_username"] = auth_data["username"]
                    st.session_state["auth_role"] = auth_data["role"]
                    st.rerun()
                except Exception as exc:
                    st.error(f"Authentication failed: {exc}")

    return ApiClient(base_url=api_url, token=st.session_state.get("auth_token"))


def render_header(title: str, subtitle: str | None = None) -> None:
    """Render consistent page header with branding."""
    st.markdown(
        f"""
        <div style="padding-bottom: 1rem; border-bottom: 1px solid #e0e0e0; margin-bottom: 1.5rem;">
            <h1 style="margin: 0; color: #1e293b; font-weight: 700;">SentinelPM</h1>
            <h3 style="margin: 0.25rem 0 0 0; color: #475569; font-weight: 500;">{title}</h3>
            {f'<p style="margin: 0.25rem 0 0 0; color: #64748b; font-size: 0.95rem;">{subtitle}</p>' if subtitle else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_simulated_data_disclaimer() -> None:
    """Render prominent notice regarding the simulated nature of the AI4I dataset."""
    st.info(
        "**Dataset Notice:** SentinelPM models are trained on the UCI AI4I 2020 Predictive "
        "Maintenance dataset. This is a **simulated synthetic dataset**, not live factory telemetry. "
        "Outputs demonstrate methodology and operational architecture; do not connect directly to machinery control systems."
    )


def render_prediction_disclaimer() -> None:
    """Render disclaimer that predictions do not guarantee physical machine state."""
    st.caption(
        "⚠️ **Operational Notice:** Predictions provide statistical failure probability and risk tiers. "
        "A prediction does not guarantee or rule out machine failure; physical engineering inspection is required before maintenance action."
    )


def render_causality_disclaimer() -> None:
    """Render standard SHAP statistical attribution disclaimer."""
    st.caption(
        "🔍 **Causality Notice:** SHAP values reflect statistical attribution within the model's learned representation; "
        "they do not establish physical causation or diagnostic certainty without engineering inspection."
    )


def render_drift_disclaimer() -> None:
    """Render standard drift interpretation disclaimer."""
    st.caption(
        "📊 **Monitoring Notice:** Data drift reflects statistical shifts between baseline and serving distributions "
        "(Kolmogorov-Smirnov test and PSI). Data drift indicates sensory changes, not proof of declining model accuracy."
    )


def render_risk_badge(risk_level: str) -> str:
    """Return styled HTML badge for risk tier."""
    level = risk_level.lower()
    if level == "high":
        color = "#ef4444"
        bg = "#fee2e2"
        text = "HIGH RISK"
    elif level == "medium":
        color = "#f59e0b"
        bg = "#fef3c7"
        text = "MEDIUM RISK"
    else:
        color = "#10b981"
        bg = "#d1fae5"
        text = "LOW RISK"

    return f'<span style="background-color: {bg}; color: {color}; padding: 0.25rem 0.6rem; border-radius: 9999px; font-weight: 700; font-size: 0.85rem; letter-spacing: 0.05em;">{text}</span>'


def render_api_status_banner(is_connected: bool, base_url: str) -> None:
    """Display connection status to the FastAPI backend."""
    if is_connected:
        st.sidebar.success(f"● Connected to API ({base_url})", icon="✅")
    else:
        st.sidebar.error(f"✕ API Unreachable ({base_url})", icon="🚨")
        st.warning(
            f"**FastAPI backend is currently offline at `{base_url}`.**\n\n"
            "To start the API service, open a terminal and execute:\n"
            "```powershell\n"
            "python -m scripts.run_api\n"
            "```\n"
            "The dashboard will automatically reconnect once the service is live.",
            icon="⚠️",
        )


def render_contributions_chart(contributions: list[dict[str, Any]]) -> None:
    """Render a horizontal bar chart displaying SHAP feature attributions."""
    if not contributions:
        st.info("No feature contributions available to display.")
        return

    df = pd.DataFrame(contributions)
    # Ensure expected columns
    if "display_name" not in df.columns:
        df["display_name"] = df.get("feature", "unknown")
    if "contribution" not in df.columns:
        return

    df["color"] = df["contribution"].apply(lambda x: "#ef4444" if x > 0 else "#10b981")
    df = df.sort_values(by="contribution", ascending=True)

    st.markdown("##### Feature Impact on Failure Risk (SHAP Attribution)")
    st.bar_chart(
        df.set_index("display_name")["contribution"],
        color=None,
        horizontal=True,
    )
    st.caption("Positive values (red) increase failure risk; negative values (green) reduce risk.")
