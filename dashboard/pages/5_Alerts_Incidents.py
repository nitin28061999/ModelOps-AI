
import streamlit as st

from dashboard.api_client import APIError, ModelOpsAPIClient

st.set_page_config(
    page_title="Alerts & Incidents | ModelOps AI",
    page_icon="🚨",
    layout="wide",
)

st.title("🚨 Alerts & Incident Management")
st.caption("Monitor, inspect, acknowledge, and resolve model alerts.")

# Initialize API client
try:
    client = ModelOpsAPIClient()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

try:
    # Load registered models
    models = client.get("/api/v1/models")

    if not isinstance(models, list):
        st.error("Unexpected response while loading registered models.")
        st.stop()

    model_options = {
        "All models": None,
        **{
            f"{model['name']} (v{model['version']})": model["id"]
            for model in models
        },
    }

    st.subheader("Alert Filters")

    col1, col2, col3 = st.columns(3)

    with col1:
        selected_model = st.selectbox(
            "Model",
            options=list(model_options.keys()),
        )

    with col2:
        selected_status = st.selectbox(
            "Status",
            options=["All", "open", "acknowledged", "resolved"],
        )

    with col3:
        selected_severity = st.selectbox(
            "Severity",
            options=["All", "warning", "critical"],
        )

    params = {"limit": 100}

    model_id = model_options[selected_model]
    if model_id is not None:
        params["model_id"] = model_id

    if selected_status != "All":
        params["status"] = selected_status # pyright: ignore[reportArgumentType]

    if selected_severity != "All":
        params["severity"] = selected_severity # pyright: ignore[reportArgumentType]

    alerts = client.get(
        "/api/v1/alerts",
        params=params,
    )

    if not isinstance(alerts, list):
        st.error("Unexpected response while loading alerts.")
        st.stop()

    st.divider()
    st.subheader("Alert Overview")

    open_count = sum(
        alert.get("status") == "open" for alert in alerts
    )
    acknowledged_count = sum(
        alert.get("status") == "acknowledged" for alert in alerts
    )
    resolved_count = sum(
        alert.get("status") == "resolved" for alert in alerts
    )
    critical_count = sum(
        alert.get("severity") == "critical" for alert in alerts
    )

    metric_cols = st.columns(4)

    metric_cols[0].metric("Open", open_count)
    metric_cols[1].metric("Acknowledged", acknowledged_count)
    metric_cols[2].metric("Resolved", resolved_count)
    metric_cols[3].metric("Critical", critical_count)

    st.divider()
    st.subheader("Alert History")

    if not alerts:
        st.info("No alerts found for the selected filters.")
        st.stop()

    display_alerts = [
        {
            "ID": alert.get("id"),
            "Model ID": alert.get("model_id"),
            "Title": alert.get("title"),
            "Severity": alert.get("severity"),
            "Status": alert.get("status"),
            "First Triggered": alert.get("first_triggered_at"),
            "Last Triggered": alert.get("last_triggered_at"),
        }
        for alert in alerts
    ]

    st.dataframe(
        display_alerts,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.subheader("Inspect an Alert")

    alert_options = {
        f"{alert.get('title', 'Untitled')} | "
        f"{alert.get('severity', 'unknown')} | "
        f"{alert.get('status', 'unknown')} | "
        f"ID: {alert.get('id')}": alert.get("id")
        for alert in alerts
    }

    selected_alert_label = st.selectbox(
        "Select an alert",
        options=list(alert_options.keys()),
    )

    selected_alert_id = alert_options[selected_alert_label]

    if selected_alert_id is not None:
        alert_detail = client.get(
            f"/api/v1/alerts/{selected_alert_id}"
        )

        if not isinstance(alert_detail, dict):
            st.error("Unexpected alert detail response.")
            st.stop()

        st.markdown("#### Alert Details")

        st.write("**Title:**", alert_detail.get("title"))
        st.write("**Description:**", alert_detail.get("description"))
        st.write("**Severity:**", alert_detail.get("severity"))
        st.write("**Status:**", alert_detail.get("status"))
        st.write("**Model ID:**", alert_detail.get("model_id"))
        st.write("**First Triggered:**", alert_detail.get("first_triggered_at"))
        st.write("**Last Triggered:**", alert_detail.get("last_triggered_at"))
        st.write("**Acknowledged At:**", alert_detail.get("acknowledged_at"))
        st.write("**Resolved At:**", alert_detail.get("resolved_at"))

        with st.expander("Complete alert payload"):
            st.json(alert_detail)

        current_status = alert_detail.get("status")

        action_col1, action_col2 = st.columns(2)

        with action_col1:
            if current_status == "open":
                if st.button(
                    "Acknowledge Alert",
                    type="primary",
                    use_container_width=True,
                ):
                    client.post(
                        f"/api/v1/alerts/{selected_alert_id}/acknowledge"
                    )
                    st.success("Alert acknowledged.")
                    st.rerun()

        with action_col2:
            if current_status in ("open", "acknowledged"):
                if st.button(
                    "Resolve Alert",
                    use_container_width=True,
                ):
                    client.post(
                        f"/api/v1/alerts/{selected_alert_id}/resolve"
                    )
                    st.success("Alert resolved.")
                    st.rerun()

    if st.button("Refresh Alerts"):
        st.rerun()

except APIError as exc:
    st.error(f"ModelOps API error ({exc.status_code}): {exc.detail}")

except (KeyError, TypeError, ValueError) as exc:
    st.error(f"Unexpected dashboard response: {exc}")

finally:
    client.close()
