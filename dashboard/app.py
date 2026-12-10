
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.api_client import APIError, ModelOpsAPIClient

st.set_page_config(
    page_title="ModelOps AI | Monitoring",
    page_icon="📊",
    layout="wide",
)

st.title("ModelOps AI — Monitoring Dashboard")
st.caption("Centralized monitoring for registered machine learning models.")

api_url = os.getenv("MODELOPS_API_URL", "http://localhost:8010")
api_key = os.getenv("MODELOPS_API_KEY", "")

with st.sidebar:
    st.subheader("API Connection")
    st.write(f"**API URL:** `{api_url}`")
    st.write("**Authentication:** API key required")
    st.divider()

    if st.button("Refresh Dashboard", width="stretch"):
        st.rerun()

if not api_key:
    st.error("MODELOPS_API_KEY is not configured.")
    st.stop()

client = None

try:
    client = ModelOpsAPIClient(
        base_url=api_url,
        api_key=api_key,
    )

    models = client.get("/api/v1/models")
    health = client.get("/api/v1/health/summary")

    if not isinstance(models, list):
        st.error("Unexpected response from model registry.")
        st.stop()

    if not isinstance(health, dict):
        st.error("Unexpected response from health summary.")
        st.stop()

    st.success("Connected to ModelOps API")

    # --------------------------------------------------
    # Operational Overview
    # --------------------------------------------------

    st.header("Operational Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Registered Models", health.get("total_models", 0))
    col2.metric("Healthy Models", health.get("healthy_models", 0))
    col3.metric("Unhealthy Models", health.get("unhealthy_models", 0))
    col4.metric("Unknown Health", health.get("unknown_models", 0))

    st.divider()

    # --------------------------------------------------
    # Model Registry
    # --------------------------------------------------

    st.header("Model Registry")

    if not models:
        st.info("No models are registered yet.")
        st.stop()

    registry_rows = []

    for model in models:
        registry_rows.append(
            {
                "Model ID": model.get("id"),
                "Model Name": model.get("name"),
                "Version": model.get("version"),
                "Framework": model.get("framework"),
                "Task Type": model.get("task_type"),
                "Tracking Status": model.get("tracking_status"),
                "Created At": model.get("created_at"),
            }
        )

    registry_df = pd.DataFrame(registry_rows)

    search = st.text_input(
        "Search models",
        placeholder="Search by model name, framework, or task type...",
    )

    if search:
        mask = registry_df.astype(str).apply(
            lambda column: column.str.contains(
                search,
                case=False,
                na=False,
            )
        ).any(axis=1)

        filtered_df = registry_df[mask]
    else:
        filtered_df = registry_df

    st.caption(
        f"Showing {len(filtered_df)} of {len(registry_df)} registered models"
    )

    st.dataframe(
        filtered_df,
        width="stretch",
        hide_index=True,
    )

    # --------------------------------------------------
    # Model Selection
    # --------------------------------------------------

    st.divider()
    st.header("Model Details")

    model_options = {
        f"{model.get('name')} (v{model.get('version')})": model
        for model in models
    }

    selected_name = st.selectbox(
        "Select a model to monitor",
        options=list(model_options.keys()),
    )

    selected_model = model_options[selected_name]
    model_id = selected_model.get("id")

    detail_col1, detail_col2 = st.columns(2)

    with detail_col1:
        st.subheader("Model Information")
        st.write(f"**Name:** {selected_model.get('name')}")
        st.write(f"**Version:** {selected_model.get('version')}")
        st.write(f"**Framework:** {selected_model.get('framework')}")
        st.write(f"**Task Type:** {selected_model.get('task_type')}")
        st.write(f"**Tracking:** {selected_model.get('tracking_status')}")

    with detail_col2:
        st.subheader("Endpoints")
        st.write(
            f"**Inference URL:** "
            f"`{selected_model.get('inference_url') or 'Not configured'}`"
        )
        st.write(
            f"**Health Check URL:** "
            f"`{selected_model.get('health_check_url') or 'Not configured'}`"
        )
        st.write(
            f"**Source Repository:** "
            f"{selected_model.get('source_repository') or 'Not provided'}"
        )
        st.write(
            f"**MLflow Run ID:** "
            f"`{selected_model.get('mlflow_run_id') or 'Not available'}`"
        )

    with st.expander("View complete model metadata"):
        st.json(selected_model)

    # --------------------------------------------------
    # Health Monitoring
    # --------------------------------------------------

    st.divider()
    st.header("Health Monitoring")

    latest_health = client.get(
        f"/api/v1/models/{model_id}/health"
    )

    health_history = client.get(
        f"/api/v1/models/{model_id}/health/history",
        params={"limit": 20},
    )

    if latest_health and isinstance(latest_health, dict):
        status = latest_health.get("status", "unknown").lower()

        if status == "healthy":
            st.success("Latest health status: HEALTHY")
        elif status == "unhealthy":
            st.error("Latest health status: UNHEALTHY")
        else:
            st.warning(f"Latest health status: {status.upper()}")

        h1, h2, h3 = st.columns(3)

        h1.metric(
            "HTTP Status Code",
            latest_health.get("http_status_code") or "N/A",
        )

        latency = latest_health.get("latency_ms")
        h2.metric(
            "Response Latency",
            f"{latency:.2f} ms" if latency is not None else "N/A",
        )

        checked_at = latest_health.get("checked_at")
        h3.metric(
            "Last Checked",
            str(checked_at) if checked_at else "N/A",
        )

        error_message = latest_health.get("error_message")
        if error_message:
            st.warning(f"Health-check error: {error_message}")

    else:
        st.info("No health-check result is available for this model.")

    st.subheader("Health Check History")

    if health_history and isinstance(health_history, list):
        health_df = pd.DataFrame(health_history)

        if "checked_at" in health_df.columns:
            health_df["checked_at"] = pd.to_datetime(
                health_df["checked_at"],
                utc=True,
                errors="coerce",
            )

        history_columns = [
            "status",
            "http_status_code",
            "latency_ms",
            "error_message",
            "checked_at",
        ]

        available_columns = [
            column for column in history_columns
            if column in health_df.columns
        ]

        st.dataframe(
            health_df[available_columns],
            width="stretch",
            hide_index=True,
        )

        if (
            "checked_at" in health_df.columns
            and "latency_ms" in health_df.columns
        ):
            chart_df = health_df.dropna(
                subset=["checked_at", "latency_ms"]
            ).sort_values("checked_at")

            if not chart_df.empty:
                fig = px.line(
                    chart_df,
                    x="checked_at",
                    y="latency_ms",
                    markers=True,
                    title="Health Check Response Latency",
                    labels={
                        "checked_at": "Check Time",
                        "latency_ms": "Latency (ms)",
                    },
                )
                st.plotly_chart(fig, width="stretch")

    else:
        st.info("No health-check history is available yet.")

    # --------------------------------------------------
    # Inference Analytics
    # --------------------------------------------------

    st.divider()
    st.header("Inference Analytics")

    window = st.selectbox(
        "Analytics Time Window",
        options=["1h", "24h", "7d", "30d"],
        index=1,
    )

    inference_summary = client.get(
        f"/api/v1/models/{model_id}/inference/summary",
        params={"window": window},
    )

    inference_trends = client.get(
        f"/api/v1/models/{model_id}/inference/trends",
        params={"window": window},
    )

    if not isinstance(inference_summary, dict):
        st.error("Unexpected inference summary response.")
    else:
        st.caption(f"Showing inference analytics for the last {window}.")

        i1, i2, i3 = st.columns(3)
        i4, i5, i6 = st.columns(3)

        i1.metric(
            "Total Requests",
            inference_summary.get("total_requests", 0),
        )

        i2.metric(
            "Successful Requests",
            inference_summary.get("successful_requests", 0),
        )

        i3.metric(
            "Failed Requests",
            inference_summary.get("failed_requests", 0),
        )

        success_rate = inference_summary.get("success_rate")
        i4.metric(
            "Success Rate",
            f"{success_rate:.2f}" if success_rate is not None else "N/A",
        )

        avg_latency = inference_summary.get("average_latency_ms")
        i5.metric(
            "Average Latency",
            f"{avg_latency:.2f} ms" if avg_latency is not None else "N/A",
        )

        p95_latency = inference_summary.get("p95_latency_ms")
        i6.metric(
            "P95 Latency",
            f"{p95_latency:.2f} ms" if p95_latency is not None else "N/A",
        )

        with st.expander("Additional latency statistics"):
            st.write(
                f"Minimum latency: "
                f"{inference_summary.get('min_latency_ms')} ms"
            )
            st.write(
                f"Maximum latency: "
                f"{inference_summary.get('max_latency_ms')} ms"
            )

    st.subheader("Inference Trends")

    if inference_trends and isinstance(inference_trends, list):
        trends_df = pd.DataFrame(inference_trends)

        trends_df["bucket_start"] = pd.to_datetime(
            trends_df["bucket_start"],
            utc=True,
            errors="coerce",
        )

        trends_df = trends_df.dropna(
            subset=["bucket_start"]
        ).sort_values("bucket_start")

        if not trends_df.empty:
            request_fig = px.line(
                trends_df,
                x="bucket_start",
                y=[
                    "successful_requests",
                    "failed_requests",
                ],
                markers=True,
                title="Inference Request Volume",
                labels={
                    "bucket_start": "Time",
                    "value": "Requests",
                    "variable": "Request Type",
                },
            )

            st.plotly_chart(request_fig, width="stretch")

            latency_fig = px.line(
                trends_df,
                x="bucket_start",
                y="average_latency_ms",
                markers=True,
                title="Average Inference Latency",
                labels={
                    "bucket_start": "Time",
                    "average_latency_ms": "Latency (ms)",
                },
            )

            st.plotly_chart(latency_fig, width="stretch")

            error_fig = px.line(
                trends_df,
                x="bucket_start",
                y="error_rate",
                markers=True,
                title="Inference Error Rate",
                labels={
                    "bucket_start": "Time",
                    "error_rate": "Error Rate (API value)",
                },
            )

            st.plotly_chart(error_fig, width="stretch")

        else:
            st.info("No inference trend data is available for this window.")

    else:
        st.info("No inference events have been recorded for this model yet.")

except APIError as exc:
    if exc.status_code == 401:
        st.error("Authentication failed. Check the configured API key.")
    elif exc.status_code == 503:
        st.error(f"API authentication is not configured: {exc.detail}")
    elif exc.status_code == 404:
        st.error(f"Requested model or monitoring resource was not found: {exc.detail}")
    elif exc.status_code == 0:
        st.error(f"API connection problem: {exc.detail}")
    else:
        st.error(f"API request failed ({exc.status_code}): {exc.detail}")

except (ValueError, TypeError, KeyError) as exc:
    st.error(f"Dashboard configuration or response error: {exc}")

finally:
    if client is not None:
        client.close()
