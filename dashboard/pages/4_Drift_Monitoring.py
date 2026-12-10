
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.api_client import APIError, ModelOpsAPIClient


st.set_page_config(
    page_title="Drift Monitoring | ModelOps AI",
    page_icon="📉",
    layout="wide",
)


def show_api_error(exc: APIError) -> None:
    if exc.status_code == 401:
        st.error("Authentication failed. Check MODELOPS_API_KEY.")
    elif exc.status_code == 409:
        st.warning(exc.detail)
    elif exc.status_code == 422:
        st.error(f"Validation error: {exc.detail}")
    elif exc.status_code == 404:
        st.error(f"Resource not found: {exc.detail}")
    else:
        st.error(f"API error ({exc.status_code}): {exc.detail}")


def parse_json_object(raw: str, field_name: str) -> dict:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field_name} contains invalid JSON: {exc}") from exc

    if not isinstance(value, dict) or not value:
        raise ValueError(f"{field_name} must be a non-empty JSON object.")

    return value


st.title("Drift Monitoring")
st.caption(
    "Monitor feature distribution changes using Population Stability Index (PSI)."
)

st.info(
    "Drift evaluation requires real reference and current histogram counts. "
    "Do not use illustrative or fabricated distributions for production monitoring."
)

try:
    client = ModelOpsAPIClient()
except ValueError as exc:
    st.error(str(exc))
    st.stop()

try:
    models = client.get("/api/v1/models")

    if not models:
        st.warning("No registered models found.")
        st.stop()

    model_options = {
        f"{model['name']} (v{model['version']})": model["id"]
        for model in models
    }

    selected_model_name = st.selectbox(
        "Select model",
        options=list(model_options.keys()),
    )
    model_id = model_options[selected_model_name]

    st.divider()

    # ---------------------------------------------------------
    # Reference profile configuration
    # ---------------------------------------------------------

    st.subheader("1. Reference Profile")

    st.warning(
        "Saving a reference profile creates or replaces the baseline "
        "used for subsequent drift evaluations."
    )

    st.markdown(
        """
        Provide a JSON object containing the reference histogram for
        each numerical feature.

        Each feature must contain:
        - `bin_edges`: strictly increasing numerical boundaries.
        - `counts`: non-negative integer counts, one per bin.

        Each reference feature must have a positive total count.
        """
    )

    profile_json = st.text_area(
        "Reference feature profiles (JSON)",
        height=220,
        placeholder=(
            '{\n'
            '  "feature_name": {\n'
            '    "bin_edges": [],\n'
            '    "counts": []\n'
            '  }\n'
            '}'
        ),
        key="drift_profile_json",
    )

    threshold_col1, threshold_col2 = st.columns(2)

    with threshold_col1:
        warning_threshold = st.number_input(
            "Warning PSI threshold",
            min_value=0.0,
            value=0.10,
            step=0.01,
            format="%.4f",
        )

    with threshold_col2:
        critical_threshold = st.number_input(
            "Critical PSI threshold",
            min_value=0.0001,
            value=0.20,
            step=0.01,
            format="%.4f",
        )

    if st.button("Save Reference Profile", type="primary"):
        try:
            feature_profiles = parse_json_object(
                profile_json,
                "Reference profiles",
            )

            if critical_threshold <= warning_threshold:
                raise ValueError(
                    "Critical threshold must be greater than warning threshold."
                )

            payload = {
                "feature_profiles": feature_profiles,
                "warning_threshold": warning_threshold,
                "critical_threshold": critical_threshold,
            }

            result = client.put(
                f"/api/v1/models/{model_id}/drift/profile",
                json=payload,
            )

            st.success("Reference drift profile saved successfully.")
            st.json(result)

        except ValueError as exc:
            st.error(str(exc))
        except APIError as exc:
            show_api_error(exc)

    st.divider()

    # ---------------------------------------------------------
    # Current distribution evaluation
    # ---------------------------------------------------------

    st.subheader("2. Evaluate Current Distributions")

    st.markdown(
        """
        Supply current histogram counts using exactly the same feature
        names and number of bins as the saved reference profile.

        Requirements:
        - At least 30 observations per feature.
        - Non-negative integer counts.
        - Identical total sample size across all features.
        """
    )

    current_json = st.text_area(
        "Current feature distributions (JSON)",
        height=220,
        placeholder=(
            '{\n'
            '  "feature_name": []\n'
            '}'
        ),
        key="drift_current_json",
    )

    if st.button("Run Drift Evaluation", type="primary"):
        try:
            current_distributions = parse_json_object(
                current_json,
                "Current distributions",
            )

            result = client.post(
                f"/api/v1/models/{model_id}/drift/evaluate",
                json={
                    "current_distributions": current_distributions,
                },
            )

            st.success("Drift evaluation completed.")

            status = result.get("status", "unknown").upper()
            st.metric("Overall Drift Status", status)
            st.metric("Evaluation Sample Size", result.get("sample_size", 0))

            st.json(result)

        except ValueError as exc:
            st.error(str(exc))
        except APIError as exc:
            show_api_error(exc)

    st.divider()

    # ---------------------------------------------------------
    # Drift evaluation history
    # ---------------------------------------------------------

    st.subheader("3. Drift Evaluation History")

    history_limit = st.selectbox(
        "Number of reports",
        options=[10, 20, 50, 100],
        index=1,
    )

    if st.button("Refresh Drift History"):
        st.session_state["refresh_drift_history"] = True

    reports = client.get(
        f"/api/v1/models/{model_id}/drift/reports",
        params={"limit": history_limit},
    )

    if not reports:
        st.info("No drift evaluations have been recorded for this model.")
    else:
        latest = reports[0]

        status = latest["status"]
        if status == "critical":
            st.error("Latest evaluation: CRITICAL drift detected.")
        elif status == "warning":
            st.warning("Latest evaluation: WARNING — distribution changes detected.")
        else:
            st.success("Latest evaluation: STABLE.")

        st.metric("Latest Sample Size", latest["sample_size"])
        st.caption(f"Evaluated at: {latest['evaluated_at']}")

        history_rows = []

        for report in reports:
            history_rows.append(
                {
                    "Evaluated At": report["evaluated_at"],
                    "Status": report["status"],
                    "Sample Size": report["sample_size"],
                    "Report ID": report["id"],
                }
            )

        st.dataframe(
            pd.DataFrame(history_rows),
            width="stretch",
            hide_index=True,
        )

        # -----------------------------------------------------
        # Latest per-feature PSI visualization
        # -----------------------------------------------------

        st.subheader("Latest Per-Feature PSI Scores")

        feature_scores = latest.get("feature_scores", {})

        if feature_scores:
            score_rows = [
                {
                    "Feature": feature,
                    "PSI": values["psi"],
                    "Status": values["status"],
                }
                for feature, values in feature_scores.items()
            ]

            score_df = pd.DataFrame(score_rows)

            fig = px.bar(
                score_df,
                x="Feature",
                y="PSI",
                color="Status",
                hover_data=["Status"],
                title="Population Stability Index by Feature",
            )

            fig.update_layout(
                xaxis_title="Feature",
                yaxis_title="PSI",
                legend_title="Drift Status",
            )

            st.plotly_chart(fig, width="stretch")

            st.dataframe(
                score_df,
                width="stretch",
                hide_index=True,
            )

        with st.expander("View latest report details"):
            st.json(latest)

except APIError as exc:
    show_api_error(exc)

except (KeyError, TypeError, ValueError) as exc:
    st.error(f"Unexpected API response: {exc}")

finally:
    client.close()
