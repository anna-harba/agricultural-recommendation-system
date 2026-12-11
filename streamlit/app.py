
import os

import requests
import pandas as pd
import streamlit as st


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Agricultural Recommendation",
    page_icon="🌱",
    layout="centered"
)

API_URL = os.getenv(
    "API_URL",
    "http://localhost:8000"
)

REGIONS = ["North", "South", "East", "West"]

SOILS = [
    "Sandy", "Clay", "Loam",
    "Silt", "Peaty", "Chalky"
]

CROPS = [
    "Wheat", "Rice", "Maize",
    "Barley", "Cotton", "Soybean"
]

WEATHER = ["Sunny", "Rainy", "Cloudy"]


# ==========================================
# TITRE ET NAVIGATION
# ==========================================

st.title("🌱 Agricultural Recommendation System")

page = st.sidebar.radio(
    "Navigation",
    ["Predict", "Recommend"]
)


# ==========================================
# FORMULAIRE COMMUN
# ==========================================

def agricultural_form(include_crop=True):

    region = st.selectbox("Region", REGIONS)

    soil = st.selectbox("Soil Type", SOILS)

    if include_crop:
        crop = st.selectbox("Crop", CROPS)

    rainfall = st.slider(
        "Rainfall (mm)",
        min_value=0.0,
        max_value=3000.0,
        value=500.0,
        step=10.0
    )

    temperature = st.slider(
        "Temperature (°C)",
        min_value=-20.0,
        max_value=60.0,
        value=25.0,
        step=1.0
    )

    fertilizer = st.checkbox(
        "Fertilizer Used",
        value=True
    )

    irrigation = st.checkbox(
        "Irrigation Used",
        value=True
    )

    weather = st.selectbox(
        "Weather Condition",
        WEATHER
    )

    days = st.slider(
        "Days to Harvest",
        min_value=1,
        max_value=365,
        value=120,
        step=1
    )

    data = {
        "Region": region,
        "Soil_Type": soil,
        "Rainfall_mm": rainfall,
        "Temperature_Celsius": temperature,
        "Fertilizer_Used": fertilizer,
        "Irrigation_Used": irrigation,
        "Weather_Condition": weather,
        "Days_to_Harvest": days
    }

    if include_crop:
        data["Crop"] = crop

    return data


# ==========================================
# AVERTISSEMENT : EXTRAPOLATION
# ==========================================

def show_data_warning(data):

    if not 60 <= data["Days_to_Harvest"] <= 149:

        st.warning(
            "Days to Harvest is outside the observed "
            "data range (60–149 days). "
            "The prediction may be less reliable."
        )


# ==========================================
# PAGE 1 : PREDICT
# ==========================================

if page == "Predict":

    st.header("Predict Crop Yield")

    st.write(
        "Enter agricultural conditions to predict "
        "the yield of a selected crop."
    )

    with st.form("predict_form"):

        data = agricultural_form(
            include_crop=True
        )

        submitted = st.form_submit_button(
            "Predict Yield"
        )

    result_placeholder = st.empty()

    if submitted:

        result_placeholder.empty()

        try:

            with result_placeholder.container():

                with st.spinner("Calculating prediction..."):

                    response = requests.post(
                        f"{API_URL}/predict",
                        json=data,
                        timeout=30
                    )

                    response.raise_for_status()

                    result = response.json()

                    crop = result["crop"]

                    predicted_yield = float(
                        result["predicted_yield"]
                    )

            result_placeholder.empty()

            with result_placeholder.container():

                show_data_warning(data)

                st.subheader("Prediction Result")

                st.write(
                    f"**Selected Crop:** {crop}"
                )

                st.metric(
                    "Predicted Yield (tonnes/hectare)",
                    f"{predicted_yield:.3f}"
                )

        except requests.RequestException as e:

            result_placeholder.error(
                f"API connection error: {e}"
            )

        except (KeyError, TypeError, ValueError) as e:

            result_placeholder.error(
                f"Unexpected API response: {e}"
            )


# ==========================================
# PAGE 2 : RECOMMEND
# ==========================================

elif page == "Recommend":

    st.header("Recommend a Crop")

    st.write(
        "Enter agricultural conditions to find "
        "the crop with the highest predicted yield."
    )

    with st.form("recommend_form"):

        data = agricultural_form(
            include_crop=False
        )

        submitted = st.form_submit_button(
            "Recommend Crop"
        )

    result_placeholder = st.empty()

    if submitted:

        result_placeholder.empty()

        try:

            with result_placeholder.container():

                with st.spinner("Generating recommendation..."):

                    response = requests.post(
                        f"{API_URL}/recommend",
                        json=data,
                        timeout=30
                    )

                    response.raise_for_status()

                    result = response.json()

                    recommended_crop = result[
                        "recommended_crop"
                    ]

                    predicted_yield = float(
                        result["predicted_yield"]
                    )

                    predictions = pd.DataFrame(
                        result["all_predictions"]
                    )

                    predictions = predictions.sort_values(
                        by="Predicted_Yield",
                        ascending=False
                    )

            result_placeholder.empty()

            with result_placeholder.container():

                show_data_warning(data)

                st.subheader("Recommended Crop")

                st.write(
                    f"🌾 **{recommended_crop}**"
                )

                st.metric(
                    "Predicted Yield (tonnes/hectare)",
                    f"{predicted_yield:.4f}"
                )

                st.subheader("Crop Ranking")

                st.dataframe(
                    predictions,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Crop": "Crop",
                        "Predicted_Yield": st.column_config.NumberColumn(
                            "Predicted Yield (t/ha)",
                            format="%.4f"
                        )
                    }
                )

                st.subheader(
                    "Predicted Yield Comparison"
                )

                st.bar_chart(
                    predictions,
                    x="Crop",
                    y="Predicted_Yield",
                    x_label="Crop",
                    y_label="Predicted Yield (t/ha)"
                )

                st.info(
                    "The recommended crop has the highest "
                    "predicted yield. However, small differences "
                    "between crops may not be agronomically "
                    "significant."
                )

                st.caption(
                    "Recommendations are based on predicted "
                    "yield only. Production costs, market prices "
                    "and profitability are not included."
                )

        except requests.RequestException as e:

            result_placeholder.error(
                f"API connection error: {e}"
            )

        except (KeyError, TypeError, ValueError) as e:

            result_placeholder.error(
                f"Unexpected API response: {e}"
            )
