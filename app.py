import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image
import numpy as np
import pandas as pd

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="SolarInspect AI",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================================================
# CUSTOM CSS
# =========================================================
st.markdown("""
<style>

.stApp {
    background-color: #f7f9fc;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Header */
.header-card {
    background: white;
    padding: 30px 35px;
    border-radius: 16px;
    border: 1px solid #e5e7eb;
    margin-bottom: 24px;
}

.header-title {
    font-size: 34px;
    font-weight: 700;
    color: #111827;
}

.header-subtitle {
    font-size: 16px;
    color: #6b7280;
    margin-top: 7px;
}

/* Info cards */
.info-card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #e5e7eb;
    height: 100%;
}

.info-label {
    color: #6b7280;
    font-size: 13px;
    font-weight: 600;
    text-transform: uppercase;
}

.info-value {
    font-size: 22px;
    font-weight: 700;
    color: #111827;
    margin-top: 5px;
}

/* Result card */
.result-card {
    background: white;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #e5e7eb;
    margin-top: 15px;
}

/* Prediction */
.prediction-title {
    color: #6b7280;
    font-size: 14px;
    font-weight: 600;
}

.prediction-value {
    font-size: 30px;
    font-weight: 700;
    color: #111827;
    margin-top: 5px;
}

/* Status cards */
.clean-card {
    background-color: #ecfdf3;
    border: 1px solid #a7f3d0;
    padding: 16px;
    border-radius: 10px;
    color: #047857;
    font-weight: 600;
}

.defect-card {
    background-color: #fff7ed;
    border: 1px solid #fed7aa;
    padding: 16px;
    border-radius: 10px;
    color: #c2410c;
    font-weight: 600;
}

/* Footer */
.footer {
    text-align: center;
    color: #9ca3af;
    font-size: 13px;
    margin-top: 35px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL
# =========================================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "trained_effnet_finetune.h5"
    )


with st.spinner("Loading AI model..."):
    model = load_model()


# =========================================================
# CLASSES
# =========================================================
CLASSES = [
    "Bird-drop",
    "Clean",
    "Dusty",
    "Electrical-damage",
    "Physical-damage",
    "Snow-Covered"
]


# =========================================================
# HEADER
# =========================================================
st.markdown("""
<div class="header-card">
<div class="header-title">☀️ SolarInspect AI</div>
<div class="header-subtitle">
AI-powered solar panel defect detection and condition assessment
</div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# INFO CARDS
# =========================================================
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
<div class="info-card">
<div class="info-label">AI Model</div>
<div class="info-value">EfficientNet</div>
</div>
""", unsafe_allow_html=True)

with col2:
    st.markdown("""
<div class="info-card">
<div class="info-label">Detection Classes</div>
<div class="info-value">6 Conditions</div>
</div>
""", unsafe_allow_html=True)

with col3:
    st.markdown("""
<div class="info-card">
<div class="info-label">Input Type</div>
<div class="info-value">Panel Image</div>
</div>
""", unsafe_allow_html=True)


st.write("")

# =========================================================
# UPLOAD SECTION
# =========================================================
st.subheader("Panel Inspection")

st.caption(
    "Upload a clear image of a solar panel. "
    "The AI model will analyze the image and identify its condition."
)

uploaded_file = st.file_uploader(
    "Upload solar panel image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG"
)


# =========================================================
# PREDICTION
# =========================================================
if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    # -----------------------------------------
    # Preprocessing
    # -----------------------------------------
    img = image.resize((224, 224))

    img_array = np.array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = preprocess_input(
        img_array.astype(np.float32)
    )

    # -----------------------------------------
    # Prediction
    # -----------------------------------------
    with st.spinner("Analyzing solar panel..."):

        predictions = model.predict(
            img_array,
            verbose=0
        )

    predicted_idx = np.argmax(
        predictions[0]
    )

    confidence = predictions[0][predicted_idx]

    predicted_class = CLASSES[predicted_idx]


    # =====================================================
    # TWO COLUMN RESULT
    # =====================================================
    image_col, result_col = st.columns(
        [1.1, 1],
        gap="large"
    )


    # -----------------------------------------------------
    # IMAGE
    # -----------------------------------------------------
    with image_col:

        st.markdown("### Uploaded Panel")

        st.image(
            image,
            use_container_width=True
        )


    # -----------------------------------------------------
    # RESULT
    # -----------------------------------------------------
    with result_col:

        st.markdown("### Inspection Result")

        st.markdown(
            f"""
<div class="result-card">
<div class="prediction-title">DETECTED CONDITION</div>
<div class="prediction-value">{predicted_class}</div>
</div>
""",
            unsafe_allow_html=True
        )

        st.write("")

        # Confidence metric
        st.metric(
            label="Model Confidence",
            value=f"{confidence:.1%}"
        )

        st.progress(float(confidence))

        st.write("")

        # Condition message
        if predicted_class == "Clean":

            st.markdown("""
<div class="clean-card">
✓ Panel appears to be clean and in good condition.
No visible defect or contamination was detected.
</div>
""", unsafe_allow_html=True)

        else:

            st.markdown(
                f"""
<div class="defect-card">
⚠ {predicted_class} detected.
The panel may require inspection, cleaning, or maintenance.
</div>
""",
                unsafe_allow_html=True
            )


    # =====================================================
    # TOP PREDICTIONS
    # =====================================================
    st.divider()

    st.subheader("Prediction Analysis")

    top_indices = np.argsort(
        predictions[0]
    )[-3:][::-1]

    pred_cols = st.columns(3)

    medals = [
        "🥇",
        "🥈",
        "🥉"
    ]

    for i, idx in enumerate(top_indices):

        class_name = CLASSES[idx]
        probability = predictions[0][idx]

        with pred_cols[i]:

            st.metric(
                label=f"{medals[i]} {class_name}",
                value=f"{probability:.1%}"
            )


    # =====================================================
    # PROBABILITY CHART
    # =====================================================
    st.write("")

    st.subheader("Class Probability Distribution")

    probability_df = pd.DataFrame({
        "Condition": CLASSES,
        "Probability": predictions[0]
    })

    probability_df = probability_df.sort_values(
        "Probability",
        ascending=False
    )

    chart_df = probability_df.set_index(
        "Condition"
    )[["Probability"]]

    st.bar_chart(
        chart_df,
        use_container_width=True
    )


    # =====================================================
    # ALL PROBABILITIES
    # =====================================================
    with st.expander(
        "View detailed class probabilities"
    ):

        display_df = probability_df.copy()

        display_df["Confidence"] = (
            display_df["Probability"] * 100
        ).round(2).astype(str) + "%"

        display_df = display_df[
            [
                "Condition",
                "Confidence"
            ]
        ]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# EMPTY STATE
# =========================================================
else:

    st.info(
        "Upload a solar panel image above to begin the inspection."
    )

    st.markdown("### Detectable Conditions")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.write("✓ **Clean**")
        st.write("🐦 **Bird Drop**")

    with c2:
        st.write("🌫️ **Dusty**")
        st.write("⚡ **Electrical Damage**")

    with c3:
        st.write("🔧 **Physical Damage**")
        st.write("❄️ **Snow Covered**")


# =========================================================
# DISCLAIMER
# =========================================================
st.divider()

st.caption(
    "This AI system is intended as an automated inspection aid. "
    "Important maintenance decisions should be confirmed through "
    "physical inspection by qualified personnel."
)


# =========================================================
# FOOTER
# =========================================================
st.markdown("""
<div class="footer">
SolarInspect AI • EfficientNet Solar Panel Defect Classification
</div>
""", unsafe_allow_html=True)