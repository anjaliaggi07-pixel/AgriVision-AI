
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
from pathlib import Path
import json
from datetime import datetime

st.set_page_config(
    page_title="AgriVision AI",
    page_icon="🌱",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "weighted_finetuned_mobilenetv2.keras"
CONFIG_PATH = BASE_DIR / "model_config.json"

st.markdown("""
<style>
.stApp {
    background-color: #f4f8f3;
}
.main-title {
    color: #176b3a;
    font-size: 42px;
    font-weight: 800;
}
.subtitle {
    color: #607568;
    font-size: 17px;
}
.info-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e1eadf;
    margin-bottom: 15px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


def load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError("model_config.json not found.")

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    return config


def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = image_array / 127.5 - 1.0
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


if "history" not in st.session_state:
    st.session_state.history = []

if "page" not in st.session_state:
    st.session_state.page = "Home"

with st.sidebar:
    st.title("🌱 AgriVision AI")
    st.caption("Smart Plant Health Intelligence")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Home", "Image Analysis", "Prediction History", "About Project"],
        index=[
            "Home",
            "Image Analysis",
            "Prediction History",
            "About Project"
        ].index(st.session_state.page)
    )

    st.session_state.page = page

    st.divider()
    st.caption("AI-powered agriculture platform")


if page == "Home":

    st.markdown(
        '<div class="main-title">AgriVision AI 🌿</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Intelligent Plant Health and Stress Detection System</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown("""
    <div class="info-card">
    <h2>Welcome to smarter plant healthcare!</h2>
    <p>
    AgriVision AI is designed to help identify plant health problems
    through artificial intelligence and image analysis.
    Upload a plant image to begin your analysis.
    </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
        <h3>🌿 Plant Analysis</h3>
        <p>Upload plant images for AI-based analysis.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
        <h3>📊 Prediction History</h3>
        <p>Review analysis records from your current session.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
        <h3>💡 Smart Insights</h3>
        <p>Explore plant health information and recommendations.</p>
        </div>
        """, unsafe_allow_html=True)

    if st.button("Start Plant Analysis", type="primary"):
        st.session_state.page = "Image Analysis"
        st.rerun()


elif page == "Image Analysis":

    st.title("🌿 Plant Image Analysis")
    st.write("Upload a clear image of your plant to get started.")

    uploaded_file = st.file_uploader(
        "Choose a plant image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

        if st.button("Analyze Plant Image", type="primary"):

            try:
                with st.spinner("AI model is analyzing your image..."):

                    config = load_config()
                    model = load_model()

                    categories = config["output_categories"]
                    thresholds = config["decision_thresholds"]

                    input_image = preprocess_image(image)

                    predictions = model.predict(
                        input_image,
                        verbose=0
                    )[0]

                    if len(predictions) != len(categories):
                        raise ValueError(
                            "Model output count does not match configuration."
                        )

                    st.session_state.latest_predictions = {
                        category: float(score)
                        for category, score in zip(categories, predictions)
                    }

                    st.session_state.latest_thresholds = thresholds

                    st.session_state.history.append({
                        "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "Image": uploaded_file.name,
                        **{
                            category: f"{float(score) * 100:.2f}%"
                            for category, score in zip(categories, predictions)
                        }
                    })

                st.success("Image analysis completed!")

            except Exception as error:
                st.error(f"Prediction failed: {error}")

        if "latest_predictions" in st.session_state:

            st.subheader("📊 AI Prediction Results")

            for category, score in st.session_state.latest_predictions.items():

                threshold = float(
                    st.session_state.latest_thresholds[category]
                )

                detected = score >= threshold

                st.write(
                    f"**{category}:** {score * 100:.2f}%"
                )

                st.progress(
                    min(max(score, 0.0), 1.0)
                )

                if detected:
                    st.success(
                        f"{category} detected "
                        f"(threshold: {threshold:.2f})"
                    )
                else:
                    st.info(
                        f"{category} not detected "
                        f"(threshold: {threshold:.2f})"
                    )

            st.warning(
                "AI predictions are model estimates, not a substitute "
                "for expert agricultural diagnosis."
            )


elif page == "Prediction History":

    st.title("📊 Prediction History")

    if st.session_state.history:
        st.dataframe(
            st.session_state.history,
            use_container_width=True
        )
    else:
        st.info("No analysis records are available in this session yet.")


elif page == "About Project":

    st.title("About AgriVision AI")

    st.write("""
    AgriVision AI is an AI-based plant health analysis project.

    The platform uses computer vision and a trained MobileNetV2
    deep learning model to analyse plant images.

    **Features:**
    - Plant image analysis
    - AI-based health predictions
    - Confidence scores
    - Prediction history
    - Plant health insights
    """)

st.divider()
st.caption("AgriVision AI | Intelligent Agriculture Solution")
