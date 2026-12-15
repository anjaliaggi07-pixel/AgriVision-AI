
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="AgriVision AI",
    page_icon="🌱",
    layout="wide"
)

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

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.title("🌱 AgriVision AI")
    st.caption("Smart Plant Health Intelligence")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Home", "Image Analysis", "Prediction History", "About Project"]
    )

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

        st.info(
            "Your image has been uploaded successfully. "
            "The trained AI prediction model will be connected "
            "in the next development stage."
        )

elif page == "Prediction History":

    st.title("📊 Prediction History")

    if st.session_state.history:
        st.dataframe(st.session_state.history)
    else:
        st.info("No analysis records are available in this session yet.")

elif page == "About Project":

    st.title("About AgriVision AI")

    st.write("""
    AgriVision AI is an AI-based plant health analysis project.

    The platform aims to help users identify plant health conditions
    using computer vision and a trained deep learning model.

    **Planned capabilities:**
    - Plant image analysis
    - AI-based health classification
    - Prediction history
    - Plant health insights
    - Recommendations
    """)

st.divider()
st.caption("AgriVision AI | Intelligent Agriculture Solution")
