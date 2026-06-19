import streamlit as st
from PIL import Image
import re
from app import final_prediction, extract_text_from_image

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(page_title="TruthLens", page_icon="🔍", layout="wide")

# ---------------- ENTRY PAGE STATE ---------------- #
if "entered" not in st.session_state:
    st.session_state.entered = False

# ---------------- ENTRY PAGE ---------------- #
if not st.session_state.entered:

    st.markdown("""
    <style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        color: white;
    }
    .center-box {
        text-align: center;
        margin-top: 200px;
    }
    .main-title {
        font-size: 70px;
        font-weight: bold;
        color: #00FFD1;
    }
    .tagline {
        font-size: 22px;
        color: #d1d5db;
        margin-bottom: 30px;
    }
    .stButton>button {
        background-color: #00FFD1;
        color: black;
        border-radius: 10px;
        font-weight: bold;
        height: 50px;
        width: 250px;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="center-box">
        <div class="main-title">🔍 TruthLens</div>
        <div class="tagline">See Beyond the Headlines</div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🚀 Click to Enter TruthLens"):
        st.session_state.entered = True
        st.rerun()

    st.stop()

# ---------------- OCR CLEAN FUNCTION ---------------- #
def clean_ocr_text(text):
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s.,!?]", "", text)
    return text.strip()

# ---------------- PREMIUM CSS ---------------- #
st.markdown("""
<style>
.main { background-color: #0e1117; }
.title { font-size: 42px; font-weight: bold; text-align: center; color: #00FFD1; }
.subtitle { text-align: center; color: #9aa0a6; margin-bottom: 25px; }
.stButton>button {
    background-color: #00FFD1;
    color: black;
    border-radius: 8px;
    font-weight: bold;
    height: 45px;
}
.real {color: #00FF7F; font-size: 22px; font-weight: bold;}
.fake {color: #FF4B4B; font-size: 22px; font-weight: bold;}
.mid {color: #FFD700; font-size: 22px; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ---------------- #
st.markdown('<div class="title">🔍 TruthLens</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Powered Fake News Detection</div>', unsafe_allow_html=True)

# ---------------- MODE SELECT ---------------- #
mode = st.radio(
    "Select Input Type:",
    ["📝 Text Input", "📷 Image Input"],
    horizontal=True
)

# ---------------- BACKEND CHECK ---------------- #
try:
    st.success("Backend Loaded ✅")
except Exception as e:
    st.error(f"Error loading backend: {e}")

# ================= TEXT MODE ================= #
if mode == "📝 Text Input":

    st.markdown("### 📝 Enter News Text")
    text = st.text_area("", height=150, placeholder="Paste your news here...")

    if st.button("🚀 Analyze News"):

        if text.strip() == "":
            st.warning("⚠️ Please enter some text")
        else:
            with st.spinner("🧠 Analyzing... Please wait ⏳"):
                try:
                    result = final_prediction(text)

                    st.markdown("## 🔍 Analysis Results")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric("ML Prediction", result["ML Prediction"])
                        st.metric("Similarity Score", result["Similarity Score"])

                    with col2:
                        st.metric("NLI Result", result["NLI Result"])
                        st.metric("Confidence", result["Confidence"])

                    st.progress(int(result["Confidence"] * 100))

                    st.markdown("---")

                    st.subheader("🧠 Extracted Info")
                    st.write("Entities:", result["Entities"])
                    st.write("Search Query:", result["Search Query"])

                    st.markdown("---")

                    st.subheader("📚 Evidence")

                    with st.expander("📖 Wikipedia Evidence"):
                        st.write(result["Wikipedia Evidence"])

                    with st.expander("📰 News Evidence"):
                        st.write(result["News Evidence"])

                    st.markdown("---")

                    st.subheader("🌐 Top News Articles")

                    if result.get("Top Articles"):
                        for i, link in enumerate(result["Top Articles"]):
                            st.markdown(f"📰 [Article {i+1}]({link})")
                    else:
                        st.write("No articles found")

                    if result.get("Best Evidence"):
                        st.subheader("🎯 Best Evidence")
                        st.info(result["Best Evidence"])

                    st.markdown("---")

                    st.subheader("✅ Final Verdict")

                    if "Fake" in result["Final Result"]:
                        st.markdown(f'<div class="fake">{result["Final Result"]}</div>', unsafe_allow_html=True)
                    elif "Likely" in result["Final Result"]:
                        st.markdown(f'<div class="mid">{result["Final Result"]}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="real">{result["Final Result"]}</div>', unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"❌ Error in prediction: {e}")

# ================= IMAGE MODE ================= #
if mode == "📷 Image Input":

    st.subheader("📷 Analyze News from Image")

    uploaded_file = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:

        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)

        extracted_text = extract_text_from_image(image)
        extracted_text = clean_ocr_text(extracted_text)

        st.subheader("📝 Extracted Text")
        st.code(extracted_text if extracted_text else "No text detected")

        if st.button("🔍 Analyze Image News"):

            if extracted_text.strip() == "":
                st.warning("⚠️ No text found in image")

            else:
                with st.spinner("🧠 Analyzing Image... ⏳"):
                    try:
                        result = final_prediction(extracted_text)

                        st.subheader("🔍 Analysis Results")

                        col1, col2 = st.columns(2)

                        with col1:
                            st.metric("ML Prediction", result["ML Prediction"])
                            st.metric("Similarity Score", result["Similarity Score"])

                        with col2:
                            st.metric("NLI Result", result["NLI Result"])
                            st.metric("Confidence", result["Confidence"])

                        st.progress(int(result["Confidence"] * 100))

                        st.markdown("---")

                        st.subheader("🧠 Extracted Info")
                        st.write("Entities:", result["Entities"])
                        st.write("Search Query:", result["Search Query"])

                        st.markdown("---")

                        st.subheader("📚 Evidence")

                        with st.expander("📖 Wikipedia Evidence"):
                            st.write(result["Wikipedia Evidence"])

                        with st.expander("📰 News Evidence"):
                            st.write(result["News Evidence"])

                        st.markdown("---")

                        st.subheader("🌐 Top News Articles")

                        if result.get("Top Articles"):
                            for i, link in enumerate(result["Top Articles"]):
                                st.markdown(f"📰 [Article {i+1}]({link})")
                        else:
                            st.write("No articles found")

                        if result.get("Best Evidence"):
                            st.subheader("🎯 Best Evidence")
                            st.info(result["Best Evidence"])

                        st.markdown("---")

                        st.subheader("✅ Final Verdict")

                        if "Fake" in result["Final Result"]:
                            st.markdown(f'<div class="fake">{result["Final Result"]}</div>', unsafe_allow_html=True)
                        elif "Likely" in result["Final Result"]:
                            st.markdown(f'<div class="mid">{result["Final Result"]}</div>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div class="real">{result["Final Result"]}</div>', unsafe_allow_html=True)

                    except Exception as e:
                        st.error(f"❌ Error analyzing image: {e}")