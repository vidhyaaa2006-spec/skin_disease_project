import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import pandas as pd
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Skin Disease Detector", layout="wide")

# ---------------- UI STYLE ----------------
st.markdown("""
<style>
.title {
    text-align: center;
    color: #0b3d91;
    font-size: 40px;
    font-weight: bold;
}
.box {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0px 0px 10px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="title">🩺 Skin Disease Detection System</p>', unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model.h5")
    model(np.zeros((1, 224, 224, 3)))
    return model

model = load_model()

# ---------------- CLASS LABELS ----------------
class_names = ["Acne", "Eczema", "Melanoma", "Normal Skin"]

# ---------------- DISEASE INFO ----------------
info = {
    "Acne": ("Clogged pores causing pimples.", "Wash face regularly.", "Mild"),
    "Eczema": ("Dry itchy skin.", "Use moisturizer.", "Moderate"),
    "Melanoma": ("Skin cancer.", "Consult doctor immediately.", "High"),
    "Normal Skin": ("Healthy skin.", "Maintain routine.", "None")
}

# ---------------- PREPROCESS ----------------
def preprocess(img):
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    return np.expand_dims(img, axis=0)

# ---------------- PATIENT HISTORY FILE ----------------
HISTORY_FILE = "patient_history.csv"

if not os.path.exists(HISTORY_FILE):
    pd.DataFrame(columns=[
        "Name", "Age", "Disease", "Confidence", "Severity"
    ]).to_csv(HISTORY_FILE, index=False)

# ---------------- SIDEBAR ----------------
st.sidebar.title("👤 Patient Details")
name = st.sidebar.text_input("Name")
age = st.sidebar.number_input("Age", 1, 100)

view_history = st.sidebar.checkbox("📜 View Patient History")

# ---------------- FILE UPLOAD ----------------
file = st.file_uploader("📤 Upload Skin Image", type=["jpg", "png", "jpeg"])

if file:
    image = Image.open(file)

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("🔍 Analyze"):
        img_array = preprocess(image)

        pred = model.predict(img_array)
        idx = np.argmax(pred)
        disease = class_names[idx]
        conf = pred[0][idx] * 100

        desc, prec, sev = info[disease]

        # ---------------- DISPLAY ----------------
        with col2:
            st.markdown('<div class="box">', unsafe_allow_html=True)

            st.subheader("🧠 Result")
            st.write("**Patient:**", name)
            st.write("**Age:**", age)
            st.write("**Disease:**", disease)
            st.write(f"**Confidence:** {conf:.2f}%")

            st.subheader("📖 Description")
            st.write(desc)

            st.subheader("🛡 Precaution")
            st.write(prec)

            st.subheader("⚠ Severity")
            st.write(sev)

            st.markdown('</div>', unsafe_allow_html=True)

        # ---------------- SAVE HISTORY ----------------
        new_data = pd.DataFrame([{
            "Name": name,
            "Age": age,
            "Disease": disease,
            "Confidence": round(conf, 2),
            "Severity": sev
        }])

        new_data.to_csv(HISTORY_FILE, mode='a', header=False, index=False)

        st.success("✅ Record Saved Successfully")

        # ---------------- EXTRA FEATURE ----------------
        st.subheader("💡 Health Tips")
        st.write("""
        - Drink water regularly 💧  
        - Avoid direct sunlight ☀️  
        - Keep skin clean 🧼  
        - Consult doctor if severe 🧑‍⚕️  
        """)

        # ---------------- DOWNLOAD REPORT ----------------
        st.download_button(
            "📄 Download Report",
            new_data.to_csv(index=False),
            "report.csv",
            "text/csv"
        )

# ---------------- VIEW HISTORY ----------------
if view_history:
    st.subheader("📜 Patient History")
    df = pd.read_csv(HISTORY_FILE)
    st.dataframe(df)

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown("🏥 Smart AI Medical System")