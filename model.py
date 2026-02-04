import streamlit as st
from tensorflow import keras
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import time

# ===============================
# Page Config
# ===============================
st.set_page_config(page_title="Letter Prediction A-Z", layout="wide")

# ===============================
# CSS Styling
# ===============================
st.markdown("""
<style>
.main-title {
    background: linear-gradient(90deg, #6a11cb, #2575fc);
    color: white;
    padding: 25px;
    text-align: center;
    border-radius: 15px;
    font-size: 38px;
    font-weight: 800;
    box-shadow: 0 6px 20px rgba(0,0,0,0.35);
    margin-bottom: 20px;
}
.signature {
    text-align: center;
    color: #FFD700;
    font-weight: 600;
    font-size: 18px;
}
.stApp {
    background: linear-gradient(120deg, #654ea3, #eaafc8);
}
.stButton>button {
    background: linear-gradient(45deg, #6a11cb, #2575fc);
    color: white !important;
    border-radius: 10px;
    font-weight: bold;
}
</style>

<div class="main-title">🔤 Letter Prediction A to Z</div>
<div class="signature">
by Eng. Ezz Afify 💻🤍 Eng. Samir Gamal<br>
Supervisors: Eng. Mohamed Ammar 💻🤍  Eng. Menna Elkahky
</div>
""", unsafe_allow_html=True)

# ===============================
# Load Model
# ===============================
model_path = "project_nti/model_epoch_12.h5"
model = keras.models.load_model(model_path)

class_names = [
    "A","B","C","D","E","F","G","H","I","J",
    "K","L","M","N","O","P","Q","R","S","T",
    "nothing","space","U","V","W","X","Y","Z"
]

# ===============================
# Upload Image
# ===============================
uploaded_file = st.file_uploader(
    "📤 Upload a picture of the letter",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:
    img = Image.open(uploaded_file).resize((128, 128))
    st.image(img, caption="Uploaded Image", width=250)

    # Predict Button
    if st.button("🚀 Predict Letter"):
        with st.spinner("Predicting..."):
            time.sleep(1)

            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0

            prediction = model.predict(img_array)

        pred_index = np.argmax(prediction[0])
        pred_class = class_names[pred_index]

        st.markdown(
            f"<h2 style='text-align:center;'>Prediction: "
            f"<span style='color:#6a11cb'>{pred_class}</span></h2>",
            unsafe_allow_html=True
        )

# ===============================
# Footer
# ===============================
st.markdown("""
<hr>
<center>
<b>Deep Learning Letter System</b><br>
CNN + Streamlit 
</center>
""", unsafe_allow_html=True)
