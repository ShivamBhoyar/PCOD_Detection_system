import os
import numpy as np
import tensorflow as tf
import cv2
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="PCOD Detection App",
    page_icon="🔬",
    layout="centered"
)

st.markdown("""
    <style>
    .stApp {
        max-width: 800px;
        margin: 0 auto;
        overflow: hidden;
    }
    ::-webkit-scrollbar {
        display: none;
    }
    .upload-prompt {
        text-align: center;
        padding: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

MODEL_PATH = os.path.join("models", "pcos_cnn_model.h5")

@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None

def process_image(image):
    img_array = np.array(image)
    if len(img_array.shape) == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    img_array = cv2.resize(img_array, (128, 128))
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def main():
    model = load_model()
    if model is None:
        return

    st.title("🔬 PCOD Detection System")
    st.write("Upload an ultrasound image to detect PCOD")

    uploaded_file = st.file_uploader("Choose an ultrasound image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)

        with col2:
            classify_button = st.button("Classify Image")

            if classify_button:
                with st.spinner("Analyzing image..."):
                    img_array = process_image(image)
                    prediction = model.predict(img_array)[0][0]
                    
                    if prediction < 0.5:
                        st.error("✅ PCOD Detected")
                    else:
                        st.success("✅ No PCOD Detected")

if __name__ == "__main__":
    main()
