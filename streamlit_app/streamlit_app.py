
import streamlit as st
from PIL import Image
import numpy as np
import os
import tensorflow as tf

st.set_page_config(page_title="Aerial Classifier", layout="centered")

st.title("Aerial Object Classification — Bird vs Drone")
st.write("Upload an image and the model will predict Bird or Drone.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])
model_path = "models/best_model.h5"

@st.cache_resource
def load_model(path):
    if os.path.exists(path):
        model = tf.keras.models.load_model(path)
        return model
    return None

model = load_model(model_path)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)
    st.write("")
    st.write("Classifying...")
    img = image.resize((224,224))
    x = np.array(img)/255.0
    x = np.expand_dims(x,0)
    if model:
        preds = model.predict(x)
        # assume binary with sigmoid or softmax
        if preds.shape[-1] == 1:
            prob = float(preds[0][0])
            label = "Drone" if prob>0.5 else "Bird"
            confidence = prob if prob>0.5 else 1-prob
        else:
            idx = int(preds.argmax())
            labels = ["Bird","Drone"]
            label = labels[idx] if idx < len(labels) else str(idx)
            confidence = float(preds[0][idx])
        st.success(f"Prediction: **{label}** — Confidence: **{confidence:.2f}**")
    else:
        st.warning("No model found at `models/best_model.h5`. Place your trained model there.")
