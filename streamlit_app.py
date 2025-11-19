import streamlit as st
from PIL import Image
import numpy as np
import os
import tensorflow as tf

st.set_page_config(page_title="Aerial Classifier", layout="centered")

st.title("Aerial Object Classification — Bird vs Drone")
st.write("Upload an image and the model will predict Bird or Drone. If no trained model is provided, a lightweight placeholder model will be created for demonstration. Replace models/best_model.h5 with your trained model for real predictions.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])
model_path = "models/best_model.h5"

@st.cache_resource
def load_or_create_model(path):
    if os.path.exists(path):
        try:
            model = tf.keras.models.load_model(path)
            return model, True
        except Exception as e:
            st.warning(f"Found model but failed to load: {e}. Creating a fallback model.")
    # Create a tiny placeholder model and save it
    from tensorflow.keras import layers, models
    model = models.Sequential([
        layers.Input(shape=(224,224,3)),
        layers.Rescaling(1./255),
        layers.Conv2D(8,(3,3),activation='relu'),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(8, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    # Save model directory if possible
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model.save(path)
    except Exception as e:
        st.info(f"Could not save fallback model to disk: {e}")
    return model, False

model, loaded = load_or_create_model(model_path)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)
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
        st.warning("Model not available.")
else:
    st.info("Upload an image to get started.")

st.markdown('---')
st.markdown('**Deployment notes:** For real deployment, upload your trained Keras model `best_model.h5` into the `models/` folder in this repository.')
