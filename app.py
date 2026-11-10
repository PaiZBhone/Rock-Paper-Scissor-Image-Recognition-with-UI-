import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="Rock Paper Scissors AI", page_icon="✊", layout="centered"
)

MODEL_PATH = Path(__file__).parent / "rps_model_BEST.h5"
LABELS = ["Paper", "Rock", "Scissors"]


@st.cache_resource
def load_rps_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


st.title("✊ Rock Paper Scissors AI")
st.write(
    "An AI-powered hand gesture recognition application "
    "built using a Convolutional Neural Network (CNN)."
)

st.divider()

st.subheader("Choose Input Method")


input_method = st.radio(
    "How would you like to test the AI?",
    ["Upload Image", "Use Camera"],
    horizontal=True,
)
st.write("For now Camera Testing is unavaliable.")

if input_method == "Upload Image":
    uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
else:
    uploaded_file = st.camera_input("Show Rock, Paper, or Scissors to your camera")

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded hand gesture", use_container_width=True)

    if st.button("Predict Gesture", type="primary"):
        # Step 1: Get image dimensions
        width, height = image.size
        side = min(width, height)

        # Step 2: Calculate center crop
        left = (width - side) // 2
        top = (height - side) // 2

        # Step 3: Crop image
        cropped_image = image.crop((left, top, left + side, top + side))

        # Step 4: Resize to model input size
        resized_image = cropped_image.resize((150, 150))

        # Display what the AI sees
        st.image(resized_image, caption="Image sent to the AI", width=250)

        # Step 5: Normalize image
        image_array = np.asarray(resized_image, dtype=np.float32) / 255.0

        image_batch = np.expand_dims(image_array, axis=0)

        # Step 6: Predict
        with st.spinner("AI is analyzing your image..."):
            model = load_rps_model()
            prediction = model.predict(image_batch, verbose=0)[0]

        predicted_index = int(np.argmax(prediction))
        predicted_label = LABELS[predicted_index]
        confidence = float(prediction[predicted_index]) * 100

        # Step 7: Display results
        st.success(f"Prediction: {predicted_label}")
        st.metric("Model confidence", f"{confidence:.2f}%")

        st.subheader("Prediction Probabilities")

        for label, probability in zip(LABELS, prediction):
            st.write(f"{label}: {float(probability) * 100:.2f}%")
            st.progress(float(probability))

st.divider()
st.caption("CSC447 Image Processing Project | CNN with TensorFlow")
