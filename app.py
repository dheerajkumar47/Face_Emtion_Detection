import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
import numpy as np

# Load your trained model
model = load_model('emotion_model.h5')  # make sure this is trained on 48x48 images
class_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']  # adjust based on your model

# Streamlit UI
st.title("Face Emotion Detector")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')

    # Resize to model input shape
    image_resized = image.resize((48, 48))
    img_array = np.array(image_resized)
    img_array = np.expand_dims(img_array, axis=0)  # shape: (1, 48, 48, 3)
    img_array = img_array / 255.0  # Normalize

    # Predict the emotion
    predictions = model.predict(img_array)
    predicted_class = class_labels[np.argmax(predictions)]

    # Display the result
    st.image(image, caption='Uploaded Image.', use_container_width=True)
    st.markdown(f"### Predicted Emotion: **{predicted_class}**")
