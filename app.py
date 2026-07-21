import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2

# ============================================
# 1. PAGE CONFIGURATION
# ============================================
st.set_page_config(page_title="AI Fruit Sorter", page_icon="🍎", layout="centered")

st.title("🍎 AI Fruit Freshness Classifier")
st.write("Upload a fruit image or open your camera, and the AI will instantly tell you if it's fresh or rotten!")

# ============================================
# 2. LOAD THE TRAINED MODEL
# ============================================
@st.cache_resource  # This caches the model so it loads only once (prevents slow reloading)
def load_model():
    model = tf.keras.models.load_model('fruits_model.h5')
    return model

model = load_model()

# The same categories the model was trained on (must be in the exact same order)
CATEGORIES = ["Fresh Apple", "Rotten Apple", 
              "Fresh Banana", "Rotten Banana", 
              "Fresh Strawberry", "Rotten Strawberry"]

# ============================================
# 3. PREDICTION FUNCTION (Reusable for both upload and camera)
# ============================================
def predict_fruit(image):
    """Process the image and make a prediction using the trained model."""
    
    # Display the image being analyzed
    st.image(image, caption='Image Being Analyzed', use_container_width=True)
    st.write("Analyzing... 🔍")
    
    # Convert the image to a NumPy array
    img_array = np.array(image)
    
    # If the image has an alpha channel (transparency) like some PNGs, remove it
    if img_array.shape[-1] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    
    # Resize the image to 64x64 (same as training)
    img_resized = cv2.resize(img_array, (64, 64))
    
    # Add batch dimension (the model expects a batch of images, not a single one)
    img_reshaped = np.expand_dims(img_resized, axis=0)
    
    # Make a prediction
    prediction = model.predict(img_reshaped)
    predicted_index = np.argmax(prediction)
    result = CATEGORIES[predicted_index]
    confidence = np.max(prediction) * 100
    
    # Display the result
    st.markdown("---")
    if "Fresh" in result:
        st.success(f"**Result: {result}** 🌟 (Confidence: {confidence:.2f}%)")
    else:
        st.error(f"**Result: {result}** ⚠️ (Confidence: {confidence:.2f}%)")

# ============================================
# 4. USER INTERFACE - CHOOSE INPUT METHOD
# ============================================
st.markdown("### Select Input Method:")
option = st.radio("How would you like to provide the image?", 
                  ("Upload from Device 📁", "Use Camera 📸"))

if option == "Upload from Device 📁":
    # File uploader for local images
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        predict_fruit(image)

elif option == "Use Camera 📸":
    # Camera input widget (automatically opens the device camera)
    camera_photo = st.camera_input("Point the camera at the fruit and hold steady...")
    if camera_photo is not None:
        image = Image.open(camera_photo)
        predict_fruit(image)