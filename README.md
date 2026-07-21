# AI-Fruit-Sorter
AI Fruit Freshness Classifier

# 🍎 AI Fruit Freshness Classifier

An end-to-end Computer Vision and Deep Learning system built to classify fruits (Apples, Bananas, Strawberries) into **Fresh** or **Rotten** categories. 

## 🚀 Project Overview
This project goes beyond a simple script; it is a fully deployed web application. By leveraging Deep Learning, the system can instantly analyze fruits either through uploaded images or a real-time camera feed[cite: 3].

## ✨ Key Features
- **Custom CNN Architecture:** Built entirely from scratch using TensorFlow and Keras[cite: 4].
- **Real-Time Detection:** Integrated with an interactive `Streamlit` interface that supports live camera input[cite: 3].
- **Data Optimization:** Utilized `image_dataset_from_directory` for efficient batching and included `Rescaling` and `Dropout` layers to prevent overfitting[cite: 4, 5].

## 🧠 Model Performance
The Convolutional Neural Network (CNN) was trained on a categorized dataset and achieved a highly reliable **Validation Accuracy of 87.62%**[cite: 5].

## 🛠️ Tech Stack
- **Deep Learning & AI:** TensorFlow, Keras
- **Computer Vision:** OpenCV (`cv2`)[cite: 3]
- **Web Interface (Deployment):** Streamlit[cite: 3]
- **Data Manipulation & Visualization:** NumPy, Matplotlib, Pillow (`PIL`)[cite: 3, 4]

## 💻 How to Run Locally
1. Clone this repository.
2. Install the required dependencies: `pip install -r requirements.txt`
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
