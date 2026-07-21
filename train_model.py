import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# ============================================
# 1. DATA PREPARATION
# ============================================

# Define the main dataset directory and categories
main_folder = "Fresh_Rotten_Fruits/Dataset/Fruits"
CATEGORIES = ["Fresh_Apple", "Rotten_Apple",
              "Fresh_Banana", "Rotten_Banana",
              "Fresh_Strawberry", "Rotten_Strawberry"]
IMG_SIZE = 64

images_list = []
labels_list = []

print("1. Loading and Processing Images... ⌛")

# Loop through the folder structure: Fruits -> Apple/Banana/Strawberry -> Fresh/Rotten
for folder_name in os.listdir(main_folder):  # Apple, Banana, Strawberry
    folder_path = os.path.join(main_folder, folder_name)
    
    # Make sure it's a directory, not a file
    if not os.path.isdir(folder_path):
        continue

    for folder_name_1 in os.listdir(folder_path):  # Fresh, Rotten
        
        # Build the category name to match our CATEGORIES list (e.g., "Fresh_Apple")
        category_name = f"{folder_name_1}_{folder_name}"
        
        # Skip if the folder name doesn't match our expected categories
        if category_name not in CATEGORIES:
            continue
            
        # Get the numeric label (0 to 5)
        current_label = CATEGORIES.index(category_name)
        folder_path_1 = os.path.join(folder_path, folder_name_1)

        # Read each image in the folder
        for image_name in os.listdir(folder_path_1):
            try:
                img_path = os.path.join(folder_path_1, image_name)
                
                # Read the image in color (BGR format by default in OpenCV)
                img_array = cv2.imread(img_path)
                # Convert from BGR (OpenCV) to RGB (Matplotlib/Human vision)
                img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
                
                # Resize to uniform dimensions
                new_array = cv2.resize(img_array, (IMG_SIZE, IMG_SIZE))
                images_list.append(new_array)
                labels_list.append(current_label)
            except Exception as e:
                # Skip corrupted or unreadable files
                pass

# ============================================
# 2. DATA PREPROCESSING
# ============================================

# Convert lists to NumPy arrays and reshape for CNN input
# Shape: (number_of_images, 64, 64, 3) -> 3 channels for RGB
X = np.array(images_list).reshape(-1, IMG_SIZE, IMG_SIZE, 3)
X = X / 255.0  # Normalize pixel values from [0, 255] to [0, 1]
y = np.array(labels_list)

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Data Loaded! Training Images: {len(X_train)}, Testing Images: {len(X_test)}")

# ============================================
# 3. BUILD THE CNN MODEL
# ============================================

print("2. Building the AI Model... 🧠")

model = Sequential([
    # First convolutional block
    Conv2D(64, (3, 3), activation="relu", input_shape=(64, 64, 3)),
    MaxPooling2D(pool_size=(2, 2)),

    # Second convolutional block
    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),

    # Flatten the feature maps into a 1D vector
    Flatten(),

    # Dense (fully connected) layers
    Dense(128, activation="relu"),
    Dropout(0.5),  # Drop 50% of neurons randomly to prevent overfitting
    Dense(64, activation="relu"),
    Dense(32, activation="relu"),

    # Output layer: 6 neurons for 6 categories, softmax converts to probabilities
    Dense(6, activation="softmax")
])

# Compile the model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)

# Display model architecture summary
model.summary()

# ============================================
# 4. TRAIN THE MODEL
# ============================================

print("3. Training Started (The Model is Learning)... 📚")
history = model.fit(X_train, y_train, batch_size=10, epochs=15, validation_split=0.1)
print("Training Complete! ✅")

# ============================================
# 5. EVALUATE THE MODEL
# ============================================

print("4. Final Exam (Moment of Truth)... 📑")
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=2)

print(f"\n====================")
print(f"Model Accuracy: {test_accuracy * 100:.2f}%")
print(f"====================\n")

# ============================================
# 6. SAVE THE MODEL
# ============================================

model.save('fruits_model.h5')
print("Model Saved Successfully! 📰")

# ============================================
# 7. TEST ON A SINGLE IMAGE
# ============================================

print("\n5. Testing on a Sample Image... 🖼️")

# Pick a specific image from our list (index 89)
img_index = 89
img = images_list[img_index]  # Original image (for display)
label = labels_list[img_index]  # True label

# Normalize the image (same preprocessing as training)
img_normalized = img / 255.0

# Make a prediction
# We wrap it in np.array([]) to create a batch of size 1
prediction = model.predict(np.array([img_normalized]))
predicted_label = np.argmax(prediction)

# Display the image with true and predicted labels
plt.figure()
plt.imshow(img)
plt.title(f"Truth: {CATEGORIES[label]} | Prediction: {CATEGORIES[predicted_label]}")
plt.axis('off')
plt.show()

# ============================================
# 8. OPTIONAL: PLOT TRAINING HISTORY
# ============================================

# Plot training & validation accuracy and loss
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss Over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()