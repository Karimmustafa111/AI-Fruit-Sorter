import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Rescaling
from tensorflow.keras.utils import image_dataset_from_directory
import os
import shutil

# ============================================
# 1. REORGANIZE FOLDERS (Optional - Run Once)
# ============================================
old_main = r"E:\data_science\Fresh_Rotten_Fruits\Dataset\Fruits"
new_main = r"E:\data_science\Fresh_Rotten_Fruits\Dataset\Master_Fruits"

os.makedirs(new_main, exist_ok=True)

print("Reorganizing folders... ⏳")
for fruit in os.listdir(old_main):
    fruit_path = os.path.join(old_main, fruit)
    if not os.path.isdir(fruit_path):
        continue

    for condition in os.listdir(fruit_path):
        condition_path = os.path.join(fruit_path, condition)
        new_folder_name = f"{condition}_{fruit}"
        new_folder_path = os.path.join(new_main, new_folder_name)
        shutil.copytree(condition_path, new_folder_path, dirs_exist_ok=True)
        print(f"✅ Folder ready: {new_folder_name}")

print("Process completed! 🚀")

# ============================================
# 2. DATA PREPARATION
# ============================================
main_folder = r"E:\data_science\Fresh_Rotten_Fruits\Dataset\Master_Fruits"
IMG_SIZE = 64
BATCH_SIZE = 10

print("1. Loading and Processing Images Using Keras Utils... ⌛")

train_dataset = image_dataset_from_directory(
    main_folder,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

validation_dataset = image_dataset_from_directory(
    main_folder,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

CATEGORIES = train_dataset.class_names
print(f"Categories found: {CATEGORIES}")

# ============================================
# 3. BUILD THE CNN MODEL
# ============================================
print("2. Building the AI Model... 🧠")

model = Sequential([
    Rescaling(1./255, input_shape=(IMG_SIZE, IMG_SIZE, 3)),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(128, (3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),

    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(64, activation="relu"),
    Dense(32, activation="relu"),
    Dense(len(CATEGORIES), activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"]
)

model.summary()

# ============================================
# 4. TRAIN THE MODEL
# ============================================
print("3. Training Started (The Model is Learning)... 📚")
history = model.fit(
    train_dataset,
    epochs=15,
    validation_data=validation_dataset
)
print("Training Complete! ✅")

# ============================================
# 5. EVALUATE THE MODEL
# ============================================
print("4. Final Exam (Moment of Truth)... 📑")
test_loss, test_accuracy = model.evaluate(validation_dataset, verbose=2)

print(f"\n====================")
print(f"Model Accuracy: {test_accuracy * 100:.2f}%")
print(f"====================\n")

model.save('fruits_model.h5')
print("Model Saved Successfully! 📰")

# ============================================
# 6. TEST ON A SINGLE IMAGE
# ============================================
print("\n5. Testing on a Sample Image... 🖼️")

for images, labels in validation_dataset.take(1):
    sample_image = images[0].numpy().astype("uint8")
    true_label = labels[0].numpy()

    prediction = model.predict(np.expand_dims(sample_image, axis=0))
    predicted_label = np.argmax(prediction)

    plt.figure()
    plt.imshow(sample_image)
    plt.title(f"Truth: {CATEGORIES[true_label]} | Prediction: {CATEGORIES[predicted_label]}")
    plt.axis('off')
    plt.show()
    break

# ============================================
# 7. PLOT TRAINING HISTORY
# ============================================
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