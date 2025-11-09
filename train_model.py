import os
import cv2
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# --- Configuration ---
SEGMENTED_DATA_FOLDER = "segmented_data"
MODEL_FILENAME = "captcha_model.h5"
LABEL_BINARIZER_FILENAME = "label_binarizer.pkl"

IMAGE_WIDTH = 20  # Resize all character images to this
IMAGE_HEIGHT = 20

# --- Load Data ---
data = []
labels = []

print("Loading segmented images for training...")

for char_folder in os.listdir(SEGMENTED_DATA_FOLDER):
    folder_path = os.path.join(SEGMENTED_DATA_FOLDER, char_folder)
    
    # The folder name is the label (e.g., "A", "B", "1")
    if not os.path.isdir(folder_path):
        continue
        
    for char_image_file in os.listdir(folder_path):
        image_path = os.path.join(folder_path, char_image_file)
        
        try:
            # Read image in grayscale
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            
            # Resize to standard dimensions
            image = cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT))
            
            # Add a channel dimension (Keras needs this)
            image = np.expand_dims(image, axis=2)
            
            data.append(image)
            labels.append(char_folder)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")

print(f"Loaded {len(data)} images.")

# --- Preprocess Data ---

# Rescale pixel values from [0, 255] to [0, 1]
data = np.array(data, dtype="float") / 255.0
labels = np.array(labels)

# Split into training and validation sets (80% train, 20% test)
(X_train, X_test, Y_train, Y_test) = train_test_split(data, labels, test_size=0.2, random_state=42)

# Convert labels from strings to one-hot encoding (e.g., "A" -> [1, 0, 0...])
lb = LabelBinarizer()
Y_train = lb.fit_transform(Y_train)
Y_test = lb.transform(Y_test)

# --- Build the CNN Model ---
model = Sequential()
input_shape = (IMAGE_HEIGHT, IMAGE_WIDTH, 1) # 1 for grayscale

# Layer 1: Convolution + Pooling
model.add(Conv2D(32, (3, 3), padding="same", activation="relu", input_shape=input_shape))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Layer 2: Convolution + Pooling
model.add(Conv2D(64, (3, 3), padding="same", activation="relu"))
model.add(MaxPooling2D(pool_size=(2, 2)))

# Layer 3: Flatten and Dense
model.add(Flatten())
model.add(Dense(512, activation="relu"))
model.add(Dropout(0.5)) # Dropout to prevent overfitting

# Output Layer
model.add(Dense(len(lb.classes_), activation="softmax"))

# Compile the model
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

print("Model summary:")
model.summary()

# --- Train the Model ---
print("Training model...")

# Use EarlyStopping to avoid overfitting
stopper = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

history = model.fit(
    X_train, Y_train,
    validation_data=(X_test, Y_test),
    batch_size=32,
    epochs=50, # Set a high number, EarlyStopping will handle the rest
    callbacks=[stopper],
    verbose=1
)

# --- Save Model and Binarizer ---
print("Training complete. Saving model...")

model.save(MODEL_FILENAME)
with open(LABEL_BINARIZER_FILENAME, "wb") as f:
    pickle.dump(lb, f)

print(f"Model saved to {MODEL_FILENAME}")
print(f"Label binarizer saved to {LABEL_BINARIZER_FILENAME}")