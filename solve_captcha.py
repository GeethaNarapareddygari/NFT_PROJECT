import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model
import pyttsx3  # For text-to-speech
import os

# --- Configuration ---
MODEL_FILENAME = "captcha_model.h5"
LABEL_BINARIZER_FILENAME = "label_binarizer.pkl"
IMAGE_TO_SOLVE = "unseen_captcha.png" # The file you want to solve

# These values MUST match train_model.py
IMAGE_WIDTH = 20
IMAGE_HEIGHT = 20

# These values MUST match prepare_data.py
MAX_CHAR_WIDTH_RATIO = 1.5 
MIN_CHAR_WIDTH = 15

# --- Load Model and Binarizer ---
print("Loading model and label binarizer...")
try:
    model = load_model(MODEL_FILENAME)
    with open(LABEL_BINARIZER_FILENAME, "rb") as f:
        lb = pickle.load(f)
except IOError:
    print(f"Error: Could not find '{MODEL_FILENAME}' or '{LABEL_BINARIZER_FILENAME}'.")
    print("Please make sure you have run train_model.py successfully.")
    exit()

# --- Initialize TTS Engine ---
engine = pyttsx3.init()

# --- Preprocessing Function ---
# This function applies the *same* logic as prepare_data.py
def segment_image(image_path):
    # Read the image in grayscale
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Add padding (same as in prepare_data.py)
    gray = cv2.copyMakeBorder(gray, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=[255, 255, 255])

    # Threshold (same as in prepare_data.py)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

    # Find contours
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    letter_bounding_boxes = []
    
    for contour in contours:
        (x, y, w, h) = cv2.boundingRect(contour)
        
        # Apply split logic (same as in prepare_data.py)
        if w / h > MAX_CHAR_WIDTH_RATIO and w > MIN_CHAR_WIDTH:
            half_width = w // 2
            letter_bounding_boxes.append((x, y, half_width, h))
            letter_bounding_boxes.append((x + half_width, y, half_width, h))
        else:
            letter_bounding_boxes.append((x, y, w, h))

    # Sort by x-coordinate
    letter_bounding_boxes = sorted(letter_bounding_boxes, key=lambda x: x[0])
    
    # Extract, pad, and resize each character for prediction
    character_images = []
    for (x, y, w, h) in letter_bounding_boxes:
        # Get letter from original grayscale image (with padding)
        letter_image = gray[y-2:y+h+2, x-2:x+w+2]
        
        # Resize to standard model input size
        try:
            letter_image = cv2.resize(letter_image, (IMAGE_WIDTH, IMAGE_HEIGHT))
        except cv2.error:
            print(f"Warning: Skipping invalid contour fragment.")
            continue
            
        # Add channel dimension (for Keras)
        letter_image = np.expand_dims(letter_image, axis=2)
        
        # Rescale to [0, 1] (same as in train_model.py)
        letter_image = letter_image / 255.0
        
        character_images.append(letter_image)
        
    return character_images

# --- Solve the CAPTCHA ---
if not os.path.exists(IMAGE_TO_SOLVE):
    print(f"Error: Test image '{IMAGE_TO_SOLVE}' not found.")
    print("Please copy an image to your project folder and rename it.")
    exit()

print(f"Solving CAPTCHA: {IMAGE_TO_SOLVE}")

# 1. Get the list of preprocessed character images
character_images = segment_image(IMAGE_TO_SOLVE)

if not character_images:
    print("No characters were detected.")
    engine.say("No characters were detected.")
    engine.runAndWait()
else:
    # 2. Convert list to a NumPy array for batch prediction
    X = np.array(character_images)
    
    # 3. Get predictions from the model
    predictions = model.predict(X)
    
    # 4. Decode the predictions
    predicted_text = ""
    for pred in predictions:
        # Get the index of the highest probability
        char_index = np.argmax(pred)
        # Convert index back to character label
        predicted_char = lb.classes_[char_index]
        predicted_text += predicted_char
        
    # 5. Print and speak the final result
    print(f"Predicted Text: {predicted_text}")
    engine.say(f"The predicted text is {predicted_text}")
    engine.runAndWait()