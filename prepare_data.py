import os
import cv2
import numpy as np
import shutil

# --- Configuration ---
# Make sure this matches the folder you just created!
CAPTCHA_IMAGE_FOLDER = "synthetic_simple_captchas"
SEGMENTED_DATA_FOLDER = "segmented_data"

# This is a key heuristic. You might need to adjust it.
# It splits any contour that is 1.5x wider than it is tall.
MAX_CHAR_WIDTH_RATIO = 1.5 
MIN_CHAR_WIDTH = 15 # Min width to be considered for splitting

# --- Setup Output Folder ---
# Delete old data to prevent mixing
if os.path.exists(SEGMENTED_DATA_FOLDER):
    shutil.rmtree(SEGMENTED_DATA_FOLDER)
os.makedirs(SEGMENTED_DATA_FOLDER)

print(f"Starting character segmentation from '{CAPTCHA_IMAGE_FOLDER}'...")

# Loop over all CAPTCHA images
for filename in os.listdir(CAPTCHA_IMAGE_FOLDER):
    if not (filename.endswith(".png") or filename.endswith(".jpg")):
        continue
        
    # Get the label (e.g., "N5X2Y") from the filename
    captcha_text = os.path.splitext(filename)[0]
    image_path = os.path.join(CAPTCHA_IMAGE_FOLDER, filename)
    
    # Read the image in grayscale
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Add a 2-pixel padding around the image
    gray = cv2.copyMakeBorder(gray, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=[255, 255, 255])

    # Apply binary threshold (black text on white background)
    # This creates a pure black-and-white image
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

    # Find contours (outlines) of the characters
    # 
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    letter_bounding_boxes = []

    # Process each contour
    for contour in contours:
        (x, y, w, h) = cv2.boundingRect(contour)
        
        # Article's logic: Check if the contour is "too wide" and split it
        if w / h > MAX_CHAR_WIDTH_RATIO and w > MIN_CHAR_WIDTH:
            # Split the contour in half
            half_width = w // 2
            letter_bounding_boxes.append((x, y, half_width, h))
            letter_bounding_boxes.append((x + half_width, y, half_width, h))
        else:
            # Keep the contour as is
            letter_bounding_boxes.append((x, y, w, h))

    # Sort the bounding boxes by their x-coordinate
    letter_bounding_boxes = sorted(letter_bounding_boxes, key=lambda x: x[0])

    # Ensure we have the same number of letters as contours
    if len(letter_bounding_boxes) != len(captcha_text):
        print(f"Warning: Mismatch in {filename}. Found {len(letter_bounding_boxes)} contours, expected {len(captcha_text)}. Skipping file.")
        continue
        
    # Save each character
    for i, box in enumerate(letter_bounding_boxes):
        (x, y, w, h) = box
        
        # Get the character label
        char_label = captcha_text[i]
        
        # Extract the letter from the original grayscale image (not the thresholded one)
        # We add a 2-pixel padding, as done in the article
        letter_image = gray[y-2:y+h+2, x-2:x+w+2]
        
        # Create the output directory (e.g., "segmented_data/N")
        output_dir = os.path.join(SEGMENTED_DATA_FOLDER, char_label)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        # Save the image
        count = len(os.listdir(output_dir)) + 1
        save_path = os.path.join(output_dir, f"{char_label}_{count}.png")
        cv2.imwrite(save_path, letter_image)

print("Segmentation complete.")