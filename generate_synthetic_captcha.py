import os
import random
import string
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2

# --- Configuration ---
OUTPUT_FOLDER = "synthetic_simple_captchas" 
NUM_IMAGES = 1000  # Number of CAPTCHA images to generate
CAPTCHA_LENGTH = 5 # Number of characters in each CAPTCHA

# Allowed characters for CAPTCHA
CAPTCHA_CHARS = string.ascii_uppercase + string.digits # A-Z, 0-9

# Image dimensions
IMAGE_WIDTH = 130
IMAGE_HEIGHT = 50

# Font settings
# IMPORTANT: Replace with a valid path to a .ttf font file on your system.
# Example for macOS: FONT_PATH = "/System/Library/Fonts/Supplemental/Arial.ttf"
# Example for Windows: FONT_PATH = "C:/Windows/Fonts/arial.ttf"
FONT_PATH = "/System/Library/Fonts/Supplemental/Arial.ttf" 
FONT_SIZE = 30 

# Character spacing and rotation
X_START_OFFSET = 5  
X_STEP = 24         
X_OFFSET_RANDOM = 4 
Y_OFFSET_RANDOM = 5 
ROTATION_MAX_DEG = 10 

# --- Setup Output Folder ---
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

# Load the font
try:
    font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
except IOError:
    print(f"ERROR: Could not load font at {FONT_PATH}. Please check the path.")
    print("On Windows, try 'arial.ttf' or 'C:/Windows/Fonts/arial.ttf'.")
    print("On macOS, try '/System/Library/Fonts/Supplemental/Arial.ttf'.")
    print("On Linux, common fonts include '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'.")
    exit()

print(f"Generating {NUM_IMAGES} synthetic CAPTCHA images with simple joining/separation...")

for i in range(NUM_IMAGES):
    captcha_text = ''.join(random.choices(CAPTCHA_CHARS, k=CAPTCHA_LENGTH))
    
    # Create a white background image (Pillow)
    img_pil = Image.new('RGB', (IMAGE_WIDTH, IMAGE_HEIGHT), color = (255, 255, 255))
    draw = ImageDraw.Draw(img_pil)
    
    current_x = X_START_OFFSET
    
    # Draw each character individually
    for char in captcha_text:
        
        # Get the bounding box for the character
        bbox = font.getbbox(char)  # Returns (left, top, right, bottom)

        # Calculate the character's true width and height
        char_w = bbox[2] - bbox[0]  # right - left
        char_h = bbox[3] - bbox[1]  # bottom - top

        # Calculate the position to draw the text to align its top-left at (5, 5)
        draw_x = 5 - bbox[0]
        draw_y = 5 - bbox[1]

        # Create a small temporary image for the single character
        temp_char_img = Image.new('L', (char_w + 10, char_h + 10), color=0) # Black background
        temp_draw = ImageDraw.Draw(temp_char_img)
        temp_draw.text((draw_x, draw_y), char, font=font, fill=255) # White text
        
        # Random position offsets
        offset_x = random.randint(-X_OFFSET_RANDOM, X_OFFSET_RANDOM)
        offset_y = random.randint(-Y_OFFSET_RANDOM, Y_OFFSET_RANDOM)
        
        # Random rotation
        rotation_angle = random.uniform(-ROTATION_MAX_DEG, ROTATION_MAX_DEG)
        rotated_char_img = temp_char_img.rotate(rotation_angle, expand=True, fillcolor=0) # Rotate with black fill
        
        # Convert PIL image to OpenCV format to find bounding box of white text
        rotated_char_np = np.array(rotated_char_img)
        _, binary_char = cv2.threshold(rotated_char_np, 1, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary_char, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            x_c, y_c, w_c, h_c = cv2.boundingRect(contours[0])
            cropped_rotated_char = rotated_char_img.crop((x_c, y_c, x_c + w_c, y_c + h_c))
        else:
            cropped_rotated_char = rotated_char_img # Fallback if no text found

        # Calculate paste position on the main image
        paste_x = int(current_x + offset_x - (cropped_rotated_char.width - char_w) / 2)
        paste_y = int(IMAGE_HEIGHT // 2 - cropped_rotated_char.height // 2 + offset_y)
        
        # --- THIS IS THE FIX ---
        # We create a solid black fill and use the rotated character shape as a mask.
        # This pastes BLACK text onto our WHITE background.
        black_color_fill = Image.new('RGB', cropped_rotated_char.size, color=(0, 0, 0))
        img_pil.paste(black_color_fill, (paste_x, paste_y), cropped_rotated_char)
        # --- END OF FIX ---
        
        # Update X position for the next character
        current_x += X_STEP + random.randint(-X_OFFSET_RANDOM, X_OFFSET_RANDOM)
        
        if current_x > IMAGE_WIDTH - char_w/2 and char != captcha_text[-1]:
             break 

    # Save the generated image
    filename = os.path.join(OUTPUT_FOLDER, f"{captcha_text}.png")
    img_pil.save(filename)

print("Synthetic simple CAPTCHA dataset generation complete!")
print(f"Images are saved in the '{OUTPUT_FOLDER}' folder.")