!pip install pytesseract

from google.colab import drive
import os
import cv2
import numpy as np
import pytesseract

IMG_SIZE = 64
TARGET_REAL = 50000           
MAX_IMAGES = 1000             
MAX_PATCHES_PER_BOX = 2      
FIXED_PAD = 5                 

REAL_FOLDER = "/content/real"
SAVE_DIR = '/content/drive/MyDrive/lasttiming'
SAVE_PATH_X = 'real_patch.npy'
SAVE_PATH_y = 'real_label.npy'

os.makedirs(SAVE_DIR, exist_ok=True)
drive.mount('/content/drive')

# =========================
# OCR FUNCTION
# =========================
def get_text_boxes(img):
    # Resize large images for faster OCR
    scale = 1024 / max(img.shape[:2]) if max(img.shape[:2]) > 1024 else 1.0
    img_ocr = cv2.resize(img, (0,0), fx=scale, fy=scale) if scale != 1.0 else img.copy()

    gray = cv2.cvtColor(img_ocr, cv2.COLOR_BGR2GRAY)
    _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    custom_config = r'--oem 3 --psm 6'
    data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT, config=custom_config)

    boxes = []
    for i, conf in enumerate(data['conf']):
        try:
            if int(conf) > 30:
                x, y, w, h = int(data['left'][i]/scale), int(data['top'][i]/scale), int(data['width'][i]/scale), int(data['height'][i]/scale)
                if w > 5 and h > 5:
                    boxes.append((x, y, x+w, y+h))
        except:
            continue
    return boxes

# =========================
# PROCESS SINGLE IMAGE
# =========================
def process_image(img_path):
    patches = []
    img = cv2.imread(img_path)
    if img is None:
        return patches

    boxes = get_text_boxes(img)
    for (x1, y1, x2, y2) in boxes:
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        # Generate tight patch
        patch_tight = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
        patches.append(patch_tight)

        # Generate padded variation with fixed pad
        if MAX_PATCHES_PER_BOX > 1:
            x1_pad = max(0, x1 - FIXED_PAD)
            y1_pad = max(0, y1 - FIXED_PAD)
            x2_pad = min(img.shape[1], x2 + FIXED_PAD)
            y2_pad = min(img.shape[0], y2 + FIXED_PAD)
            patch_pad = img[y1_pad:y2_pad, x1_pad:x2_pad]

            # Add slight brightness/contrast jitter
            alpha = np.random.uniform(0.95, 1.05)
            beta = np.random.randint(-10, 10)
            patch_pad = cv2.convertScaleAbs(patch_pad, alpha=alpha, beta=beta)

            patch_pad = cv2.resize(patch_pad, (IMG_SIZE, IMG_SIZE))
            patches.append(patch_pad)

    return patches

# =========================
# LOOP OVER IMAGES
# =========================
real_files = [os.path.join(REAL_FOLDER, f) for f in os.listdir(REAL_FOLDER)
              if f.lower().endswith(('.png','.jpg','.jpeg'))][:MAX_IMAGES]

X_real = []
y_real = []

total_patches = 0
for idx, f in enumerate(real_files, 1):
    patches = process_image(f)
    if len(X_real) + len(patches) > TARGET_REAL:
        needed = TARGET_REAL - len(X_real)
        X_real.extend(patches[:needed])
        y_real.extend([0]*needed)
        break
    else:
        X_real.extend(patches)
        y_real.extend([0]*len(patches))

    total_patches = len(X_real)
    if idx % 50 == 0:
        print(f"Processed {idx} images, collected {total_patches}/{TARGET_REAL} patches", flush=True)

# Convert to arrays
X_real = np.array(X_real, dtype=np.uint8)
y_real = np.array(y_real, dtype=np.uint8)

# =========================
# SAVE FINAL ARRAYS
# =========================
np.save(os.path.join(SAVE_DIR, SAVE_PATH_X), X_real)
np.save(os.path.join(SAVE_DIR, SAVE_PATH_y), y_real)

print(f"\n✅ Done! Real patches saved. Total patches: {total_patches}")
print("Shape of X_real:", X_real.shape)
print("Shape of y_real:", y_real.shape)