
!pip install pytesseract

from google.colab import drive
drive.mount('/content/drive')

import cv2
import numpy as np
import pytesseract
import random
import os


TARGET_FAKE = 50000           
PATCH_SIZE = 64             
MAX_PATCHES_PER_IMAGE = 30    
VARIATIONS_PER_PATCH = 30     

REAL_FOLDER = '/content/real' 
SAVE_DIR = '/content/drive/MyDrive/lasttiming'
os.makedirs(SAVE_DIR, exist_ok=True)

# variations
def add_text(p):
    h, w = p.shape[:2]
    cv2.putText(p, str(random.randint(0,9)),
                (random.randint(0, max(1,w-15)), random.randint(10, max(15,h-5))),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), random.choice([1,2]))
    return p

def blur_local(p):
    h, w = p.shape[:2]
    x, y_ = random.randint(0,w-10), random.randint(0,h-10)
    p[y_:y_+10, x:x+10] = cv2.GaussianBlur(p[y_:y_+10, x:x+10], (5,5), 0)
    return p

def intensity(p):
    return cv2.convertScaleAbs(p, alpha=random.uniform(0.8,1.2), beta=0)

def erase(p):
    h, w = p.shape[:2]
    x, y_ = random.randint(0,w-10), random.randint(0,h-10)
    p[y_:y_+10, x:x+10] = 255
    return p

edit_funcs = [add_text, blur_local, intensity, erase]


X_fake, y_fake = [], []
fake_count = 0

files = [f for f in os.listdir(REAL_FOLDER) if f.lower().endswith(('.png','.jpg','.jpeg'))]

for idx, file in enumerate(files):
    img = cv2.imread(os.path.join(REAL_FOLDER, file))
    if img is None:
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)

    # Limit patches per image
    indices = list(range(len(data['text'])))
    random.shuffle(indices)
    indices = indices[:MAX_PATCHES_PER_IMAGE]

    for i in indices:
        txt = data['text'][i].strip()
        if txt == "":
            continue

        x, y_, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
        if w < 15 or h < 15:
            continue

        # Extract tight patch
        patch = img[y_:y_+h, x:x+w].copy()
        if patch.size == 0:
            continue

        # Generate multiple fake variations per OCR patch
        for v in range(VARIATIONS_PER_PATCH):
            # -------------------------
            # 1. Add random padding
            pad = 5
            x1 = max(0, x - pad)
            y1 = max(0, y_ - pad)
            x2 = min(img.shape[1], x + w + pad)
            y2 = min(img.shape[0], y_ + h + pad)
            fake_patch = img[y1:y2, x1:x2].copy()

            # -------------------------
            # 2. Apply random edits inside padded patch
            num_edits = random.randint(1, 3)
            edit_choices = random.sample(edit_funcs, num_edits)
            for func in edit_choices:
                fake_patch = func(fake_patch)

            # -------------------------
            # 3. Small brightness/contrast jitter
            alpha = random.uniform(0.95, 1.05)
            beta = random.randint(-10,10)
            fake_patch = cv2.convertScaleAbs(fake_patch, alpha=alpha, beta=beta)

            # -------------------------
            # 4. Resize to PATCH_SIZE
            fake_patch = cv2.resize(fake_patch, (PATCH_SIZE, PATCH_SIZE))
            if len(fake_patch.shape) == 2:
                fake_patch = cv2.cvtColor(fake_patch, cv2.COLOR_GRAY2BGR)

            # -------------------------
            # 5. Save patch
            X_fake.append(fake_patch)
            y_fake.append(1)
            fake_count += 1

            if fake_count >= TARGET_FAKE:
                break
        if fake_count >= TARGET_FAKE:
            break
    if fake_count >= TARGET_FAKE:
        break

    if idx % 10 == 0:
        print(f"Processed {idx} images | Fake patches: {fake_count}")

# =========================
# 5. SAVE TO DRIVE
# =========================
X_fake = np.array(X_fake, dtype=np.uint8)
y_fake = np.array(y_fake, dtype=np.uint8)

np.save(os.path.join(SAVE_DIR, 'fake_patch.npy'), X_fake)
np.save(os.path.join(SAVE_DIR, 'fake_label.npy'), y_fake)

print("✅ DONE | Total Fake Patches:", fake_count)
print("Shape of X_fake:", X_fake.shape)
print("Shape of y_fake:", y_fake.shape)