import cv2
import pytesseract
import numpy as np
import tensorflow 
from tensorflow.keras.models import load_model
from noise import get_noise
import pickle
model = load_model('document_forgery_cnn_final.h5')
INPUT_SIZE = (64, 64)  


image_path = "1774161687030-ab40d354-4e63-4439-82c9-1482a98977b3_1.jpg"
image = cv2.imread(image_path)
output = image.copy()

cv2.putText(image, '2500', (200, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 20)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# ocr
data = pytesseract.image_to_data(
    gray,
    output_type=pytesseract.Output.DICT,
    config='--oem 3 --psm 6'
)


padding = 5
neighbor_distance = 100
diff_threshold = 0.3
patch_list = []

for i in range(len(data['level'])):
    x, y = data['left'][i], data['top'][i]
    w, h = data['width'][i], data['height'][i]
    text = data['text'][i].strip()
    if text == "":
        continue

    x_pad = max(0, x - padding)
    y_pad = max(0, y - padding)
    w_pad = min(image.shape[1] - x_pad, w + 2*padding)
    h_pad = min(image.shape[0] - y_pad, h + 2*padding)

    patch_gray = gray[y_pad:y_pad+h_pad, x_pad:x_pad+w_pad]
    patch_color = image[y_pad:y_pad+h_pad, x_pad:x_pad+w_pad]

    # Compute noise
    abs_noise = get_noise(patch_gray)

    # Prepare patch for CNN
    patch_resized = cv2.resize(patch_color, INPUT_SIZE)
    patch_resized = patch_resized.astype('float32') / 255.0
    patch_resized = np.expand_dims(patch_resized, axis=0)

    # CNN prediction
    cnn_score = float(model.predict(patch_resized, verbose=0)[0][0])

    patch_list.append({
        "bbox": [x_pad, y_pad, w_pad, h_pad],
        "abs_noise": abs_noise,
        "cnn_score": cnn_score  
    })


# 8. Normalize abs_noise
abs_values = [p['abs_noise'] for p in patch_list]
min_val = min(abs_values)
max_val = max(abs_values)

for p in patch_list:
    p['norm_abs_noise'] = (p['abs_noise'] - min_val) / (max_val - min_val + 1e-5)


raw_scores = []

for i, patch in enumerate(patch_list):
    x, y, w, h = patch['bbox']
    cx, cy = x + w/2, y + h/2

    neighbor_noises = []
    for j, neighbor in enumerate(patch_list):
        if i == j:
            continue
        x2, y2, w2, h2 = neighbor['bbox']
        cx2, cy2 = x2 + w2/2, y2 + h2/2
        dist = np.sqrt((cx - cx2)**2 + (cy - cy2)**2)
        if dist <= neighbor_distance:
            neighbor_noises.append(neighbor['abs_noise'])

    if len(neighbor_noises) == 0:
        patch['noise_score'] = 0
        raw_scores.append(0)
        continue

    mean_neighbor = np.mean(neighbor_noises)
    noise_score = abs(patch['abs_noise'] - mean_neighbor) / (mean_neighbor + 1e-5)
    patch['noise_score'] = noise_score
    raw_scores.append(noise_score)


min_score = min(raw_scores)
max_score = max(raw_scores)

for p in patch_list:
    p['noise_score'] = (p['noise_score'] - min_score) / (max_score - min_score + 1e-5)

# # ------------------------------
# # 11. Draw result (using noise_score only)
# # ------------------------------
# for patch in patch_list:
#     x, y, w, h = patch['bbox']
#     score = patch['noise_score']

#     if score > diff_threshold:
#         cv2.rectangle(output, (x, y), (x+w, y+h), (0, 0, 255), 2)
data={
    patch_list,output,diff_threshold
}
with open('values.pkl','wb') as f:
    pickle.dump(data,f)
