import cv2
import numpy as np
from noise import get_noise
import pickle
from cnn import predict_patch
from ocr import get_ocr
from neighbour_noise import neighbour_noise
image_path = "1774161687030-ab40d354-4e63-4439-82c9-1482a98977b3_1.jpg"
image = cv2.imread(image_path)
output = image.copy()
cv2.putText(image, '2500', (200, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,0), 20)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
data=get_ocr(gray)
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
    patch_image = image[y_pad:y_pad+h_pad, x_pad:x_pad+w_pad]
    abs_noise = get_noise(patch_gray)
    cnn_score=predict_patch(patch_image)
    patch_list.append({
        "bbox": [x_pad, y_pad, w_pad, h_pad],
        "abs_noise": abs_noise,
        "cnn_score": cnn_score  
    })



abs_values = [p['abs_noise'] for p in patch_list]
min_val = min(abs_values)
max_val = max(abs_values)

for p in patch_list:
    p['norm_abs_noise'] = (p['abs_noise'] - min_val) / (max_val - min_val + 1e-5)

patch_list=neighbour_noise(patch_list,neighbor_distance)
data = {
    "patch_list": patch_list,
    "output": output,
    "diff_threshold": diff_threshold
}
with open('values.pkl','wb') as f:
    pickle.dump(data,f)
