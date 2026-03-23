import numpy as np
import cv2
import pickle
with open('values.pkl','rb') as f:
    data=pickle.load(f)
def merge_regions(patch_list, distance_threshold=50):
    regions = []

    for patch in patch_list:
        x, y, w, h = patch['bbox']
        merged = False

        for region in regions:
            rx, ry, rw, rh = region['bbox']

            
            cx_patch, cy_patch = x + w/2, y + h/2
            cx_region, cy_region = rx + rw/2, ry + rh/2
            dist = np.sqrt((cx_patch - cx_region)**2 + (cy_patch - cy_region)**2)

            
            if dist < distance_threshold:
               
                x_new = min(rx, x)
                y_new = min(ry, y)
                w_new = max(rx + rw, x + w) - x_new
                h_new = max(ry + rh, y + h) - y_new
                region['bbox'] = [x_new, y_new, w_new, h_new]

                
                region['cnn_score'] = max(region['cnn_score'], patch['cnn_score'])
                region['noise_score'] = max(region['noise_score'], patch['noise_score'])

                # Keep track of patches
                region['patches'].append(patch)
                merged = True
                break

        if not merged:
            regions.append({
                'bbox': patch['bbox'],
                'cnn_score': patch['cnn_score'],
                'noise_score': patch['noise_score'],
                'patches': [patch]
            })

    return regions


regions = merge_regions([p for p in data[0] if p['noise_score'] > data[2] or p['cnn_score']>0.1], distance_threshold=50)

for region in regions:
    x, y, w, h = region['bbox']
    cv2.rectangle(data[1], (x, y), (x+w, y+h), (0, 255, 255), 3)  # yellow for merged regions
    text = f"CNN:{region['cnn_score']:.2f} Noise:{region['noise_score']:.2f}"
    
    text_x = x
    text_y = max(0, y - 5)  # 

    cv2.putText(data[1], text, (text_x, text_y), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)  

cv2.waitKey(0)
cv2.destroyAllWindows()