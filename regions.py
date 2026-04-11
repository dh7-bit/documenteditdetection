import numpy as np
import cv2
import pickle
from drawregions import drawregions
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


regions = merge_regions([p for p in data['patch_list'] if p['noise_score'] > data['diff_threshold'] or p['cnn_score']>0.1], distance_threshold=50)
drawregions(data['output'],regions)
