import numpy as np


def neighbour_noise(patch_list, neighbor_distance):
    raw_scores = []

    for i, patch in enumerate(patch_list):
        x, y, w, h = patch['bbox']
        cx, cy = x + w / 2, y + h / 2

        neighbor_noises = []

        for j, neighbor in enumerate(patch_list):
            if i == j:
                continue

            x2, y2, w2, h2 = neighbor['bbox']
            cx2, cy2 = x2 + w2 / 2, y2 + h2 / 2

            dist = np.sqrt((cx - cx2) ** 2 + (cy - cy2) ** 2)

            if dist <= neighbor_distance:
                neighbor_noises.append(neighbor['abs_noise'])

        if len(neighbor_noises) == 0:
            score = 0
        else:
            mean_neighbor = np.mean(neighbor_noises)
            score = abs(patch['abs_noise'] - mean_neighbor) / (mean_neighbor + 1e-5)

        patch['noise_score_raw'] = score
        raw_scores.append(score)

   
    if len(raw_scores) == 0:
        return patch_list

    min_score = min(raw_scores)
    max_score = max(raw_scores)

    denom = (max_score - min_score + 1e-5)

    for p in patch_list:
        p['noise_score'] = (p['noise_score_raw'] - min_score) / denom

    return patch_list