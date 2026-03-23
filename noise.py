import cv2
def get_noise(img):
    return cv2.Laplacian(img, cv2.CV_64F).var()