import cv2
import numpy as np
import tensorflow 
from tensorflow.keras.models import load_model
model = load_model('document_forgery_cnn_final.h5')
INPUT_SIZE = (64, 64) 
def predict_patch(patch_image):
    patch_resized = cv2.resize(patch_image, INPUT_SIZE)
    patch_resized = patch_resized.astype('float32') / 255.0
    patch_resized = np.expand_dims(patch_resized, axis=0)

    # CNN prediction
    cnn_score = float(model.predict(patch_resized, verbose=0)[0][0])
    return cnn_score