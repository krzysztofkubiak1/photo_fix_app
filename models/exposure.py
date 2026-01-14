# models/exposure.py
import cv2
import numpy as np

def adjust_exposure(img_bgr, factor=1.2):
    img = img_bgr.astype(np.float32) * factor
    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)
