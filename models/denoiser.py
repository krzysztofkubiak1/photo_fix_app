# models/denoiser.py
import cv2
import numpy as np

def denoise(img_bgr):
    return cv2.fastNlMeansDenoisingColored(img_bgr, None, 10, 10, 7, 21)
