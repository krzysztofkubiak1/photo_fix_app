# app/ui.py
import cv2
import gradio as gr
import numpy as np

from pipeline.autocorrector import AutoCorrector


REALESRGAN_EXE = "tools/realesrgan/realesrgan-ncnn-vulkan.exe"
REALESRGAN_MODEL = "realesrgan-x4plus"

CODEFORMER_EXE = "tools/codeformer/ncnn_codeformer.exe"

corrector = AutoCorrector(
    realesrgan_exe=REALESRGAN_EXE,
    realesrgan_model=REALESRGAN_MODEL,
    codeformer_exe=CODEFORMER_EXE,
    use_face_restore=True,
    keep_original_size=True
)

def process_image(img: np.ndarray):
    if img is None:
        return None, "Nie wczytano obrazu"

    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    corrected_bgr, info = corrector.correct(img_bgr)

    corrected_rgb = cv2.cvtColor(corrected_bgr, cv2.COLOR_BGR2RGB)
    return corrected_rgb, f"Wynik: {info}"

demo = gr.Interface(
    fn=process_image,
    inputs=gr.Image(type="numpy", label="Wejście"),
    outputs=[
        gr.Image(type="numpy", label="Po korekcie"),
        gr.Textbox(label="Informacja")
    ],
    title="Automatyczna korekta zdjęć",
    description="Wrzuć zdjęcie i odkryj jego poprawioną jakość"
)

if __name__ == "__main__":
    demo.launch()
