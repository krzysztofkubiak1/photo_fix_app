# pipeline/autocorrector.py
import cv2
import numpy as np
import subprocess
from pathlib import Path
import tempfile
from typing import Optional, Tuple, List


class AutoCorrector:
    def __init__(
        self,
        realesrgan_exe: str,
        realesrgan_model: str = "realesrgan-x4plus",
        codeformer_exe: Optional[str] = None,
        use_face_restore: bool = True,
        keep_original_size: bool = True,
    ):
        self.realesrgan_exe = Path(realesrgan_exe)
        self.realesrgan_model = realesrgan_model

        self.codeformer_exe = Path(codeformer_exe) if codeformer_exe else None
        self.use_face_restore = use_face_restore and (self.codeformer_exe is not None)
        self.keep_original_size = keep_original_size

        # Haar cascade (lekka detekcja twarzy bez dodatkowych bibliotek)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        if not self.realesrgan_exe.exists():
            raise FileNotFoundError(f"Nie znaleziono Real-ESRGAN exe: {self.realesrgan_exe}")

        if self.codeformer_exe and not self.codeformer_exe.exists():
            raise FileNotFoundError(f"Nie znaleziono CodeFormer exe: {self.codeformer_exe}")

    def correct(self, img_bgr: np.ndarray) -> Tuple[np.ndarray, str]:
        h, w = img_bgr.shape[:2]

        # 1) Real-ESRGAN (super-resolution)
        up = self._run_realesrgan(img_bgr)

        # 2) (opcjonalnie) CodeFormer tylko gdy wykryje twarz
        if self.use_face_restore:
            up = self._restore_faces_with_codeformer(up)

        # 3) Lekki „finish” (żeby nie robić artefaktów)
        up = self._nice_look(up)

        # 4) Warunek: zwracamy do rozmiaru wejścia
        if self.keep_original_size:
            out = cv2.resize(up, (w, h), interpolation=cv2.INTER_LANCZOS4)
        else:
            out = up

        info = f"RealESRGAN:{self.realesrgan_model}" + (" + CodeFormer(face)" if self.use_face_restore else "")
        return out, info

    # ----------------- Real-ESRGAN -----------------

    def _infer_scale(self) -> int:
        """
        Najczęstsze modele:
        - realesrgan-x4plus => 4
        - realesrgan-x2plus => 2
        Jak nie wiemy, dajemy 4 (i tak potem wracamy do oryginalnego rozmiaru).
        """
        name = self.realesrgan_model.lower()
        if "x2" in name:
            return 2
        if "x4" in name:
            return 4
        return 4

    def _run_realesrgan(self, img_bgr: np.ndarray) -> np.ndarray:
        scale = self._infer_scale()

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            inp = td / "in.png"
            outp = td / "out.png"
            cv2.imwrite(str(inp), img_bgr)

            cmd = [
                str(self.realesrgan_exe),
                "-i", str(inp),
                "-o", str(outp),
                "-n", self.realesrgan_model,
                "-s", str(scale),
            ]

            # SUPER WAŻNE na Windows:
            # - cwd ustawiamy na folder z exe (żeby znalazł vcomp*.dll i folder models/)
            res = subprocess.run(
                cmd,
                cwd=str(self.realesrgan_exe.parent),
                capture_output=True,
                text=True
            )

            if res.returncode != 0 or not outp.exists():
                raise RuntimeError(
                    "Real-ESRGAN nie zadziałał.\n"
                    f"CMD: {' '.join(cmd)}\n\n"
                    f"STDOUT:\n{res.stdout}\n\n"
                    f"STDERR:\n{res.stderr}\n"
                )

            out = cv2.imread(str(outp), cv2.IMREAD_COLOR)
            if out is None:
                raise RuntimeError("Nie udało się wczytać wyniku Real-ESRGAN (out.png).")
            return out

    # ----------------- CodeFormer (face only) -----------------

    def _restore_faces_with_codeformer(self, img_bgr: np.ndarray) -> np.ndarray:
        if self.codeformer_exe is None:
            return img_bgr

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) == 0:
            return img_bgr

        out = img_bgr.copy()

        for (x, y, w, h) in faces:
            pad = int(0.25 * max(w, h))
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(out.shape[1], x + w + pad)
            y1 = min(out.shape[0], y + h + pad)

            face = out[y0:y1, x0:x1].copy()
            restored = self._run_codeformer(face)

            # miękkie wklejenie (feather)
            mask = np.full((y1 - y0, x1 - x0), 255, dtype=np.uint8)
            mask = cv2.GaussianBlur(mask, (0, 0), 15)

            alpha = (mask.astype(np.float32) / 255.0)[..., None]  # HxWx1
            blended = restored.astype(np.float32) * alpha + out[y0:y1, x0:x1].astype(np.float32) * (1.0 - alpha)
            out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)

        return out

    def _run_codeformer(self, img_bgr_crop: np.ndarray) -> np.ndarray:
        """
        UWAGA: buildy CodeFormer mają różne CLI. Najczęstsze spotykane:
        A) codeformer-ncnn-vulkan.exe -i in.png -o out.png -w 0.7
        B) codeformer-ncnn-vulkan.exe in.png 1
        Ta funkcja próbuje A, a jak nie wyjdzie, próbuje B.
        """
        if self.codeformer_exe is None:
            return img_bgr_crop

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            inp = td / "face.png"
            outp = td / "out.png"
            cv2.imwrite(str(inp), img_bgr_crop)

            # próba A (najwygodniejsza)
            cmd_a = [str(self.codeformer_exe), "-i", str(inp), "-o", str(outp), "-w", "0.7"]
            res_a = subprocess.run(
                cmd_a,
                cwd=str(self.codeformer_exe.parent),
                capture_output=True,
                text=True
            )
            if res_a.returncode == 0 and outp.exists():
                out = cv2.imread(str(outp), cv2.IMREAD_COLOR)
                if out is not None:
                    return out

            # próba B (starsze/prostsze buildy)
            # "1" = whole image (na cropie działa jak „whole”)
            cmd_b = [str(self.codeformer_exe), str(inp), "1"]
            res_b = subprocess.run(
                cmd_b,
                cwd=str(td),
                capture_output=True,
                text=True
            )
            if res_b.returncode == 0:
                candidates: List[Path] = [
                    p for p in td.glob("*.*")
                    if p.name.lower() != inp.name.lower() and p.suffix.lower() in [".png", ".jpg", ".jpeg"]
                ]
                if candidates:
                    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
                    out = cv2.imread(str(candidates[0]), cv2.IMREAD_COLOR)
                    if out is not None:
                        return out

            # jeśli nie działa — nie psujemy całej aplikacji
            return img_bgr_crop

    # ----------------- „finish look” -----------------

    def _nice_look(self, img_bgr: np.ndarray) -> np.ndarray:
        # delikatny lokalny kontrast + minimalny unsharp
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
        l2 = clahe.apply(l)
        lab2 = cv2.merge((l2, a, b))
        x = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

        blur = cv2.GaussianBlur(x, (0, 0), 1.0)
        x = cv2.addWeighted(x, 1.15, blur, -0.15, 0)
        return np.clip(x, 0, 255).astype(np.uint8)
