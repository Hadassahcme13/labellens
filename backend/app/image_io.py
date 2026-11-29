"""
image_io.py - turn any uploaded image file into an 8-bit picture the app can show and the AI can read.

Supported:
  * ordinary images (JPEG, PNG, BMP, WebP, TIFF, ...) via OpenCV, including 16-bit and greyscale images
  * DICOM (.dcm), the standard format for medical images (X-ray, CT, MRI, ...) via pydicom:
      - the modality LUT (rescale slope/intercept, e.g. to Hounsfield units for CT) and the
        VOI LUT / window centre-width stored in the file are applied, so the picture looks the way a
        radiologist's viewer shows it
      - MONOCHROME1 images (white = 0) are inverted
      - for multi-frame files (e.g. a CT series in one file) the middle frame is used
    The converted picture is stored as PNG; the original file is kept next to it.
"""
from __future__ import annotations

import io

import cv2
import numpy as np


def is_dicom(filename: str, data: bytes) -> bool:
    return filename.lower().endswith((".dcm", ".dicom")) or data[128:132] == b"DICM"


def _to_uint8(a: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """Linear rescale to 0-255; without an explicit window use the 0.5-99.5 % range (robust to outliers)."""
    a = a.astype(np.float32)
    if lo is None or hi is None or hi <= lo:
        lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.5)
        if hi <= lo:
            lo, hi = float(a.min()), float(a.max()) + 1e-6
    return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def read_dicom(data: bytes) -> tuple[np.ndarray, dict]:
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut

    ds = pydicom.dcmread(io.BytesIO(data))
    arr = ds.pixel_array
    frames = int(getattr(ds, "NumberOfFrames", 1) or 1)
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    if frames > 1:
        arr = arr[frames // 2]
    info = {"modality": str(getattr(ds, "Modality", "")), "frames": frames, "photometric": photometric}
    if photometric in ("RGB", "YBR_FULL", "YBR_FULL_422", "YBR_ICT", "YBR_RCT"):
        if photometric.startswith("YBR"):
            from pydicom.pixels import convert_color_space
            arr = convert_color_space(arr, photometric, "RGB")
        img = cv2.cvtColor(_to_uint8(arr, 0, 255) if arr.dtype != np.uint8 else arr, cv2.COLOR_RGB2BGR)
        return img, info
    arr = apply_modality_lut(arr, ds)
    if "WindowCenter" in ds or "VOILUTSequence" in ds:
        win = apply_voi_lut(arr, ds)                 # values inside the stored window
        g = _to_uint8(win, float(np.min(win)), float(np.max(win)))
        info["window"] = "from file"
    else:
        g = _to_uint8(arr)
        info["window"] = "automatic (0.5-99.5 %)"
    if photometric == "MONOCHROME1":
        g = 255 - g
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), info


def decode_upload(filename: str, data: bytes) -> tuple[np.ndarray, bytes, str, dict]:
    """-> (BGR uint8 image, bytes to store, file extension to store with, info).
    Raises ValueError if the file is not a readable image."""
    if is_dicom(filename, data):
        try:
            img, info = read_dicom(data)
        except Exception as e:
            raise ValueError(f"{filename}: could not read this DICOM file ({e})") from e
        return img, cv2.imencode(".png", img)[1].tobytes(), ".png", {"source": "dicom", **info}
    raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
    if raw is None:
        raise ValueError(f"{filename} is not an image file this app can read")
    high_bit_depth = raw.dtype != np.uint8           # 16-bit / float images (microscopy, thermal, scientific TIFF)
    if high_bit_depth:
        raw = _to_uint8(raw)
    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.shape[2] == 4:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    if high_bit_depth:   # browsers cannot show these: store the 8-bit picture the AI and the user will see
        return raw, cv2.imencode(".png", raw)[1].tobytes(), ".png", {"source": "converted from high bit depth"}
    return raw, data, "", {"source": "image"}
