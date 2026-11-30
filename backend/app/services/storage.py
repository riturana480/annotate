"""Image ingestion: EXIF-orientation normalisation, thumbnails, zip uploads."""
from __future__ import annotations

import io
import uuid
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image as PILImage, ImageOps

from ..config import get_settings

ALLOWED = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".dcm"}
THUMB = 384


def iter_upload(filename: str, data: bytes):
    """Yield (name, bytes) for a single image or for every image inside a .zip."""
    if filename.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for info in zf.infolist():
                name = info.filename
                if info.is_dir() or "__MACOSX" in name or Path(name).name.startswith("."):
                    continue
                if Path(name).suffix.lower() in ALLOWED:
                    yield name, zf.read(info)
    elif Path(filename).suffix.lower() in ALLOWED:
        yield filename, data


def to_display(im: PILImage.Image) -> PILImage.Image:
    """Convert any PIL image to 8-bit RGB or greyscale that browsers and models both read the same way.

    Covers the formats that a general-purpose tool meets outside phone photos: 16-bit and float images
    (microscopy, X-ray and other medical PNG/TIFF exports, depth maps) are contrast-stretched to 8 bit
    between their 0.5th and 99.5th percentiles, because a plain convert() clips them to white; images
    with transparency (product cut-outs, scanned documents, screenshots) are put on a white background
    instead of black; palette, CMYK and other modes become RGB.
    """
    if im.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        a = np.asarray(im, dtype=np.float32)
        lo, hi = np.percentile(a, [0.5, 99.5]) if a.size else (0.0, 1.0)
        if hi <= lo:
            hi = lo + 1.0
        a = np.clip((a - lo) / (hi - lo), 0.0, 1.0) * 255.0
        return PILImage.fromarray(a.astype(np.uint8), mode="L")
    if im.mode == "P":
        im = im.convert("RGBA") if "transparency" in im.info else im.convert("RGB")
    if im.mode in ("RGBA", "LA", "PA"):
        rgba = im.convert("RGBA")
        bg = PILImage.new("RGBA", rgba.size, (255, 255, 255, 255))
        return PILImage.alpha_composite(bg, rgba).convert("RGB")
    if im.mode not in ("RGB", "L"):
        return im.convert("RGB")
    return im


def read_dicom(data: bytes) -> PILImage.Image:
    """Read a DICOM file (X-ray, CT, MRI, ultrasound...) into an 8-bit PIL image.

    Applies the modality rescale (slope/intercept) and the file's own display window when it has one,
    otherwise a 0.5-99.5 percentile window; MONOCHROME1 (inverted greyscale) is flipped; for
    multi-frame files the middle frame is used.
    """
    import pydicom

    ds = pydicom.dcmread(io.BytesIO(data), force=True)
    a = ds.pixel_array
    if getattr(ds, "NumberOfFrames", 1) and int(getattr(ds, "NumberOfFrames", 1)) > 1:
        a = a[len(a) // 2]
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper()
    if a.ndim == 3 and a.shape[-1] in (3, 4):  # colour (e.g. ultrasound, dermatology)
        if a.dtype != np.uint8:
            a = (a.astype(np.float32) / max(1.0, float(a.max())) * 255).astype(np.uint8)
        return PILImage.fromarray(a[..., :3], mode="RGB")
    a = a.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1) or 1) + float(getattr(ds, "RescaleIntercept", 0) or 0)
    center, width = getattr(ds, "WindowCenter", None), getattr(ds, "WindowWidth", None)
    if center is not None and width is not None:
        c = float(center[0] if isinstance(center, pydicom.multival.MultiValue) else center)
        w = float(width[0] if isinstance(width, pydicom.multival.MultiValue) else width)
        lo, hi = c - w / 2, c + w / 2
    else:
        lo, hi = np.percentile(a, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    a = np.clip((a - lo) / (hi - lo), 0.0, 1.0) * 255.0
    if photometric == "MONOCHROME1":
        a = 255.0 - a
    return PILImage.fromarray(a.astype(np.uint8), mode="L")


def store_image(project_id: int, filename: str, data: bytes) -> tuple[str, int, int]:
    """Persist an image with its EXIF rotation applied to the pixels.

    Phone photos store orientation in EXIF. Browsers honour it, but OpenCV-based
    models and many exporters do not, which silently misaligns every label. Baking the rotation in at
    upload makes the UI, the models and the exported files agree.
    """
    s = get_settings()
    is_dicom = Path(filename).suffix.lower() == ".dcm"
    with (read_dicom(data) if is_dicom else PILImage.open(io.BytesIO(data))) as im:
        if not is_dicom:
            im.seek(0)  # multi-page TIFF: first page
            im = to_display(ImageOps.exif_transpose(im))
        w, h = im.size
        out_dir = s.images_dir / str(project_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = uuid.uuid4().hex[:12]
        # lossless for PNG sources and for medical images, where JPEG artefacts could hide detail
        ext = ".png" if is_dicom or Path(filename).suffix.lower() in (".png", ".tif", ".tiff") else ".jpg"
        path = out_dir / f"{stem}{ext}"
        if ext == ".jpg":
            im.convert("RGB").save(path, quality=95, subsampling=0)
        else:
            im.save(path)
        thumb_dir = s.thumbs_dir / str(project_id)
        thumb_dir.mkdir(parents=True, exist_ok=True)
        t = im.convert("RGB")
        t.thumbnail((THUMB, THUMB))
        t.save(thumb_dir / f"{stem}.jpg", quality=85)
    return str(path), w, h


def thumb_path(image_path: str, project_id: int) -> Path:
    s = get_settings()
    return s.thumbs_dir / str(project_id) / f"{Path(image_path).stem}.jpg"
