"""OpenCV filters used by Toon Studio. Images stay in memory."""

from __future__ import annotations

import math

import cv2
import numpy as np

FILTERS = {"cartoon", "sketch", "pop", "vintage", "mono"}
OUTPUT_FORMATS = {"png", "jpeg"}
_INK_COLOR = np.array([22.0, 18.0, 26.0], dtype=np.float32)  # deep plum-charcoal in BGR


def _fit_image(image: np.ndarray, max_side: int) -> np.ndarray:
    """Scale large uploads down without changing their proportions."""
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _decode_image(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes to 8-bit BGR while honoring EXIF and alpha."""
    if not image_bytes:
        raise ValueError("Image data was empty.")

    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    try:
        source = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("This image could not be opened. Try a JPG, PNG, or WEBP file.") from exc
    if source is None:
        raise ValueError("This image could not be opened. Try a JPG, PNG, or WEBP file.")

    # Composite transparent PNG/WEBP uploads over clean white instead of black.
    is_png = image_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    is_webp = image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP"
    if is_png or is_webp:
        try:
            raw = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        except cv2.error:
            raw = None
        if raw is not None and raw.ndim == 3 and raw.shape[2] == 4 and raw.shape[:2] == source.shape[:2]:
            scale = 65535.0 if raw.dtype == np.uint16 else 255.0
            alpha = (raw[:, :, 3:4].astype(np.float32) / scale).clip(0.0, 1.0)
            blended = source.astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
            source = np.clip(blended, 0, 255).astype(np.uint8)

    return source


def _smooth_illustration(image: np.ndarray, sigma_color: float = 26.0) -> np.ndarray:
    """Smooth texture and camera noise fast while keeping facial features sharp."""
    height, width = image.shape[:2]
    work_scale = min(1.0, 480.0 / max(height, width))
    if work_scale < 0.95:
        work_size = (max(2, round(width * work_scale)), max(2, round(height * work_scale)))
        work = cv2.resize(image, work_size, interpolation=cv2.INTER_AREA)
    else:
        work = image

    smoothed = cv2.bilateralFilter(work, d=5, sigmaColor=sigma_color, sigmaSpace=6)
    smoothed = cv2.bilateralFilter(smoothed, d=5, sigmaColor=sigma_color * 0.85, sigmaSpace=5)
    if smoothed.shape[:2] != (height, width):
        return cv2.resize(smoothed, (width, height), interpolation=cv2.INTER_LINEAR)
    return smoothed


def _ink_mask(orig_image: np.ndarray, smooth_image: np.ndarray) -> np.ndarray:
    """Build crisp anti-aliased outlines capturing fine facial details and color borders."""
    max_dim = max(orig_image.shape[:2])

    gray_smooth = cv2.cvtColor(smooth_image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_orig = cv2.GaussianBlur(
        cv2.cvtColor(orig_image, cv2.COLOR_BGR2GRAY), (3, 3), 0.7
    ).astype(np.float32)
    gray_edge = 0.70 * gray_smooth + 0.30 * gray_orig

    # Soft local darkness lines capture eyes, brows, nostrils, and lips without double-edge tubes.
    sigma_local = max(2.8, min(6.5, max_dim * 0.0085))
    local_mean = cv2.GaussianBlur(gray_edge, (0, 0), sigmaX=sigma_local)
    dark_diff = local_mean - gray_edge
    adap_ink = np.clip((dark_diff - 3.6) / 4.2, 0.0, 1.0)

    # Multi-channel Scharr gradient adds clean silhouette lines on color boundaries.
    blurred = cv2.GaussianBlur(smooth_image, (3, 3), 0.7)
    gx = cv2.Scharr(blurred, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(blurred, cv2.CV_32F, 0, 1)
    grad = np.sqrt(np.max(gx * gx + gy * gy, axis=2))
    grad_ink = np.clip((grad - 155.0) / 145.0, 0.0, 1.0)

    return np.maximum(adap_ink, grad_ink * 0.90)


def _apply_ink(color: np.ndarray, ink_alpha: np.ndarray, strength: float = 0.88) -> np.ndarray:
    """Blend crisp dark cartoon ink lines over color regions."""
    alpha = np.clip(ink_alpha * strength, 0.0, 0.96)[:, :, None]
    result = color.astype(np.float32) * (1.0 - alpha) + _INK_COLOR * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def _cartoon(image: np.ndarray) -> np.ndarray:
    """Turn a photo into a vibrant cel-shaded cartoon while keeping faces clear."""
    if min(image.shape[:2]) < 3:
        return image.copy()

    color = _smooth_illustration(image, sigma_color=26.0)

    # Preserve local facial structure so eyes, nose, and cheekbones stay defined.
    lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[:, :, 0]
    l_base = cv2.GaussianBlur(lightness, (0, 0), sigmaX=max(4.0, max(image.shape[:2]) * 0.015))
    l_enhanced = np.clip(lightness + 0.34 * (lightness - l_base), 0, 255)

    # Smooth-stepped cel bands give an illustrated look without flattening facial contours.
    shade_step = 20.0
    pos = l_enhanced / shade_step
    base = np.floor(pos)
    frac = pos - base
    ramp = np.clip((frac - 0.5) * 6.0 + 0.5, 0.0, 1.0)
    smooth_step = ramp * ramp * (3.0 - 2.0 * ramp)
    quantized_l = (base + smooth_step) * shade_step
    lab[:, :, 0] = np.clip(0.56 * quantized_l + 0.44 * l_enhanced, 0, 255)
    lab[:, :, 1] = np.clip(128.0 + (cv2.GaussianBlur(lab[:, :, 1], (5, 5), 1.2) - 128.0) * 1.22, 0, 255)
    lab[:, :, 2] = np.clip(128.0 + (cv2.GaussianBlur(lab[:, :, 2], (5, 5), 1.2) - 128.0) * 1.22, 0, 255)
    cel = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    hsv = cv2.cvtColor(cel, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1]
    hsv[:, :, 1] = np.clip(sat * (1.30 - 0.16 * (sat / 255.0)), 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.03, 0, 255)
    cel = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    ink_alpha = _ink_mask(image, color)
    return _apply_ink(cel, ink_alpha, strength=0.88)


def _sketch(image: np.ndarray) -> np.ndarray:
    """Make a clean, detailed graphite pencil sketch on bright white paper."""
    gray_raw = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if min(image.shape[:2]) < 3:
        return cv2.cvtColor(gray_raw, cv2.COLOR_GRAY2BGR)

    max_dim = max(image.shape[:2])
    gray_clean = cv2.bilateralFilter(gray_raw, d=5, sigmaColor=18, sigmaSpace=5).astype(np.float32)

    # Tonal dodge builds natural pencil shading around facial contours and hair.
    sigma_tone = max(8.0, min(22.0, max_dim * 0.028))
    blur_tone = cv2.GaussianBlur(gray_clean, (0, 0), sigmaX=sigma_tone)
    dodge = np.clip(gray_clean / np.maximum(blur_tone, 6.0) * 255.0, 0, 255)
    shading = np.power(dodge / 255.0, 1.9)

    # Tight contour strokes preserve eyes, eyebrows, nostrils, lips, and fine structure.
    sigma_fine = max(2.2, min(5.5, max_dim * 0.0065))
    blur_fine = cv2.GaussianBlur(gray_clean, (0, 0), sigmaX=sigma_fine)
    stroke_diff = blur_fine - gray_clean
    strokes = np.clip((stroke_diff - 2.3) / 13.5, 0.0, 1.0)

    dark_fill = np.clip(0.55 + 0.45 * (gray_clean / 110.0), 0.55, 1.0)
    pencil = shading * (1.0 - 0.82 * strokes) * dark_fill * 255.0
    pencil = np.clip((pencil - 6.0) * (255.0 / 242.0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(pencil, cv2.COLOR_GRAY2BGR)


def _pop_art(image: np.ndarray) -> np.ndarray:
    """Create comic pop art with clean vivid color blocks, crisp ink lines, and halftone dots."""
    height, width = image.shape[:2]
    if min(height, width) < 3:
        return image.copy()

    smooth = _smooth_illustration(image, sigma_color=28.0)

    # Simplify color regions on a compact copy so color blocks stay bold without speckles.
    region_scale = min(1.0, 220.0 / max(height, width))
    if region_scale < 0.95:
        tiny_size = (max(2, round(width * region_scale)), max(2, round(height * region_scale)))
        tiny = cv2.resize(smooth, tiny_size, interpolation=cv2.INTER_AREA)
    else:
        tiny = smooth
    tiny_ms = cv2.pyrMeanShiftFiltering(tiny, sp=6, sr=22, maxLevel=1)
    tiny_ms = cv2.medianBlur(tiny_ms, 3)
    region = (
        cv2.resize(tiny_ms, (width, height), interpolation=cv2.INTER_LINEAR)
        if tiny_ms.shape[:2] != (height, width)
        else tiny_ms
    )

    lightness = cv2.cvtColor(region, cv2.COLOR_BGR2LAB)[:, :, 0]
    thresholds = np.percentile(lightness, [10, 28, 48, 68, 86]).astype(np.uint8)
    bands = np.digitize(lightness, thresholds)
    palette = np.array(
        [
            [24, 20, 28],      # ink shadow
            [34, 140, 0],      # vivid leaf green
            [205, 198, 0],     # bright cyan / teal
            [156, 36, 250],    # hot pink
            [10, 222, 255],    # saturated yellow
            [242, 249, 255],   # warm cream highlight
        ],
        dtype=np.uint8,
    )
    flat = palette[bands]

    ink_alpha = _ink_mask(image, smooth)
    result = _apply_ink(flat, ink_alpha, strength=0.94).astype(np.float32)

    # Tiled Ben-Day halftone dot screen applied cleanly in mid-dark shadow regions.
    spacing = max(6, min(16, round(max(height, width) / 70)))
    radius = max(1.3, spacing * 0.27)
    tile_h = spacing * 2
    ty, tx = np.mgrid[0:tile_h, 0:spacing]
    row_shift = (ty // spacing) * (spacing * 0.5)
    dx = ((tx + row_shift) % spacing) - spacing * 0.5
    dy = (ty % spacing) - spacing * 0.5
    tile = ((dx * dx + dy * dy) <= (radius * radius)).astype(np.uint8)
    dot_grid = np.tile(tile, (height // tile_h + 1, width // spacing + 1))[:height, :width].astype(bool)

    dot_mask = dot_grid & (lightness < 142) & (ink_alpha < 0.25)
    result[dot_mask] *= 0.72
    return np.clip(result, 0, 255).astype(np.uint8)


def _vintage(image: np.ndarray) -> np.ndarray:
    """Warm the image and soften contrast for a familiar film-photo finish."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
    sepia_matrix = np.array(
        [[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]],
        dtype=np.float32,
    )
    warm = np.clip(rgb @ sepia_matrix.T, 0, 255).astype(np.uint8)
    warm = cv2.convertScaleAbs(warm, alpha=0.92, beta=8)
    return cv2.cvtColor(warm, cv2.COLOR_RGB2BGR)


def _mono(image: np.ndarray) -> np.ndarray:
    """Convert to crisp black and white with a small contrast lift."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.08, beta=-5)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def process_image(
    image_bytes: bytes,
    look: str = "cartoon",
    max_side: int = 1400,
    output_format: str = "png",
) -> bytes:
    """Filter encoded image bytes and return PNG or JPEG bytes without writing to disk."""
    if not isinstance(look, str) or look not in FILTERS:
        raise ValueError("Choose one of the five available filters.")
    if isinstance(max_side, bool) or not isinstance(max_side, (int, float)) or not math.isfinite(max_side):
        raise ValueError("Invalid preview size.")
    if not isinstance(output_format, str) or output_format not in OUTPUT_FORMATS:
        raise ValueError("Unsupported output image format.")

    source = _decode_image(image_bytes)
    clamped_side = min(max(int(max_side), 128), 1600)
    image = _fit_image(source, clamped_side)

    filter_functions = {
        "cartoon": _cartoon,
        "sketch": _sketch,
        "pop": _pop_art,
        "vintage": _vintage,
        "mono": _mono,
    }
    result = filter_functions[look](image)
    if output_format == "jpeg":
        success, encoded = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, 86])
    else:
        success, encoded = cv2.imencode(".png", result)
    if not success:
        raise ValueError("The filtered image could not be prepared for download.")
    return encoded.tobytes()
