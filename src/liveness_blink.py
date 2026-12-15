"""
liveness_blink.py — blink challenge-response liveness (method #2 of 2).

WHY THIS DESIGN (viva-defensible):
- Uses only the 5 keypoints that buffalo_s already returns. No new model,
  no new dependency, no extra disk footprint.
- Signal = maximum frame-to-frame pixel difference inside each eye bounding
  region. A blink causes a sharp appearance change over 2-3 frames; a
  printed photo or static screen shows ~0 change.
- Physiologically independent from the texture classifier: not affected by
  JPEG quality, moiré, paper texture, lighting. Only motion matters.
- Threshold (BLINK_THRESHOLD) is a parameter chosen at a measured BPCER in
  the evaluation script, not hardcoded.
"""
import numpy as np
import cv2

EYE_PAD = 15           # region size around each eye keypoint
DEFAULT_THRESHOLD = 8.0  # overwritten by calibration in step04b


def eye_region_gray(img_bgr: np.ndarray, kps: np.ndarray, pad: int = EYE_PAD):
    """Concatenate the two eye-region grayscale patches into one vector."""
    if kps is None or len(kps) < 2:
        return None
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h_img, w_img = gray.shape
    regions = []
    for pt in kps[:2]:
        x, y = int(pt[0]), int(pt[1])
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(w_img, x + pad), min(h_img, y + pad)
        if x2 - x1 < 5 or y2 - y1 < 5:
            return None
        regions.append(gray[y1:y2, x1:x2].astype(np.float32))
    h = min(r.shape[0] for r in regions)
    w = min(r.shape[1] for r in regions)
    regions = [cv2.resize(r, (w, h)) for r in regions]
    return np.concatenate(regions, axis=1)


def blink_score(frames_bgr, kps_per_frame):
    """
    Return the maximum frame-to-frame eye-region absolute pixel difference
    across the frame sequence. High score -> motion (blink). Low -> static.
    """
    if frames_bgr is None or kps_per_frame is None:
        return 0.0
    if len(frames_bgr) < 2 or len(kps_per_frame) < 2:
        return 0.0
    prev = None
    max_diff = 0.0
    for f, kps in zip(frames_bgr, kps_per_frame):
        if f is None or kps is None:
            prev = None
            continue
        region = eye_region_gray(f, kps)
        if region is None:
            prev = None
            continue
        if prev is not None:
            h = min(prev.shape[0], region.shape[0])
            w = min(prev.shape[1], region.shape[1])
            diff = float(np.abs(prev[:h, :w] - region[:h, :w]).mean())
            if diff > max_diff:
                max_diff = diff
        prev = region
    return max_diff


def is_live(frames_bgr, kps_per_frame, threshold: float = DEFAULT_THRESHOLD) -> bool:
    """Decision wrapper: True if the sequence shows eye-region motion above threshold."""
    return blink_score(frames_bgr, kps_per_frame) >= threshold
