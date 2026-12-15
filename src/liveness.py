"""
liveness.py — texture-based spoof detection features (method #1 of 2).

WHY THIS DESIGN (defend each line in the viva):

* LBP is used because print and screen attacks introduce characteristic
  micro-texture: print has paper fibre and halftone dots; screens have a
  regular RGB subpixel grid that is absent on real skin.
* FFT is used because these artefacts show up as *periodic energy peaks at
  specific frequencies* — the halftone lattice and the screen subpixel grid
  are periodic in space, which LBP's local 3x3 neighbourhood cannot represent.
* LBP captures local micro-texture; FFT captures global periodicity. They are
  complementary. This is consistent with Chingovska et al. 2012 and Maatta
  et al. 2011 on print+replay detection.
* Features are extracted on the aligned 112x112 face crop, so the classifier
  is invariant to pose and scale (alignment comes from the SCRFD pipeline).
* Classifier is scikit-learn LogisticRegression — ~5 KB, CPU-microseconds,
  trivially explainable. A CNN would need 10k+ labelled attacks to train,
  which we cannot collect ethically in a solo project.
"""
import numpy as np
import cv2
from skimage.feature import local_binary_pattern

LBP_P = 8
LBP_R = 1
LBP_METHOD = "uniform"
LBP_N_BINS = LBP_P + 2     # uniform LBP has P+2 bins = 10
GRID = 4                   # 4x4 grid -> 16 cells
FACE_SIZE = 112            # aligned face crop size used by buffalo_s
FFT_RADIAL_BINS = 16


def align_crop(img_bgr: np.ndarray, bbox=None, target: int = FACE_SIZE) -> np.ndarray:
    """Crop bbox (if given) then resize to target x target."""
    if bbox is not None:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2 = min(img_bgr.shape[1], x2)
        y2 = min(img_bgr.shape[0], y2)
        crop = img_bgr[y1:y2, x1:x2]
    else:
        crop = img_bgr
    return cv2.resize(crop, (target, target), interpolation=cv2.INTER_AREA)


def lbp_features(gray_face: np.ndarray) -> np.ndarray:
    """
    4x4 grid of uniform-LBP histograms on the 112x112 grayscale face.
    Vector length = 16 cells * 10 bins = 160.
    """
    lbp = local_binary_pattern(gray_face, LBP_P, LBP_R, method=LBP_METHOD)
    h, w = gray_face.shape
    ch, cw = h // GRID, w // GRID
    feats = []
    for i in range(GRID):
        for j in range(GRID):
            cell = lbp[i*ch:(i+1)*ch, j*cw:(j+1)*cw]
            hist, _ = np.histogram(cell.ravel(), bins=LBP_N_BINS,
                                   range=(0, LBP_N_BINS), density=True)
            feats.append(hist)
    return np.concatenate(feats)


def fft_radial_features(gray_face: np.ndarray) -> np.ndarray:
    """
    Radial-sum of |FFT| of the 112x112 grayscale face, log-scaled,
    zeroed relative to the DC bin (exposure-invariant).
    Vector length = FFT_RADIAL_BINS = 16.
    """
    f = np.fft.fftshift(np.fft.fft2(gray_face.astype(np.float64)))
    mag = np.log1p(np.abs(f))
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.indices((h, w))
    r = np.sqrt((yy - cy)**2 + (xx - cx)**2)
    r_max = max(r.max(), 1e-9)
    bin_idx = np.clip((r / r_max * FFT_RADIAL_BINS).astype(int),
                      0, FFT_RADIAL_BINS - 1)
    radial = np.zeros(FFT_RADIAL_BINS)
    for b in range(FFT_RADIAL_BINS):
        m = bin_idx == b
        if m.any():
            radial[b] = mag[m].mean()
    radial -= radial[0]
    return radial


def liveness_feature_vector(img_bgr: np.ndarray, bbox=None) -> np.ndarray:
    """Concatenate LBP + FFT features (total 176-dim) from the aligned face."""
    face = align_crop(img_bgr, bbox=bbox)
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    return np.concatenate([lbp_features(gray), fft_radial_features(gray)])


FEATURE_DIM = GRID * GRID * LBP_N_BINS + FFT_RADIAL_BINS  # 176
