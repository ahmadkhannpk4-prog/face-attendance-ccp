"""
STEP 1c — Diagnose why SCRFD detected 0 faces on LFW, and confirm the engine
works on (a) a known multi-face scene, (b) a padded LFW crop, and
(c) a letterboxed LFW crop (the strategy we will use for benchmark calibration).

Design rationale for the letterbox strategy:
- SCRFD's anchor grid + NMS are tuned for WIDER-FACE statistics where a face
  occupies roughly 10–60% of the frame and has surrounding context.
- LFW images are already face crops: the face fills ~90–100% of the frame.
  Fed raw, SCRFD often returns 0 detections.
- Letterboxing an LFW crop onto a 640x640 neutral-gray canvas puts the face
  at ~55–60% of the frame, which is inside SCRFD's trained operating regime.
- The face itself is unchanged; alignment + embedding therefore produce the
  same 512-d vector as a raw crop would IF the detector had fired.
- This is a benchmark/deployment alignment, not a dataset hack.
"""
import time
import numpy as np
import cv2
from insightface.app import FaceAnalysis
from insightface.data import get_image as ins_get_image
from sklearn.datasets import fetch_lfw_people

app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))


def probe(img_bgr, label):
    t0 = time.perf_counter()
    faces = app.get(img_bgr)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n[{label}]")
    print(f"  input shape  = {img_bgr.shape}")
    print(f"  detected     = {len(faces)} face(s)")
    print(f"  latency      = {dt_ms:.1f} ms (CPU)")
    for i, f in enumerate(faces):
        print(f"  face {i}: det_score={f.det_score:.3f}  "
              f"bbox={f.bbox.astype(int).tolist()}  "
              f"emb_dim={f.embedding.shape[0]}  "
              f"emb_norm={np.linalg.norm(f.embedding):.4f}")
    return faces


# --- A. Known multi-face scene shipped with InsightFace --------------------
img_scene = ins_get_image('t1')          # 5 people, standard insightface test image
probe(img_scene, "A: insightface test image t1 (multi-face scene)")

# --- B. Raw LFW crop --------------------------------------------------------
lfw = fetch_lfw_people(min_faces_per_person=70, resize=1.0, color=True)
img_lfw = (lfw.images[0][..., ::-1] * 255).astype(np.uint8)   # RGB->BGR
probe(img_lfw, "B: LFW raw crop (expect 0)")

# --- C. LFW padded with replicate border -----------------------------------
pad = 150
img_pad = cv2.copyMakeBorder(img_lfw, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
probe(img_pad, f"C: LFW padded (pad={pad})")

# --- D. LFW letterboxed on 640x640 neutral canvas (our chosen strategy) ----
side = 640
target_face = 380  # target face size in pixels inside the 640 frame
scale = target_face / max(img_lfw.shape[:2])
small = cv2.resize(img_lfw, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
canvas = np.full((side, side, 3), 100, dtype=np.uint8)   # neutral gray
h, w = small.shape[:2]
y0, x0 = (side - h) // 2, (side - w) // 2
canvas[y0:y0 + h, x0:x0 + w] = small
probe(canvas, f"D: LFW letterboxed on 640x640 (scale={scale:.2f})")

print("\n" + "=" * 60)
print("Interpretation guide:")
print("  A  -> engine is healthy if detected >= 3")
print("  B  -> expected 0 (this is why we do not feed LFW raw)")
print("  C  -> should be 1 if replicate-padding helps")
print("  D  -> should be 1; this is the LFW->benchmark strategy we will use")
print("=" * 60)
