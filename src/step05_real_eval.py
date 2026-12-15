"""
step05_real_eval.py — FINAL honest evaluation of the liveness classifier
on REAL print-attack samples and REAL live images.

Sets:
  Positive (attack)  : data/real/spoof_print_frames/*.jpg  (n≈150)
                       Real physical print attacks, varied pose, lighting,
                       distance, camera quality. From AxonData/print-attack-
                       dataset (CC-BY-4.0). THIS is the deployment number.
  Negative (real)    : LFW held-out test identities (n≈190)
                       Clean benchmark images. Real but not webcam-quality.
                       BPCER on LFW is an OPTIMISTIC BOUND on webcam BPCER.

Metrics:
  APCER = fraction of print attacks classified as REAL (missed attacks)
  BPCER = fraction of real images classified as ATTACK (false alarms)

Both at the threshold saved in models/liveness_lr.pkl (t_live).
"""
import os, json, pickle
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.datasets import fetch_lfw_people
from insightface.app import FaceAnalysis
from src.liveness import liveness_feature_vector, FACE_SIZE
from src.recognition import l2_normalize

PRINT_DIR  = Path("data/real/spoof_print_frames")
SCREEN_DIR = Path("data/real/spoof_screen_frames")
LETTERBOX_SIDE    = 640
LETTERBOX_FACE_PX = 380

with open("models/liveness_lr.pkl", "rb") as f:
    payload = pickle.load(f)
clf = payload["model"]
t_live = payload["t_live"]
print(f"Loaded classifier (t_live={t_live:.3f}, trained on {payload['note']})")

app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))

def letterbox(img_bgr):
    scale = LETTERBOX_FACE_PX / max(img_bgr.shape[:2])
    small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    canvas = np.full((LETTERBOX_SIDE, LETTERBOX_SIDE, 3), 100, dtype=np.uint8)
    h, w = small.shape[:2]
    y0, x0 = (LETTERBOX_SIDE - h) // 2, (LETTERBOX_SIDE - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = small
    return canvas

def extract_face_112(img_bgr):
    faces = app.get(letterbox(img_bgr))
    if not faces:
        return None
    f = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    x1, y1, x2, y2 = [int(v) for v in f.bbox]
    lb = letterbox(img_bgr)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(lb.shape[1], x2), min(lb.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = lb[y1:y2, x1:x2]
    return cv2.resize(crop, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)

def score_image(img_bgr):
    face = extract_face_112(img_bgr)
    if face is None:
        return None
    feat = liveness_feature_vector(face).reshape(1, -1)
    return float(clf.predict_proba(feat)[0, 1])

# ---- REAL print attacks (positive class) ---------------------------------
print("\nScoring real print attacks ...")
print_paths = sorted(PRINT_DIR.glob("*.jpg")) + sorted(PRINT_DIR.glob("*.png"))
print_scores = []
for p in print_paths:
    img = cv2.imread(str(p))
    if img is None:
        continue
    s = score_image(img)
    if s is not None:
        print_scores.append(s)
print_scores = np.array(print_scores)
print(f"  Scored {len(print_scores)} / {len(print_paths)} print frames")

# ---- REAL screen attacks (small sample) ----------------------------------
screen_scores = []
if SCREEN_DIR.exists():
    for p in sorted(SCREEN_DIR.iterdir()):
        if p.suffix.lower() not in {".jpg", ".png"}: continue
        img = cv2.imread(str(p))
        if img is None: continue
        s = score_image(img)
        if s is not None:
            screen_scores.append(s)
    screen_scores = np.array(screen_scores)
    print(f"  Scored {len(screen_scores)} screen attack images")

# ---- REAL live images (negative class): LFW held-out ---------------------
print("\nScoring LFW held-out live images ...")
lfw = fetch_lfw_people(min_faces_per_person=20, resize=1.0, color=True)
n_ids = lfw.target_names.shape[0]
rng = np.random.default_rng(42)
ids_used = list(range(min(100, n_ids)))
rng.shuffle(ids_used)
n_train = int(round(0.7 * len(ids_used)))
test_ids = ids_used[n_train:]
live_scores = []
for ident_idx in test_ids:
    idxs = np.where(lfw.target == ident_idx)[0][:10]
    for ii in idxs:
        img = (lfw.images[ii][..., ::-1] * 255).astype(np.uint8)
        s = score_image(img)
        if s is not None:
            live_scores.append(s)
live_scores = np.array(live_scores)
print(f"  Scored {len(live_scores)} live images")

# ---- Metrics -------------------------------------------------------------
def rate(scores, threshold, direction="below"):
    """direction='below' means real if score < threshold (spoof if >=)."""
    if len(scores) == 0:
        return float('nan'), 0
    if direction == "below":
        return float((scores < t_live).mean()), len(scores)
    else:
        return float((scores >= t_live).mean()), len(scores)

apcer_print, n_print = rate(print_scores, t_live)      # attack classified as real
bpcer_live,  n_live  = rate(live_scores,  t_live, direction="above")
apcer_screen, n_screen = rate(screen_scores, t_live)

print("\n" + "=" * 65)
print(f"FINAL EVALUATION — Real print attacks + LFW live")
print(f"  Threshold t_live = {t_live:.3f} (saved from training)")
print("-" * 65)
print(f"  APCER print  (n={n_print:4d}):  {100*apcer_print:.2f}%   <-- deployment number")
if n_screen > 0:
    print(f"  APCER screen (n={n_screen:4d}):  {100*apcer_screen:.2f}%   <-- small n, indicative only")
print(f"  BPCER live   (n={n_live:4d}):  {100*bpcer_live:.2f}%    <-- optimistic bound (LFW)")
print("=" * 65)

# Persist
out = dict(
    n_print=int(n_print), apcer_print=round(apcer_print, 4),
    n_screen=int(n_screen), apcer_screen=round(float(apcer_screen), 4) if n_screen else None,
    n_live=int(n_live), bpcer_live=round(bpcer_live, 4),
    t_live=round(t_live, 4),
    print_scores_mean=round(float(print_scores.mean()), 4) if len(print_scores) else None,
    live_scores_mean=round(float(live_scores.mean()), 4) if len(live_scores) else None,
    note="APCER print = real deployment number. BPCER is LFW optimistic. Screen n<10 indicative only.",
)
with open("reports/step05_real_eval.json", "w") as f:
    json.dump(out, f, indent=2)

# Plot
fig, ax = plt.subplots(figsize=(10, 5))
bins = np.linspace(0, 1, 50)
if len(live_scores):
    ax.hist(live_scores, bins=bins, alpha=0.6, label=f"live LFW (n={n_live})", color="green")
if len(print_scores):
    ax.hist(print_scores, bins=bins, alpha=0.6, label=f"print attack (n={n_print})", color="red")
if len(screen_scores):
    ax.hist(screen_scores, bins=bins, alpha=0.6, label=f"screen attack (n={len(screen_scores)})", color="orange")
ax.axvline(t_live, linestyle="--", color="black", label=f"t_live={t_live:.3f}")
ax.set_xlabel("P(attack)"); ax.set_ylabel("count")
ax.set_title("Step 5 — real print attacks vs live (deployment estimate)")
ax.legend()
plt.tight_layout()
plt.savefig("reports/step05_real_eval.png", dpi=150)
plt.close()
print("\nWrote reports/step05_real_eval.json, step05_real_eval.png")
