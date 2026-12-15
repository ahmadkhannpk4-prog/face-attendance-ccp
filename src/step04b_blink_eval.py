"""
step04b_blink_eval.py — evaluate blink challenge-response on synthetic sequences.

Synthetic test protocol (honest disclosure: real blink data comes in Step 5):
  * Positive (live) trials: real LFW face held for 10 frames, with a
    simulated blink — darken the eye region by 60 % for 3 consecutive
    frames in the middle (physically what a closing eyelid does).
  * Negative (spoof) trials: the SAME frame repeated 10 times — exactly
    what a printed photo or a static phone-screen replay produces.

  buffalo_s supplies the 5 keypoints for each identity. The same keypoints
  are used for every frame in a trial (a photo does not move).

  Decision: is_live if blink_score >= threshold.
  BPCER fixed at 5 %: threshold = 95th percentile of negative-trial scores.

Expected honest result:
  * Detection rate on positives: should be high (>85 %) — a simulated blink
    really does produce large frame-to-frame eye-region difference.
  * BPCER: 5 % by construction.
  * This is a SIMULATION. Real-video evaluation appears in Step 5.
"""
import os, json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people
from insightface.app import FaceAnalysis
from src.liveness_blink import blink_score, EYE_PAD

N_TRIALS      = 50
N_FRAMES      = 10
N_BLINK_FRAMES= 3
SEED          = 42
FACE_SIZE     = 112

os.makedirs("reports", exist_ok=True)
rng = np.random.default_rng(SEED)

app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))

LETTERBOX_SIDE = 640
LETTERBOX_FACE_PX = 380


def _letterbox(img_bgr):
    scale = LETTERBOX_FACE_PX / max(img_bgr.shape[:2])
    small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    canvas = np.full((LETTERBOX_SIDE, LETTERBOX_SIDE, 3), 100, dtype=np.uint8)
    h, w = small.shape[:2]
    y0, x0 = (LETTERBOX_SIDE - h) // 2, (LETTERBOX_SIDE - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = small
    return canvas


def get_face_112_with_kps(img_bgr):
    """Letterbox -> SCRFD detect -> crop bbox -> resize to 112 -> rescale kps.
    Needed because raw LFW crops fail SCRFD detection (see step01c)."""
    lb = _letterbox(img_bgr)
    faces = app.get(lb)
    if not faces:
        return None, None
    f = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    x1, y1, x2, y2 = f.bbox
    x1, y1 = int(max(0, x1)), int(max(0, y1))
    x2, y2 = int(min(lb.shape[1], x2)), int(min(lb.shape[0], y2))
    if x2 <= x1 or y2 <= y1:
        return None, None
    crop = lb[y1:y2, x1:x2]
    h, w = crop.shape[:2]
    crop_112 = cv2.resize(crop, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
    kps = np.asarray(f.kps, dtype=np.float32).copy()
    kps[:, 0] = (kps[:, 0] - x1) * (FACE_SIZE / w)
    kps[:, 1] = (kps[:, 1] - y1) * (FACE_SIZE / h)
    return crop_112, kps




def get_kps(bgr):
    faces = app.get(bgr)
    if not faces:
        return None
    f = max(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    return np.asarray(f.kps, dtype=np.float32)


def simulate_blink(frames, kps, n_blink=N_BLINK_FRAMES):
    """Darken the eye regions in the middle n_blink frames (what an eyelid does)."""
    N = len(frames)
    start = N // 2 - n_blink // 2
    out = [f.copy() for f in frames]
    for i in range(start, start + n_blink):
        if 0 <= i < N:
            for pt in kps[:2]:
                x, y = int(pt[0]), int(pt[1])
                r = EYE_PAD
                x1, y1 = max(0, x - r), max(0, y - r)
                x2, y2 = min(out[i].shape[1], x + r), min(out[i].shape[0], y + r)
                patch = out[i][y1:y2, x1:x2].astype(np.float32) * 0.4
                out[i][y1:y2, x1:x2] = np.clip(patch, 0, 255).astype(np.uint8)
    return out


print("Loading LFW ...")
lfw = fetch_lfw_people(min_faces_per_person=20, resize=1.0, color=True)
n_ids = lfw.target_names.shape[0]
all_ids = list(range(n_ids))
rng.shuffle(all_ids)
trial_ids = all_ids[:N_TRIALS]
print(f"Building {N_TRIALS} positive (blink) and {N_TRIALS} negative (static) trials")

pos_scores, neg_scores, used = [], [], 0
for ident_idx in trial_ids:
    idxs = np.where(lfw.target == ident_idx)[0]
    if len(idxs) == 0:
        continue
    raw_bgr = (lfw.images[idxs[0]][..., ::-1] * 255).astype(np.uint8)
    bgr, kps = get_face_112_with_kps(raw_bgr)
    if bgr is None or kps is None:
        continue
    base_frames = [bgr.copy() for _ in range(N_FRAMES)]
    kps_list    = [kps.copy() for _ in range(N_FRAMES)]

    # Negative trial: no change
    neg_scores.append(blink_score(base_frames, kps_list))

    # Positive trial: simulated blink in middle frames
    blink_frames = simulate_blink(base_frames, kps, N_BLINK_FRAMES)
    pos_scores.append(blink_score(blink_frames, kps_list))
    used += 1

pos_scores = np.array(pos_scores)
neg_scores = np.array(neg_scores)
print(f"Usable trials: {used}/{N_TRIALS}")
print(f"Positive (blink) score:  mean={pos_scores.mean():.2f}  median={np.median(pos_scores):.2f}  "
      f"5th={np.percentile(pos_scores,5):.2f}")
print(f"Negative (static) score: mean={neg_scores.mean():.2f}  median={np.median(neg_scores):.2f}  "
      f"95th={np.percentile(neg_scores,95):.2f}  max={neg_scores.max():.2f}")

# Threshold at 95th percentile of negatives -> BPCER = 5 %
t_blink = float(np.percentile(neg_scores, 95))
t_blink = max(t_blink, 1.0)  # avoid degenerate 0 threshold
bpcer = float((neg_scores >= t_blink).mean())
detection_rate = float((pos_scores >= t_blink).mean())

print("\n" + "=" * 60)
print(f"Blink challenge-response — synthetic evaluation")
print(f"  Threshold t_blink = {t_blink:.2f}  (BPCER fixed at 5 %)")
print("-" * 60)
print(f"  BPCER (static passed as live):    {100*bpcer:.2f}%")
print(f"  Detection rate on simulated blinks: {100*detection_rate:.2f}%")
print("=" * 60)

with open("reports/step04b_summary.json", "w") as f:
    json.dump(dict(
        n_trials=used,
        threshold_t_blink=round(t_blink, 3),
        bpcer=round(bpcer, 4),
        detection_rate=round(detection_rate, 4),
        pos_mean=round(float(pos_scores.mean()), 3),
        pos_5th=round(float(np.percentile(pos_scores, 5)), 3),
        neg_mean=round(float(neg_scores.mean()), 3),
        neg_95th=round(float(np.percentile(neg_scores, 95)), 3),
        note="Synthetic blink simulation on LFW. Real video evaluation in Step 5.",
    ), f, indent=2)

fig, ax = plt.subplots(figsize=(9, 5))
bins = np.linspace(0, max(30, pos_scores.max(), neg_scores.max()), 50)
ax.hist(neg_scores, bins=bins, alpha=0.55, label=f"static / spoof (n={len(neg_scores)})", color="red")
ax.hist(pos_scores, bins=bins, alpha=0.55, label=f"simulated blink (n={len(pos_scores)})", color="green")
ax.axvline(t_blink, linestyle="--", color="black", label=f"t_blink={t_blink:.1f}")
ax.set_xlabel("blink score = max frame-to-frame eye-region diff")
ax.set_ylabel("count")
ax.set_title("Step 4b — blink detector: spoof vs. simulated-blink distributions")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("reports/step04b_blink.png", dpi=150)
plt.close()
print("\nWrote reports/step04b_summary.json, step04b_blink.png")
