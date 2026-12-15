"""
step02_calibrate_on_lfw.py — calibrate recognition thresholds from measured data.

Measures:
  * Genuine pair similarities (two different photos of the same LFW identity)
  * Impostor pair similarities (photos of two different identities)
  * FAR(t), FRR(t), EER from those distributions

Produces:
  reports/step02_sim_distribution.png
  reports/step02_far_frr_curves.png
  reports/step02_roc.png
  reports/step02_thresholds.json   (t_accept, t_reject + all measured stats)
"""
import os
import json
import time
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people

try:
    from insightface.app import FaceAnalysis
except ImportError:
    from insightfacex.app import FaceAnalysis

from src.recognition import l2_normalize

MIN_FACES_PER_PERSON = 20
MAX_IMAGES_PER_ID    = 10
LETTERBOX_SIDE       = 640
LETTERBOX_FACE_PX    = 380
FAR_TARGET           = 0.01

os.makedirs("reports", exist_ok=True)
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


def extract_normed_embedding(img_bgr):
    faces = app.get(letterbox(img_bgr))
    if len(faces) == 0:
        return None
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    e = getattr(f, "normed_embedding", None)
    if e is None:
        e = l2_normalize(f.embedding)
    return l2_normalize(np.asarray(e, dtype=np.float64))


print("Loading LFW ...")
lfw = fetch_lfw_people(min_faces_per_person=MIN_FACES_PER_PERSON, resize=1.0, color=True)
print(f"LFW: {lfw.images.shape[0]} images, {lfw.target_names.shape[0]} identities")

chosen = {}
for ident_idx in range(lfw.target_names.shape[0]):
    idxs = np.where(lfw.target == ident_idx)[0][:MAX_IMAGES_PER_ID]
    chosen[ident_idx] = idxs

embeddings_by_identity = {}
t_extract = time.perf_counter()
n_ok, n_fail = 0, 0
for ident_idx, idxs in chosen.items():
    embs = []
    for img_idx in idxs:
        rgb = lfw.images[img_idx]
        bgr = (rgb[..., ::-1] * 255).astype(np.uint8)
        e = extract_normed_embedding(bgr)
        if e is None:
            n_fail += 1
            continue
        embs.append(e)
        n_ok += 1
    embeddings_by_identity[ident_idx] = embs
print(f"Extracted {n_ok} embeddings ({n_fail} detection failures) in "
      f"{time.perf_counter() - t_extract:.1f} s")

genuine_sims = []
for embs in embeddings_by_identity.values():
    for i in range(len(embs)):
        for j in range(i + 1, len(embs)):
            genuine_sims.append(float(embs[i] @ embs[j]))
genuine_sims = np.asarray(genuine_sims)

all_embs = [e for embs in embeddings_by_identity.values() for e in embs]
ident_of_emb = []
for ident_idx, embs in embeddings_by_identity.items():
    ident_of_emb.extend([ident_idx] * len(embs))
ident_of_emb = np.asarray(ident_of_emb)

rng = np.random.default_rng(42)
N_IMPOSTOR_PAIRS = 50000
impostor_sims = []
n_total = len(all_embs)
attempts = 0
while len(impostor_sims) < N_IMPOSTOR_PAIRS and attempts < N_IMPOSTOR_PAIRS * 5:
    attempts += 1
    i, j = rng.integers(0, n_total, size=2)
    if i == j or ident_of_emb[i] == ident_of_emb[j]:
        continue
    impostor_sims.append(float(all_embs[i] @ all_embs[j]))
impostor_sims = np.asarray(impostor_sims)

print(f"Genuine pairs:  {len(genuine_sims)}  mean={genuine_sims.mean():.3f}  "
      f"5th pct={np.percentile(genuine_sims, 5):.3f}")
print(f"Impostor pairs: {len(impostor_sims)} mean={impostor_sims.mean():.3f}  "
      f"95th pct={np.percentile(impostor_sims, 95):.3f}")

thresholds = np.linspace(0.0, 1.0, 501)
fars = np.array([(impostor_sims >= t).mean() for t in thresholds])
frrs = np.array([(genuine_sims < t).mean() for t in thresholds])

diff = fars - frrs
sign_changes = np.where(np.diff(np.sign(diff)) != 0)[0]
if len(sign_changes) == 0:
    eer_idx = int(np.argmin(np.abs(diff)))
else:
    eer_idx = sign_changes[0]
t_eer = float(thresholds[eer_idx])
eer = float((fars[eer_idx] + frrs[eer_idx]) / 2)
print(f"EER ~ {eer*100:.2f} % at t = {t_eer:.3f}")

far_idx = int(np.argmin(np.abs(fars - FAR_TARGET)))
t_far_target = float(thresholds[far_idx])
frr_at_far_target = float(frrs[far_idx])
print(f"Operating point FAR = {FAR_TARGET*100:.1f}%  ->  t = {t_far_target:.3f}, "
      f"FRR = {frr_at_far_target*100:.2f}%")

t_accept = t_eer
genuine_5pct = float(np.percentile(genuine_sims, 5))
margin = max(t_accept - genuine_5pct, 0.02)
t_reject = round(t_accept - margin, 3)
print(f"Chosen thresholds:  t_accept = {t_accept:.3f}   t_reject = {t_reject:.3f}")

plt.figure(figsize=(8, 5))
plt.hist(impostor_sims, bins=80, alpha=0.6, label="impostor pairs", density=True)
plt.hist(genuine_sims, bins=80, alpha=0.6, label="genuine pairs", density=True)
for t, lbl in [(t_accept, "t_accept"), (t_reject, "t_reject")]:
    plt.axvline(t, linestyle="--", label=f"{lbl}={t:.3f}")
plt.xlabel("cosine similarity"); plt.ylabel("density")
plt.title("LFW genuine vs impostor similarity distributions")
plt.legend(); plt.tight_layout()
plt.savefig("reports/step02_sim_distribution.png", dpi=150); plt.close()

plt.figure(figsize=(8, 5))
plt.plot(thresholds, fars, label="FAR")
plt.plot(thresholds, frrs, label="FRR")
plt.axvline(t_eer, color="k", linestyle=":", label=f"EER t={t_eer:.3f}")
plt.scatter([t_eer], [eer], color="red", zorder=5)
plt.xlabel("threshold"); plt.ylabel("error rate")
plt.title(f"FAR/FRR vs threshold  (EER ~ {eer*100:.2f}%)")
plt.legend(); plt.tight_layout()
plt.savefig("reports/step02_far_frr_curves.png", dpi=150); plt.close()

tpr = 1.0 - frrs
plt.figure(figsize=(6, 6))
plt.plot(fars, tpr, label="LFW (measured)")
plt.plot([0, 1], [0, 1], color="grey", linestyle=":", label="chance")
plt.scatter([eer], [1 - eer], color="red", zorder=5, label=f"EER={eer*100:.2f}%")
plt.xlabel("FAR (false positive rate)"); plt.ylabel("1 - FRR (true positive rate)")
plt.title("ROC — verification on LFW")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("reports/step02_roc.png", dpi=150); plt.close()

out = {
    "source": "LFW",
    "n_genuine_pairs": int(len(genuine_sims)),
    "n_impostor_pairs": int(len(impostor_sims)),
    "n_identities": int(lfw.target_names.shape[0]),
    "max_images_per_id": MAX_IMAGES_PER_ID,
    "eer": round(eer, 4),
    "t_eer": round(t_eer, 4),
    "far_target": FAR_TARGET,
    "t_at_far_target": round(t_far_target, 4),
    "frr_at_far_target": round(frr_at_far_target, 4),
    "t_accept": round(t_accept, 4),
    "t_reject": round(t_reject, 4),
    "genuine_mean": round(float(genuine_sims.mean()), 4),
    "genuine_5th_pct": round(genuine_5pct, 4),
    "impostor_mean": round(float(impostor_sims.mean()), 4),
    "impostor_95th_pct": round(float(np.percentile(impostor_sims, 95)), 4),
}
with open("reports/step02_thresholds.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nWrote reports/step02_thresholds.json")
print(json.dumps(out, indent=2))
