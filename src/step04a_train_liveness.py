"""
step04a_train_liveness.py — train and evaluate the LBP+FFT liveness classifier.

DEVELOPMENT TOOL. Uses SIMULATED spoof samples (print / screen / video-replay
artefacts applied to LFW faces) so we can train and initial-evaluate the
classifier before real spoof samples are collected. The final report must
replace the test set with 100+ REAL self-collected spoof samples (Step 5).

Train/test split is BY IDENTITY (not by image) to prevent identity leakage:
the classifier must generalise to unseen identities, not memorise faces.

Metrics (ISO/IEC 30107 convention):
  APCER = Attack Presentation Classification Error Rate
        = fraction of attacks incorrectly classified as REAL (missed attacks)
  BPCER = Bona-fide Presentation Classification Error Rate
        = fraction of real presentations incorrectly classified as ATTACK
        (false alarms → real student is forced into a re-scan).
"""
import os, json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import pickle

from src.liveness import liveness_feature_vector

MAX_IDS       = 100       # use up to 100 LFW identities
MAX_IMG_PER_ID= 10
TRAIN_FRAC    = 0.7
SEED          = 42
FACE_SIZE     = 112

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
rng = np.random.default_rng(SEED)


# ---------------- spoof simulators (print / screen / video) ---------------
# Hardened: randomised moire frequency, phase, blur, gamma and JPEG quality
# so the classifier cannot memorise a single synthetic fingerprint. Simulated
# attacks are still only a DEVELOPMENT PROXY — real-world numbers come from
# Step 5 self-collected samples.


def simulate_print(img_bgr, rng):
    # Paper: slight desaturation, halftone dot lattice at random pitch/angle,
    # print gamut compression, variable JPEG.
    out = cv2.GaussianBlur(img_bgr, (3, 3), float(rng.uniform(0.5, 1.2)))
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] *= rng.uniform(0.55, 0.85)
    out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    h, w = out.shape[:2]
    yy, xx = np.indices((h, w))
    pitch = rng.uniform(2.5, 4.0)
    angle = rng.uniform(0, np.pi)
    xr = xx * np.cos(angle) + yy * np.sin(angle)
    yr = -xx * np.sin(angle) + yy * np.cos(angle)
    amp = rng.uniform(1.5, 4.0)
    pattern = amp * np.sin(2 * np.pi * xr / pitch) * np.sin(2 * np.pi * yr / pitch)
    out = np.clip(out.astype(np.float32) + pattern[..., None], 0, 255).astype(np.uint8)
    gamma = rng.uniform(0.85, 1.15)
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
    out = cv2.LUT(out, lut)
    q = int(rng.integers(40, 75))
    _, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR)


def simulate_screen(img_bgr, rng):
    # Screen: random moire orientation and pitch, RGB subpixel tint shift,
    # variable brightness hot-spot (glare), variable blur, variable JPEG.
    out = img_bgr.copy().astype(np.float32)
    h, w = out.shape[:2]
    yy, xx = np.indices((h, w))
    angle = rng.uniform(0, np.pi)
    xr = xx * np.cos(angle) + yy * np.sin(angle)
    yr = -xx * np.sin(angle) + yy * np.cos(angle)
    f1 = rng.uniform(0.15, 0.45)
    amp1 = rng.uniform(1.5, 5.0)
    moire = amp1 * np.sin(2 * np.pi * f1 * xr + rng.uniform(0, 2 * np.pi)) * \
            np.sin(2 * np.pi * f1 * yr + rng.uniform(0, 2 * np.pi))
    out = np.clip(out + moire[..., None], 0, 255)
    out[..., 0] *= rng.uniform(1.00, 1.12)   # blue channel drift
    out[..., 2] *= rng.uniform(0.88, 1.00)   # red channel drift
    cx = int(rng.integers(w // 4, 3 * w // 4))
    cy = int(rng.integers(h // 4, 3 * h // 4))
    radius = int(rng.integers(10, 28))
    mask = ((xx - cx) ** 2 + (yy - cy) ** 2) < radius ** 2
    out[mask] = np.clip(out[mask] + rng.uniform(25, 60), 0, 255)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.3, 0.9)))
    q = int(rng.integers(30, 70))
    _, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR)


def simulate_video(img_bgr, rng):
    # Video replay: strong JPEG, directional motion blur (random direction),
    # additive sensor noise, gamma drift, second JPEG pass.
    q1 = int(rng.integers(28, 55))
    _, jpg = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, q1])
    out = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
    k = int(rng.integers(3, 8)) | 1
    kernel = np.zeros((k, k))
    if rng.random() < 0.5:
        kernel[k // 2, :] = 1.0 / k
    else:
        kernel[:, k // 2] = 1.0 / k
    out = cv2.filter2D(out, -1, kernel)
    gamma = rng.uniform(0.9, 1.1)
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
    out = cv2.LUT(out, lut)
    noise_std = rng.uniform(2.0, 6.0)
    noise = rng.normal(0, noise_std, out.shape).astype(np.float32)
    out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    q2 = int(rng.integers(35, 65))
    _, jpg2 = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q2])
    return cv2.imdecode(jpg2, cv2.IMREAD_COLOR)


# ---------------- load LFW identities ------------------------------------
print("Loading LFW ...")
lfw = fetch_lfw_people(min_faces_per_person=20, resize=1.0, color=True)
n_ids = lfw.target_names.shape[0]
ids_used = list(range(min(MAX_IDS, n_ids)))
print(f"Using {len(ids_used)} identities, up to {MAX_IMG_PER_ID} images each")

# Split identities: train vs test
rng.shuffle(ids_used)
n_train_ids = int(round(TRAIN_FRAC * len(ids_used)))
train_ids = ids_used[:n_train_ids]
test_ids  = ids_used[n_train_ids:]
print(f"Train identities: {len(train_ids)}  Test identities: {len(test_ids)}")




def _recompress(bgr, rng, q_lo=35, q_hi=90):
    """Random JPEG recompression — nuisance variable during training so that
    JPEG quality cannot be used as a class signal. Real samples and attack
    samples both span this distribution; the classifier must learn texture."""
    q = int(rng.integers(q_lo, q_hi))
    _, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR)

def build_set(ids):
    X, y, attack_type = [], [], []
    for ident_idx in ids:
        idxs = np.where(lfw.target == ident_idx)[0][:MAX_IMG_PER_ID]
        for ii in idxs:
            rgb = lfw.images[ii]
            bgr = (rgb[..., ::-1] * 255).astype(np.uint8)
            bgr = cv2.resize(bgr, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
            # Real sample: pass through random JPEG (nuisance) so the
            # classifier cannot separate classes by compression quality.
            bgr_real = _recompress(bgr, rng, 35, 90)
            X.append(liveness_feature_vector(bgr_real)); y.append(0); attack_type.append("real")
            for atype, fn in [("print", simulate_print), ("screen", simulate_screen), ("video", simulate_video)]:
                fake = fn(bgr, rng)
                X.append(liveness_feature_vector(fake)); y.append(1); attack_type.append(atype)
    return np.array(X), np.array(y), np.array(attack_type)


print("Building train features ...")
Xtr, ytr, _ = build_set(train_ids)
print(f"  {Xtr.shape[0]} samples ({int((ytr==0).sum())} real, {int((ytr==1).sum())} attack)")
print("Building test features ...")
Xte, yte, at_te = build_set(test_ids)
print(f"  {Xte.shape[0]} samples ({int((yte==0).sum())} real, {int((yte==1).sum())} attack)")

# ---------------- train Logistic Regression ------------------------------
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, alpha=1.0, random_state=SEED))
clf.fit(Xtr, ytr)

# score = P(attack)
p_attack_te = clf.predict_proba(Xte)[:, 1]

# Choose threshold: at the point where BPCER = 5 % (i.e. 5th percentile of
# real-class scores), a common liveness operating point in the literature.
real_scores = p_attack_te[yte == 0]
attack_scores = p_attack_te[yte == 1]
t_live = float(np.percentile(real_scores, 95))   # 5% of real accepted as attack
# Decision: real if p_attack < t_live.

def apcer_for(atype):
    m = at_te == atype
    if m.sum() == 0:
        return float('nan'), 0
    return float((p_attack_te[m] < t_live).mean()), int(m.sum())

bpcer = float((real_scores >= t_live).mean())
apcer_print, n_print = apcer_for("print")
apcer_screen, n_screen = apcer_for("screen")
apcer_video, n_video = apcer_for("video")

try:
    auc = float(roc_auc_score(yte, p_attack_te))
except Exception:
    auc = float('nan')

print("\n" + "=" * 60)
print(f"Liveness classifier — Logistic Regression on LBP+FFT (176-D)")
print(f"  Threshold t_live = {t_live:.3f}  (BPCER fixed at 5%)")
print("-" * 60)
print(f"  AUC on held-out identities: {auc:.4f}")
print(f"  BPCER  (real flagged as attack):  {100*bpcer:.2f}%")
print(f"  APCER print  (n={n_print:4d}):      {100*apcer_print:.2f}%")
print(f"  APCER screen (n={n_screen:4d}):      {100*apcer_screen:.2f}%")
print(f"  APCER video  (n={n_video:4d}):      {100*apcer_video:.2f}%")
print(f"  Mean APCER:                        {100*np.nanmean([apcer_print, apcer_screen, apcer_video]):.2f}%")
print("=" * 60)

# ---------------- save model + summary + plots --------------------------
with open("models/liveness_lr.pkl", "wb") as f:
    pickle.dump(dict(model=clf, t_live=t_live, feature_dim=Xtr.shape[1],
                     train_real=int((ytr==0).sum()), train_attack=int((ytr==1).sum()),
                     test_real=int((yte==0).sum()), test_attack=int((yte==1).sum()),
                     note="Trained on simulated attacks on LFW with JPEG randomisation on BOTH classes (nuisance-controlled)."), f)

summary = dict(
    source="LFW-simulated-attacks",
    n_train_identities=len(train_ids), n_test_identities=len(test_ids),
    n_train_samples=int(len(ytr)), n_test_samples=int(len(yte)),
    feature_dim=int(Xtr.shape[1]),
    threshold_t_live=round(t_live, 4),
    auc=round(auc, 4),
    bpcer=round(bpcer, 4),
    apcer_print=round(apcer_print, 4), n_print=int(n_print),
    apcer_screen=round(apcer_screen, 4), n_screen=int(n_screen),
    apcer_video=round(apcer_video, 4), n_video=int(n_video),
    apcer_mean=round(float(np.nanmean([apcer_print, apcer_screen, apcer_video])), 4),
)
with open("reports/step04a_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# Plots: score distributions + per-attack bars
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
bins = np.linspace(0, 1, 60)
axes[0].hist(p_attack_te[yte==0], bins=bins, alpha=0.6, label=f"real (n={int((yte==0).sum())})", color="green")
for atype, color in [("print","gold"),("screen","orange"),("video","red")]:
    m = at_te == atype
    if m.sum():
        axes[0].hist(p_attack_te[m], bins=bins, alpha=0.55, label=f"{atype} (n={int(m.sum())})", color=color)
axes[0].axvline(t_live, linestyle="--", color="black", label=f"t_live={t_live:.3f}")
axes[0].set_xlabel("P(attack)"); axes[0].set_ylabel("count")
axes[0].set_title("Score distributions by class"); axes[0].legend(fontsize=8)

bars = [bpcer, apcer_print, apcer_screen, apcer_video]
labels = ["BPCER", "APCER\nprint", "APCER\nscreen", "APCER\nvideo"]
colors = ["green", "gold", "orange", "red"]
axes[1].bar(labels, [100*v for v in bars], color=colors)
axes[1].set_ylabel("error rate (%)")
axes[1].set_title(f"BPCER fixed at 5 %  |  AUC = {auc:.3f}")
for i, v in enumerate(bars):
    axes[1].text(i, 100*v + 0.5, f"{100*v:.1f}%", ha="center", fontsize=10)
plt.tight_layout()
plt.savefig("reports/step04a_liveness.png", dpi=150); plt.close()

print("\nWrote models/liveness_lr.pkl, reports/step04a_summary.json, reports/step04a_liveness.png")
