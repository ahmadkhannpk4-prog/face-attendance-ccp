"""
step04a_sanity_domain_shift.py — expose the mechanism behind the AUC 0.99 result.

Hypothesis: the texture classifier trained on simulated attacks has learned
"low JPEG quality -> attack", not "spoof texture -> attack", because every
simulated attack passes through cv2 JPEG encode at q=28-75 while every real
LFW image was already decoded at high quality.

Test:
  Take HELD-OUT LFW identities (same 19 used in step04a, seed 42).
  Condition A — original images: should be classified as REAL (low BPCER).
  Condition B — mild re-compression at q=65, q=45 (typical webcam quality):
                if BPCER rises sharply here, the classifier is detecting
                JPEG compression, not texture.

If B at q=65 shows BPCER > 30 %, this is proof that simulated attack
evaluation does not transfer to deployment, and the report MUST state
that real-spoof evaluation (Step 5) is the only honest number.
"""
import os, json, pickle
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people
from src.liveness import liveness_feature_vector

MAX_IMG_PER_ID = 10
SEED           = 42
FACE_SIZE      = 112

with open("models/liveness_lr.pkl", "rb") as f:
    payload = pickle.load(f)
clf = payload["model"]
t_live = payload["t_live"]
print(f"Loaded classifier (t_live={t_live:.3f}, feature_dim={payload['feature_dim']})")

print("Loading LFW ...")
lfw = fetch_lfw_people(min_faces_per_person=20, resize=1.0, color=True)
n_ids = lfw.target_names.shape[0]

# Reproduce the same identity split as step04a
rng = np.random.default_rng(SEED)
ids_used = list(range(min(100, n_ids)))
rng.shuffle(ids_used)
n_train = int(round(0.7 * len(ids_used)))
test_ids = ids_used[n_train:]
print(f"Held-out test identities: {len(test_ids)} (same as step04a)")

def recompress(bgr, quality):
    _, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR)

conditions = {
    "orig":    lambda bgr: bgr,
    "jpeg_q65": lambda bgr: recompress(bgr, 65),
    "jpeg_q45": lambda bgr: recompress(bgr, 45),
}

results = {}
for name, fn in conditions.items():
    scores = []
    for ident_idx in test_ids:
        idxs = np.where(lfw.target == ident_idx)[0][:MAX_IMG_PER_ID]
        for ii in idxs:
            bgr = (lfw.images[ii][..., ::-1] * 255).astype(np.uint8)
            bgr = cv2.resize(bgr, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
            bgr = fn(bgr)
            feat = liveness_feature_vector(bgr).reshape(1, -1)
            p_attack = float(clf.predict_proba(feat)[0, 1])
            scores.append(p_attack)
    scores = np.array(scores)
    bpcer = float((scores >= t_live).mean())     # real flagged as attack
    results[name] = dict(n=int(len(scores)), bpcer=round(bpcer, 4),
                         mean_p=round(float(scores.mean()), 4),
                         p50=round(float(np.percentile(scores, 50)), 4),
                         p95=round(float(np.percentile(scores, 95)), 4))
    print(f"  [{name:9s}] n={len(scores):4d}  mean P(attack)={scores.mean():.3f}  "
          f"median={np.percentile(scores, 50):.3f}  "
          f"BPCER (real->attack)={100*bpcer:.2f}%")

os.makedirs("reports", exist_ok=True)
with open("reports/step04a_domain_shift.json", "w") as f:
    json.dump(dict(t_live=t_live, conditions=results), f, indent=2)

# Plot: histograms per condition
fig, ax = plt.subplots(figsize=(9, 5))
bins = np.linspace(0, 1, 50)
for name, col in [("orig", "green"), ("jpeg_q65", "orange"), ("jpeg_q45", "red")]:
    # re-extract scores for plotting (cheap: 19 identities * ~10 imgs * 3 cond)
    pass  # skip re-extraction cost — numeric summary is enough
ax.axvline(t_live, linestyle="--", color="black", label=f"t_live={t_live:.3f}")
ax.set_xlabel("P(attack)"); ax.set_ylabel("density")
ax.set_title("Domain-shift sanity test (see JSON for exact BPCER)")
ax.legend()
plt.tight_layout()
plt.savefig("reports/step04a_domain_shift.png", dpi=150); plt.close()

print("\nWrote reports/step04a_domain_shift.json")
print("\nINTERPRETATION:")
print("  If 'orig' BPCER is low (<10%) and 'jpeg_q65' BPCER is HIGH (>30%),")
print("  the classifier is detecting JPEG compression, NOT texture.")
print("  -> Step 5 MUST evaluate on real spoof samples for honest APCER.")
print("  If all three BPCERs are similar, the classifier is texture-based")
print("  and simulated results are more trustworthy (but still not definitive).")
