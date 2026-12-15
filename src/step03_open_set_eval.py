"""
step03_open_set_eval.py — open-set identification evaluation.

Simulates deployment: some students are enrolled, some people walking past
are NOT enrolled ("unknown strangers"). Measures whether the system correctly
rejects unknowns rather than forcing a match to the nearest identity.

Split: 25% of LFW identities held out as unknowns (>= 10 required by rubric),
75% enrolled. For each enrolled identity: first 5 images build the template,
next (up to 10) images are test queries. All unknown images are impostor
queries.

Thresholds come from reports/step02_thresholds.json — nothing is hardcoded.
"""
import os, json, csv
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people
from insightface.app import FaceAnalysis
from src.recognition import build_template, match, l2_normalize

# ---- config ---------------------------------------------------------------
MIN_FACES_PER_PERSON = 20
N_ENROL_IMAGES       = 5
MAX_TEST_IMAGES_ID   = 10
UNKNOWN_FRAC         = 0.25
MIN_UNKNOWN          = 10
SEED                 = 42
LETTERBOX_SIDE       = 640
LETTERBOX_FACE_PX    = 380
# ---------------------------------------------------------------------------

with open("reports/step02_thresholds.json") as f:
    TH = json.load(f)
T_ACCEPT = TH["t_accept"]
T_REJECT = TH["t_reject"]
print(f"Using LFW-calibrated thresholds: t_accept={T_ACCEPT}  t_reject={T_REJECT}")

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


def embed(img_bgr):
    faces = app.get(letterbox(img_bgr))
    if not faces:
        return None
    f = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    e = getattr(f, "normed_embedding", None)
    if e is None:
        e = l2_normalize(f.embedding)
    return np.asarray(e, dtype=np.float64)


print("Loading LFW ...")
lfw = fetch_lfw_people(min_faces_per_person=MIN_FACES_PER_PERSON, resize=1.0, color=True)
n_ids = lfw.target_names.shape[0]
print(f"LFW: {lfw.images.shape[0]} images, {n_ids} identities")

rng = np.random.default_rng(SEED)
all_ids = np.arange(n_ids)
rng.shuffle(all_ids)
n_unknown = max(MIN_UNKNOWN, int(round(UNKNOWN_FRAC * n_ids)))
unknown_ids = all_ids[:n_unknown]
enrolled_ids = all_ids[n_unknown:]
print(f"Split: {len(enrolled_ids)} enrolled identities, {len(unknown_ids)} unknown identities")

# ---- build enrolled templates -------------------------------------------
templates = {}
for ident_idx in enrolled_ids:
    name = lfw.target_names[ident_idx]
    idxs = np.where(lfw.target == ident_idx)[0]
    if len(idxs) < N_ENROL_IMAGES + 1:
        continue
    embs = []
    for ii in idxs[:N_ENROL_IMAGES]:
        e = embed((lfw.images[ii][..., ::-1] * 255).astype(np.uint8))
        if e is not None:
            embs.append(e)
    if len(embs) < 3:
        continue
    t, _ = build_template(embs)
    templates[name] = t
print(f"Enrolled {len(templates)} identities")

# ---- enrolled test queries ----------------------------------------------
results = []
for ident_idx in enrolled_ids:
    name = lfw.target_names[ident_idx]
    if name not in templates:
        continue
    idxs = np.where(lfw.target == ident_idx)[0][N_ENROL_IMAGES:][:MAX_TEST_IMAGES_ID]
    for ii in idxs:
        e = embed((lfw.images[ii][..., ::-1] * 255).astype(np.uint8))
        if e is None:
            continue
        r = match(e, templates, T_ACCEPT, T_REJECT)
        results.append(dict(true_id=name, is_unknown=False,
                            decision=r.decision, predicted=r.identity or "",
                            similarity=r.similarity))

# ---- unknown (impostor) queries -----------------------------------------
for ident_idx in unknown_ids:
    name = lfw.target_names[ident_idx]
    idxs = np.where(lfw.target == ident_idx)[0][:MAX_TEST_IMAGES_ID]
    for ii in idxs:
        e = embed((lfw.images[ii][..., ::-1] * 255).astype(np.uint8))
        if e is None:
            continue
        r = match(e, templates, T_ACCEPT, T_REJECT)
        results.append(dict(true_id=name, is_unknown=True,
                            decision=r.decision, predicted=r.identity or "",
                            similarity=r.similarity))

# ---- persist per-query CSV for step-4 error analysis --------------------
with open("reports/step03_open_set_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["true_id", "is_unknown", "decision",
                                      "predicted", "similarity"])
    w.writeheader()
    w.writerows(results)

# ---- metrics -------------------------------------------------------------
enrolled_q = [r for r in results if not r["is_unknown"]]
unknown_q  = [r for r in results if r["is_unknown"]]
N_e, N_u = len(enrolled_q), len(unknown_q)

correct        = sum(1 for r in enrolled_q if r["decision"] == "accept" and r["predicted"] == r["true_id"])
wrong_id       = sum(1 for r in enrolled_q if r["decision"] == "accept" and r["predicted"] != r["true_id"])
rejected_e     = sum(1 for r in enrolled_q if r["decision"] == "reject")
review_e       = sum(1 for r in enrolled_q if r["decision"] == "review")
false_accept_u = sum(1 for r in unknown_q if r["decision"] == "accept")
review_u       = sum(1 for r in unknown_q if r["decision"] == "review")
correct_rej_u  = sum(1 for r in unknown_q if r["decision"] == "reject")

# Macro per-identity precision/recall/F1 (open-set, unknown as the negative)
per_identity = {}
for name in templates:
    tp = sum(1 for r in enrolled_q if r["true_id"] == name and r["decision"] == "accept" and r["predicted"] == name)
    fp = sum(1 for r in results  if r["true_id"] != name and r["decision"] == "accept" and r["predicted"] == name)
    fn = sum(1 for r in enrolled_q if r["true_id"] == name and not (r["decision"] == "accept" and r["predicted"] == name))
    p = tp / (tp + fp) if (tp + fp) else float("nan")
    rc = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * p * rc / (p + rc)) if (p + rc) and not (np.isnan(p) or np.isnan(rc)) else float("nan")
    per_identity[name] = dict(tp=tp, fp=fp, fn=fn,
                              precision=p, recall=rc, f1=f1)

macro_p  = float(np.nanmean([v["precision"] for v in per_identity.values()]))
macro_r  = float(np.nanmean([v["recall"]    for v in per_identity.values()]))
macro_f1 = float(np.nanmean([v["f1"]        for v in per_identity.values()]))

print("=" * 60)
print(f"Enrolled test queries: {N_e}")
print(f"  Accepted (correct):       {correct}       ({100*correct/N_e:.2f}%)")
print(f"  Accepted (WRONG id):      {wrong_id}      ({100*wrong_id/N_e:.2f}%)   <-- misdentification")
print(f"  Review (ambiguous):       {review_e}      ({100*review_e/N_e:.2f}%)")
print(f"  Rejected (missed mark):   {rejected_e}    ({100*rejected_e/N_e:.2f}%)")
print(f"Unknown test queries: {N_u}")
print(f"  Rejected (correct):       {correct_rej_u} ({100*correct_rej_u/N_u:.2f}%)")
print(f"  Review (ambiguous):       {review_u}      ({100*review_u/N_u:.2f}%)")
print(f"  ACCEPTED (FALSE):         {false_accept_u} ({100*false_accept_u/N_u:.2f}%)   <-- impostor accepted")
print("-" * 60)
print(f"Identification accuracy:            {100*correct/N_e:.2f}%")
print(f"Deployment FRR (enrolled rejected):  {100*rejected_e/N_e:.2f}%")
print(f"Deployment FAR (unknown accepted):   {100*false_accept_u/N_u:.2f}%")
print(f"Review rate (enrolled / unknown):    {100*review_e/N_e:.2f}% / {100*review_u/N_u:.2f}%")
print(f"Macro precision / recall / F1:       {macro_p:.4f} / {macro_r:.4f} / {macro_f1:.4f}")
print("=" * 60)

summary = dict(
    source="LFW-open-set",
    n_enrolled_identities=len(templates),
    n_unknown_identities=int(len(unknown_ids)),
    n_enrolled_queries=int(N_e),
    n_unknown_queries=int(N_u),
    t_accept=T_ACCEPT, t_reject=T_REJECT,
    correct_accept=correct, wrong_id_accept=wrong_id,
    review_enrolled=review_e, rejected_enrolled=rejected_e,
    correct_reject_unknown=correct_rej_u, review_unknown=review_u,
    false_accept_unknown=false_accept_u,
    identification_accuracy=round(correct / N_e, 4) if N_e else 0,
    frr_deployment=round(rejected_e / N_e, 4) if N_e else 0,
    far_deployment=round(false_accept_u / N_u, 4) if N_u else 0,
    macro_precision=round(macro_p, 4),
    macro_recall=round(macro_r, 4),
    macro_f1=round(macro_f1, 4),
    per_identity={k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                      for kk, vv in v.items()}
                  for k, v in per_identity.items()},
)
with open("reports/step03_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# ---- similarity histogram by outcome class ------------------------------
fig, ax = plt.subplots(figsize=(11, 5))
bins = np.linspace(0, 1, 60)
def _h(data, label, color):
    if data:
        ax.hist(data, bins=bins, alpha=0.55, label=f"{label} (n={len(data)})", color=color)
_h([r["similarity"] for r in enrolled_q if r["decision"]=="accept" and r["predicted"]==r["true_id"]], "enrolled: correct accept", "green")
_h([r["similarity"] for r in enrolled_q if r["decision"]=="accept" and r["predicted"]!=r["true_id"]], "enrolled: WRONG id",       "orange")
_h([r["similarity"] for r in enrolled_q if r["decision"]=="review"], "enrolled: review", "gold")
_h([r["similarity"] for r in enrolled_q if r["decision"]=="reject"], "enrolled: reject", "red")
_h([r["similarity"] for r in unknown_q  if r["decision"]=="reject"], "unknown: reject (correct)", "gray")
_h([r["similarity"] for r in unknown_q  if r["decision"]=="review"], "unknown: review", "purple")
_h([r["similarity"] for r in unknown_q  if r["decision"]=="accept"], "unknown: ACCEPT (bad)", "black")
ax.axvline(T_ACCEPT, linestyle="--", color="black", label=f"t_accept={T_ACCEPT}")
ax.axvline(T_REJECT, linestyle="--", color="navy",  label=f"t_reject={T_REJECT}")
ax.set_xlabel("cosine similarity"); ax.set_ylabel("count")
ax.set_title("Step 3 — open-set similarity by outcome class")
ax.legend(fontsize=8, loc="upper center")
plt.tight_layout()
plt.savefig("reports/step03_open_set_hist.png", dpi=150); plt.close()

print("\nWrote reports/step03_open_set_results.csv, step03_summary.json, step03_open_set_hist.png")
