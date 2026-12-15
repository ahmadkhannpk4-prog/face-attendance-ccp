"""
STEP 1b — Verify the pretrained InsightFace buffalo_s pipeline on CPU.

What this script proves (each line is a design decision you must defend):
1. SCRFD face detector + MobileFaceNet embedding model load on CPU-only
   (provider = CPUExecutionProvider; ctx_id=-1 disables CUDA entirely).
2. Face detection + alignment + embedding extraction work end-to-end on an
   RGB image from LFW.
3. The output embedding is a 512-D L2-normalized vector (cosine-ready).
4. Measured latency on THIS laptop CPU — this is the number that goes in
   your report for the "1-2 s per person" non-functional requirement.

Design notes you must be able to explain in the viva:
- buffalo_s = SCRFD-500M detector + w600k_mbf (MobileFaceNet) recognition.
  Small, ~120 MB pack, chosen for CPU speed AND because it satisfies the
  "small model + database footprint" requirement.
- Face alignment to 112x112 via the 5 landmarks SCRFD returns is NOT cosmetic:
  ArcFace/MobileFaceNet were trained on aligned crops. Skipping alignment
  costs several percentage points of accuracy.
- Cosine similarity is used (not Euclidean) because ArcFace-family models are
  trained with an angular-margin loss: embeddings live on the unit sphere and
  the natural "same person?" test is dot-product = cos(theta).
- Nothing here is our own core design. This is the FEATURE EXTRACTOR only.
  Matching strategy, threshold logic, unknown-rejection, and liveness will be
  designed by us on top of these embeddings in Step 2 onward.
"""
import time
import numpy as np

try:
    from insightface.app import FaceAnalysis  # standard namespace
except ImportError:
    from insightfacex.app import FaceAnalysis  # fork fallback

from sklearn.datasets import fetch_lfw_people

# 1. Build the CPU-only analysis pipeline
app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))  # ctx_id=-1 => CPU explicitly

# 2. Load one LFW image and convert RGB-float[0,1] -> BGR-uint8 (OpenCV format)
lfw = fetch_lfw_people(min_faces_per_person=70, resize=1.0, color=True)
img_bgr = (lfw.images[0][..., ::-1] * 255).astype(np.uint8)
#              ^ RGB -> BGR                                 ^ float[0,1] -> uint8

# 3. Time end-to-end inference (detection + alignment + embedding)
t0 = time.perf_counter()
faces = app.get(img_bgr)
dt_ms = (time.perf_counter() - t0) * 1000.0

print("=" * 60)
print("InsightFace buffalo_s smoke test")
print("=" * 60)
print(f"Detected {len(faces)} face(s) in {dt_ms:.1f} ms (CPU, single frame)")

for i, f in enumerate(faces):
    emb = f.embedding
    norm = np.linalg.norm(emb)
    print(f"\nFace {i}:")
    print(f"  bbox (x1,y1,x2,y2) = {f.bbox.astype(int).tolist()}")
    print(f"  detection score    = {f.det_score:.3f}")
    print(f"  embedding shape    = {emb.shape}")
    print(f"  embedding L2 norm  = {norm:.4f}  (should be ~1.0, i.e. unit vector)")
    print(f"  first 5 dims       = {np.round(emb[:5], 3).tolist()}")
print("=" * 60)
print("If you see 1 face, 512-d embedding, L2 norm ~1.0, and a latency number,")
print("the recognition ENGINE is working. Next: our own matching layer.")
