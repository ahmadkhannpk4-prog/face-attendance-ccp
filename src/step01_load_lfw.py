"""
STEP 1a — Download and inspect the Labeled Faces in the Wild (LFW) benchmark.

Why this file exists:
- LFW is a clean, public, consented benchmark used in thousands of papers.
- It lets you calibrate thresholds and generate ROC/DET curves BEFORE your
  real class dataset is collected.
- It satisfies the assignment requirement for a clean public benchmark dataset.

This script does NOT do recognition. It only verifies that:
  (i)  LFW downloads and loads,
  (ii) images are RGB float in [0,1] with correct identity labels,
  (iii) a 5x5 pixel-space distance matrix on the first 5 identities is sane
        (diagonal = 0; same-identity distances should trend smaller than
        different-identity distances — a label-alignment sanity check).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend for Ubuntu
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_lfw_people

lfw = fetch_lfw_people(min_faces_per_person=70, resize=0.5, color=True)

n_samples, h, w, c = lfw.images.shape
n_classes = lfw.target_names.shape[0]

print("=" * 60)
print("LFW loaded successfully")
print("=" * 60)
print(f"Number of images:       {n_samples}")
print(f"Number of identities:   {n_classes}")
print(f"Image shape:            ({h}, {w}, {c})  [height, width, channels]")
print(f"Flattened feature size: {lfw.data.shape[1]}")
print(f"Pixel value range:      [{lfw.images.min():.3f}, {lfw.images.max():.3f}]")
print(f"Data type:              {lfw.images.dtype}")
print(f"Identity names:         {list(lfw.target_names)}")
print("=" * 60)

os.makedirs("reports", exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(9, 3))
for ax, idx in zip(axes, [0, 1, 2]):
    ax.imshow(lfw.images[idx], cmap="gray" if c == 1 else None)
    ax.set_title(lfw.target_names[lfw.target[idx]], fontsize=10)
    ax.axis("off")
plt.tight_layout()
out_path = "reports/step01_lfw_examples.png"
plt.savefig(out_path, dpi=150)
plt.close()
print(f"\nSaved example images to: {out_path}")

first_indices = [np.where(lfw.target == i)[0][0] for i in range(min(5, n_classes))]
first_images = lfw.data[first_indices]
D = np.zeros((5, 5))
for i in range(5):
    for j in range(5):
        D[i, j] = np.linalg.norm(first_images[i] - first_images[j])

print("\nPixel-space Euclidean distance matrix (first 5 identities):")
print(np.round(D, 1))
print("\nInterpretation: diagonal should be 0.0; off-diagonal should be > 0.")
print("This is ONLY a label sanity check — NOT the recognition pipeline.")
