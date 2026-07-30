# RARE25/RARE26 Neoplasia Detection — Scaled-Down Replication

A scaled-down reproduction of the RARE25/RARE26 challenge methodology for detecting **neoplasia in Barrett's Esophagus (BE)** from endoscopic images, under severe class imbalance (~18.6:1) and a very small positive-class sample (158 images).

Internship project — **IDEAS (Institute of Data Engineering, Analytics and Science Foundation), ISI Kolkata**
Period: 18th May 2026 – 31st July 2026
Mentor: Aditya Shankar Pal

**Contributors**
- Mehuli Chatterjee — MTech in Robotics and Autonomous Systems, Indian Institute of Science
- Soma Chatterjee — B.Tech Computer Science and Engineering (Hons.) Cybersecurity and Forensics, Adamas University

---

## Problem

Barrett's Esophagus is a precancerous condition. Early detection of neoplastic change enables minimally invasive treatment with >90% success, but missed detection drops five-year survival to ~15%. Neoplasia makes up <1% of surveillance cases in practice, and in our dataset only **5.1%** — making this a genuine low-prevalence detection problem where standard accuracy is a misleading metric.

## Dataset

- **RARE25 Barrett's neoplasia dataset**: 3,095 endoscopic images from 2 centers (`center_1`, `center_2`)
- Layout: `data_dir/center_*/{ndbe,neo}/*.{jpg,jpeg,png,tif,tiff,bmp}`
- Class split: 2,937 `ndbe` (benign) vs. 158 `neo` (neoplasia) — **~18.6:1 imbalance**
- Labels: `ndbe` (0) = Non-dysplastic Barrett's Esophagus, `neo` (1) = Neoplasia

## Approach

Six methods were run in increasing order of rigor, each fixing a weakness surfaced by the previous one:

| # | Method | Key idea |
|---|--------|----------|
| 1 | ResNet-50 (ImageNet), single 80/20 holdout | Establish baseline pipeline; exposes class-imbalance collapse |
| 2 | DINOv2 ViT-S/14, proper 70/15/15 split | Self-supervised backbone + Focal Loss + train-only oversampling; strongest single-split result |
| 3 | DINOv2 ViT-S/14, stratified 5-fold CV | Tests stability of Method 2's result across folds |
| 4 | GastroNet-5M (DINOv1) domain-pretrained ViT-S, 5-fold CV | Domain-specific pretraining to reduce fold variance |
| 5 | 8-backbone ensemble (ResNet-50 & ViT-S; DINOv1/MOCOv2/SimCLRv2 at multiple scales) | Most balanced final result: 79% recall / 76% precision on neoplasia |
| 6 | Unsupervised clustering baseline (K-Means, Fuzzy C-Means) | Tests whether neoplasia separates without label supervision — it doesn't |

Class imbalance was handled with **train-only minority oversampling (3–5x)** and **Focal Loss**, applied one technique at a time after an early experiment combining weighted sampling with weighted loss caused the model to collapse into predicting a single class.

Evaluation used clinically meaningful, prevalence-corrected metrics — **AUC-ROC** and **PPV@90%Recall** — rather than raw accuracy, with a strict train/validation/test split and decision thresholds always chosen on validation data before ever touching test labels.

## Key Results

| Method | Test AUC-ROC | Test PPV@90%Recall | Neo Precision / Recall |
|---|---|---|---|
| 1. ResNet-50 baseline | — | 0.093 (val) | 0.13 / 0.56 |
| 2. DINOv2 ViT-S (single split) | 0.982 | 0.710 | 0.95 / 0.75 |
| 3. DINOv2 ViT-S (5-fold ensemble) | 0.946 | 0.297 | — |
| 4. GastroNet-5M ViT-S (5-fold ensemble) | 0.979 | 0.400 | 0.40 / 0.92 |
| 5. 8-backbone ensemble | 0.956 | — | **0.76 / 0.79** |
| 6. K-Means / Fuzzy C-Means (unsupervised) | — | — | 0.00 / 0.00 |

**Main takeaways:**
- Backbone choice mattered more than any other single lever — the jump from ImageNet ResNet-50 to self-supervised DINOv2 ViT gave the largest single performance gain.
- Single train/test splits carry high variance with only ~24 neoplasia images in a test partition; 5-fold cross-validation is essential to trust the numbers.
- Domain-specific GastroNet pretraining measurably reduced fold-to-fold variance versus generic web-pretrained DINOv2.
- The 8-backbone ensemble gave the best precision/recall balance (76% precision at 79% recall) without relying on a single favorable split.
- Unsupervised clustering (K-Means / Fuzzy C-Means) on the same GastroNet embeddings **fails** to isolate neoplasia as a distinct cluster (ARI ≈ 0.006, neo precision/recall/F1 = 0) — confirming that neoplasia is a subtle, entangled signal that requires supervised, imbalance-aware learning rather than unsupervised grouping.

## Repository Structure

```
.
├── clustering_analysis.py     # Method 6: K-Means / Fuzzy C-Means baseline on GastroNet embeddings
├── report.tex                 # Full internship report (LaTeX)
└── output/                    # Generated figures & results (created at runtime)
    ├── clustering_results.json
    ├── kmeans_pca.png
    ├── fcm_pca.png
    ├── ground_truth_pca.png
    ├── comparison_3panel.png
    ├── kmeans_confusion_matrix.png
    ├── fcm_confusion_matrix.png
    ├── metrics_comparison.png
    ├── fcm_membership_distribution.png
    ├── kmeans_classification_report.txt
    └── fcm_classification_report.txt
```

## Running the Clustering Baseline (Method 6)

**Requirements**
```
torch, torchvision, timm, numpy, scikit-learn, scikit-fuzzy, matplotlib, Pillow
```

**Configure** (top of `clustering_analysis.py`):
- `DATASET_DIR` — path to the RARE25 dataset (`center_*/{ndbe,neo}/*.png` layout)
- `MODEL_WEIGHTS` — path to the GastroNet ViT-S (DINOv1) checkpoint
- `OUTPUT_DIR` — where figures/results are saved
- `MAX_IMAGES` — set to a small number for a quick test run, or `None` to use the full dataset

**Run**
```bash
python clustering_analysis.py
```

This will:
1. Load the GastroNet ViT-S backbone and extract a 384-d mean-pooled patch embedding per image
2. Run K-Means (`k=2`) and Fuzzy C-Means (`c=2`, `m=2.0`) on the embeddings
3. Map each cluster to its majority ground-truth label and score against it (accuracy, precision, recall, F1, silhouette, ARI, NMI)
4. Save PCA visualizations, confusion matrices, and a metrics comparison chart to `OUTPUT_DIR`

## Report

The full methodology, training configuration, per-method results tables, and discussion are in `report.tex`. It compiles with a standard LaTeX distribution (`pdflatex`), requires the figures referenced under `\includegraphics` to be present alongside it, and uses `geometry`, `titlesec`, `booktabs`, `graphicx`, and related standard packages.

## References

- RARE Challenge overview: https://rare26.grand-challenge.org/overview-goals/
- RARE 2025 challenge repository: https://github.com/IMSY-DKFZ/rare2025-challenge/tree/main
- Project repositories:
  - https://github.com/mehuli07/TIH-Internship/tree/main
  - https://github.com/Soma-Chatterjee/TIH-Internship.git
