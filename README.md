<<<<<<< HEAD
# NeuroVision
Research-only brain MRI classification starter. Not a diagnostic tool.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Download the [Brain Tumor MRI dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) and place its `Training` and `Testing` directories inside `data/raw/`. Verify licensing, duplicates and patient-level separation before interpreting results. The starter uses a random image-level validation split; patient identifiers are not assumed available.

```bash
python -m src.train --epochs 5
python -m pytest
```
Training saves `models/classifier.pt`. The validation score is exploratory, not a clinical performance estimate. The held-out Testing folder is not used during training.

## Roadmap
- Baseline CNN and dataset audit
- Independent test evaluation and Grad-CAM
- MONAI U-Net segmentation with separately annotated data
- Spatial measurements, reporting, FastAPI and React

The latter components are placeholders, not implemented features.
=======
# Cancer-Detection
AI detrection for MRI scans of Brain Tumors 
>>>>>>> 5860852141181e42963d80cbc7cf829448e0a7a6
