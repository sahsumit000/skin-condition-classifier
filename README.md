# Skin Condition Image Classification

EfficientNet-B0 transfer learning in PyTorch.
**Educational project only. It is not a medical device and cannot diagnose.**

## Files
| File | Purpose |
|---|---|
| `common.py` | Transforms, model, loading |
| `prepare_data.py` | Train/val/test split |
| `train.py` | Training |
| `evaluate.py` | Test metrics, confusion matrix |
| `predict.py` | Classify one image |
| `app.py` | Web demo |

## Setup
    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt

## Data
No images are included. Check the licence of any dataset you download.

**Option A, HAM10000** (dermatoscopic images, 7 classes): put the images in `ham_images/`, then

    python prepare_data.py --metadata HAM10000_metadata.csv --source ham_images

**Option B, your own images**, one folder per class (`raw/acne/`, `raw/eczema/`, ...):

    python prepare_data.py --source raw

## Run
    python train.py
    python evaluate.py
    python predict.py photo.jpg
    python app.py

A GPU is strongly recommended. The first run downloads pretrained weights.

## Limitations
- A model trained on dermatoscopic images will not work reliably on phone photos.
- Check performance per class and across skin tones; overall accuracy can hide failures.
- With your own images, keep photos of the same person in one split, or scores will be inflated.
  `prepare_data.py` groups by lesion only for HAM10000.
# skin-condition-classifier

## Quick run with DermaMNIST (small subset)
    pip install medmnist
    python get_small_data.py
    python train.py --epochs 5 --head-epochs 2
    python evaluate.py
    python app.py

## Results (small run: 64 px images, up to 100 per class)
| Metric | Score |
|---|---|
| Test accuracy | 0.53 |
| Balanced accuracy | 0.56 |
| Macro F1 | 0.51 |

These scores are too low for any medical use.
