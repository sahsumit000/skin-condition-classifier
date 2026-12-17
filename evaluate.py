"""Report test-set metrics and save a confusion matrix."""
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, balanced_accuracy_score,
                             classification_report)
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from common import DEVICE, eval_tf, load_model


def main():
    model, classes = load_model("models/best.pt")
    ds = ImageFolder("data/test", eval_tf)
    assert ds.classes == classes, "test classes differ from the model's classes"
    truth, preds = [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, 32, num_workers=2):
            preds += model(x.to(DEVICE)).argmax(1).tolist()
            truth += y.tolist()

    print(classification_report(truth, preds, target_names=classes, zero_division=0))
    print(f"Balanced accuracy: {balanced_accuracy_score(truth, preds):.3f}")
    ConfusionMatrixDisplay.from_predictions(
        truth, preds, display_labels=classes, xticks_rotation=45, cmap="Blues")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    main()
