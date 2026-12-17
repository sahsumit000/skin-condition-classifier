"""Train: head only first, then fine-tune the whole network."""
import argparse
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from common import DEVICE, build_model, eval_tf, train_tf


def run_epoch(model, loader, loss_fn, optimizer=None, frozen=False):
    training = optimizer is not None
    model.train(training)
    if frozen:
        model.features.eval()  # keep batch-norm statistics fixed
    total, truth, preds = 0.0, [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.set_grad_enabled(training):
            out = model(x)
            loss = loss_fn(out, y)
        if training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total += loss.item() * len(y)
        truth += y.tolist()
        preds += out.argmax(1).tolist()
    return total / len(truth), f1_score(truth, preds, average="macro", zero_division=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data", type=Path)
    p.add_argument("--epochs", default=15, type=int)
    p.add_argument("--head-epochs", default=3, type=int)
    p.add_argument("--batch", default=32, type=int)
    args = p.parse_args()
    torch.manual_seed(42)

    train_ds = ImageFolder(args.data / "train", train_tf)
    val_ds = ImageFolder(args.data / "val", eval_tf)
    assert train_ds.classes == val_ds.classes, "train and val classes differ"
    train_dl = DataLoader(train_ds, args.batch, shuffle=True, num_workers=2)
    val_dl = DataLoader(val_ds, args.batch, num_workers=2)

    # Weight rare classes more heavily
    counts = torch.bincount(torch.tensor(train_ds.targets)).float()
    weights = (counts.sum() / (len(counts) * counts)).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    model = build_model(len(train_ds.classes)).to(DEVICE)
    Path("models").mkdir(exist_ok=True)
    best = -1.0

    for epoch in range(args.epochs):
        frozen = epoch < args.head_epochs
        if epoch == 0 or epoch == args.head_epochs:
            for param in model.features.parameters():
                param.requires_grad = not frozen
            optimizer = torch.optim.AdamW(
                (q for q in model.parameters() if q.requires_grad),
                lr=1e-3 if frozen else 1e-4)
        tl, tf1 = run_epoch(model, train_dl, loss_fn, optimizer, frozen)
        vl, vf1 = run_epoch(model, val_dl, loss_fn)
        print(f"epoch {epoch + 1}: train loss {tl:.3f} f1 {tf1:.3f} | val loss {vl:.3f} f1 {vf1:.3f}")
        if vf1 > best:
            best = vf1
            torch.save({"state_dict": model.state_dict(), "classes": train_ds.classes},
                       "models/best.pt")
    print(f"Best val macro F1: {best:.3f} (saved to models/best.pt)")


if __name__ == "__main__":
    main()
