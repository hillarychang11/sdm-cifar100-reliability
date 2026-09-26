"""
Trains the ResNet-18 baseline on CIFAR-100.

Usage:
    python train.py --epochs 100 --seed 0

Saves a checkpoint to checkpoints/resnet18_seed{seed}.pt containing the
model weights plus the training history, so this same script (run with a
different --seed) is how you get the "repeat across seeds" requirement
from your roadmap.
"""

import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim

from data import get_cifar100_splits
from model import build_model


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, cal_loader, test_loader = get_cifar100_splits(
        batch_size=args.batch_size
    )

    model = build_model(num_classes=100).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                           weight_decay=args.weight_decay, nesterov=True)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    for epoch in range(args.epochs):
        model.train()
        start = time.time()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        cal_acc = evaluate(model, cal_loader, device)
        elapsed = time.time() - start
        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"loss {running_loss/len(train_loader):.4f} | "
              f"cal acc {cal_acc:.4f} | {elapsed:.1f}s")

        if cal_acc > best_acc:
            best_acc = cal_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "cal_acc": cal_acc,
                "seed": args.seed,
            }, f"checkpoints/resnet18_seed{args.seed}.pt")

    test_acc = evaluate(model, test_loader, device)
    print(f"\nFinal test accuracy (last epoch, not necessarily best): {test_acc:.4f}")
    print(f"Best checkpoint saved at cal acc: {best_acc:.4f}")


if __name__ == "__main__":
    main()
