import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

if __package__:
    from .p2_create_dataset import FEATURE_MODES, SEQ_LENGTH, experiment_path
else:
    from p2_create_dataset import FEATURE_MODES, SEQ_LENGTH, experiment_path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, *, num_classes):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def window_shape(feature_mode):
    return SEQ_LENGTH, 99 if feature_mode == "baseline" else 105


def main(feature_mode="baseline"):
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Features: {feature_mode} | Device: {device}")

    data_dir = experiment_path(DATA_DIR, feature_mode)
    model_dir = experiment_path(MODEL_DIR, feature_mode)
    with (data_dir / "labels.json").open(encoding="utf-8") as file:
        labels = json.load(file)

    # Load dataset
    X_train = np.load(data_dir / "X_train.npy", allow_pickle=False)
    y_train = np.load(data_dir / "y_train.npy", allow_pickle=False)
    X_val = np.load(data_dir / "X_val.npy", allow_pickle=False)
    y_val = np.load(data_dir / "y_val.npy", allow_pickle=False)
    expected_shape = window_shape(feature_mode)
    if X_train.shape[1:] != expected_shape or X_val.shape[1:] != expected_shape:
        raise ValueError(f"{feature_mode} needs windows of shape {expected_shape}. "
                         f"Rebuild {data_dir} with the same --features option.")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Isolate the feature experiment while using exactly the same hidden layers.
    model = ActionMLP(input_size=int(np.prod(expected_shape)), num_classes=len(labels)).to(device)
    model_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                model_dir / "best_mlp.pth"
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the provided MLP on a feature variant.")
    parser.add_argument("--features", choices=FEATURE_MODES, default="baseline")
    main(parser.parse_args().features)
