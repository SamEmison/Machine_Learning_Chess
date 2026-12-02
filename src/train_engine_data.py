
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import ChessModel


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "checkpoints" / "chess_model.pt"

EPOCHS = 20
BATCH_SIZE = 256
LEARNING_RATE = 0.001
VALIDATION_FRACTION = 0.10


def load_training_data():
    files = sorted(DATA_DIR.glob("training_batch_*.npz"))

    if not files:
        raise FileNotFoundError(
            "No training batches found. Run generate_data.py first."
        )

    positions = []
    targets = []

    for path in files:
        with np.load(path) as data:
            positions.append(data["positions"])
            targets.append(data["targets"])

        print(f"Loaded {path.name}")

    x = np.concatenate(positions, axis=0)
    y = np.concatenate(targets, axis=0)

    if len(x) < 2:
        raise ValueError("Not enough training positions.")

    return (
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32).unsqueeze(1),
    )


def train_model():
    torch.manual_seed(42)

    x, y = load_training_data()

    print(f"\nTotal positions: {len(x)}")

    # Randomize and reserve some positions for validation.
    indices = torch.randperm(len(x))
    validation_count = max(
        1,
        int(len(x) * VALIDATION_FRACTION),
    )

    validation_indices = indices[:validation_count]
    training_indices = indices[validation_count:]

    x_train = x[training_indices]
    y_train = y[training_indices]
    x_val = x[validation_indices]
    y_val = y[validation_indices]

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = ChessModel()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )
    loss_function = nn.MSELoss()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        seen = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()

            predictions = model(batch_x)
            loss = loss_function(predictions, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_x)
            seen += len(batch_x)

        model.eval()

        with torch.no_grad():
            val_predictions = model(x_val)
            val_loss = loss_function(
                val_predictions,
                y_val,
            ).item()

        print(
            f"Epoch {epoch + 1}/{EPOCHS} - "
            f"Training Loss: {total_loss / seen:.4f} - "
            f"Validation Loss: {val_loss:.4f}"
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Training positions: {len(x_train)}")
    print(f"Validation positions: {len(x_val)}")


if __name__ == "__main__":
    train_model()
