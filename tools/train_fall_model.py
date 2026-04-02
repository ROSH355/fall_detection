# ============================================================
#  Phase 6 — LSTM Fall Detection Training
#  FIX: balanced sampling, stronger model, same normalization
#       as generate_sequences.py and predictor.py
# ============================================================
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
import os
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── Hyper-parameters ─────────────────────────────────────────
DATA_PATH   = "dataset"           # output of generate_sequences.py
SAVE_PATH   = "models/fall_lstm.pt"
SEQUENCE_LEN = 30
INPUT_SIZE   = 99                 # 33 landmarks × 3 (x, y, visibility)
HIDDEN_SIZE  = 128
NUM_LAYERS   = 2
DROPOUT      = 0.3
BATCH_SIZE   = 32
EPOCHS       = 30
LR           = 0.001
WEIGHT_DECAY = 1e-4

LABEL_MAP = {"normal": 0, "fall": 1}


# ── Dataset ──────────────────────────────────────────────────
class FallDataset(Dataset):

    def __init__(self, root_dir: str):
        self.samples = []
        self.labels  = []

        for folder, label in LABEL_MAP.items():
            path = Path(root_dir) / folder
            if not path.exists():
                print(f"WARNING: Missing folder: {path}")
                continue
            files = list(path.glob("*.npy"))
            if not files:
                print(f"WARNING: No .npy files in {path}")
                continue
            for f in files:
                self.samples.append(f)
                self.labels.append(label)

        if len(self.samples) == 0:
            raise ValueError(
                "No data found. Run tools/generate_sequences.py first.")

        counts = Counter(self.labels)
        print(f"\nDataset loaded:")
        print(f"  Normal: {counts[0]}  |  Fall: {counts[1]}")
        print(f"  Total : {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq = np.load(self.samples[idx])         # (30, 99)
        seq = torch.tensor(seq, dtype=torch.float32)
        lbl = torch.tensor(self.labels[idx], dtype=torch.long)
        return seq, lbl


# ── Model ─────────────────────────────────────────────────────
class FallLSTM(nn.Module):

    def __init__(self, input_size=INPUT_SIZE,
                 hidden_size=HIDDEN_SIZE,
                 num_layers=NUM_LAYERS,
                 dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, 2)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(self.dropout(h[-1]))


# ── Balanced sampler (fix class imbalance) ──────────────────
def make_sampler(dataset: FallDataset) -> WeightedRandomSampler:
    counts  = Counter(dataset.labels)
    weights = [1.0 / counts[l] for l in dataset.labels]
    return WeightedRandomSampler(weights, num_samples=len(weights),
                                 replacement=True)


# ── Training loop ────────────────────────────────────────────
def train():
    os.makedirs("models", exist_ok=True)

    dataset = FallDataset(DATA_PATH)
    sampler = make_sampler(dataset)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE,
                         sampler=sampler, num_workers=0)

    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")

    model     = FallLSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    best_loss = float("inf")
    print("\nTraining started...\n")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        correct    = 0
        total      = 0

        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out  = model(x)
            loss = criterion(out, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            correct    += (out.argmax(1) == y).sum().item()
            total      += y.size(0)

        scheduler.step()
        acc = correct / total * 100
        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch:>3}/{EPOCHS}  "
              f"Loss: {avg_loss:.4f}  Acc: {acc:.1f}%")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), SAVE_PATH)

    print(f"\nBest model saved to: {SAVE_PATH}")
    print("Training complete.")


if __name__ == "__main__":
    train()
