# ============================================================
#  Phase 7 — LSTM Real-Time Predictor
#  FIX: normalization, temporal smoothing, confidence gate,
#       partial-body rejection, false-positive prevention
# ============================================================
import torch
import torch.nn as nn
import numpy as np
from collections import deque

from config import (SEQUENCE_LENGTH, SMOOTHING_WINDOW,
                    FALL_CONF_THRESHOLD, MODEL_PATH)


# ── LSTM Model definition (MUST match train_fall_model.py) ──
class FallLSTM(nn.Module):

    def __init__(self, input_size=99, hidden_size=128, num_layers=2,
                 dropout=0.3):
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
        out = self.fc(self.dropout(h[-1]))
        return out


class FallPredictor:
    """
    Buffers SEQUENCE_LENGTH normalized keypoint frames,
    then runs LSTM. Temporal smoothing via majority vote
    over SMOOTHING_WINDOW predictions prevents false alarms.
    """

    def __init__(self, model_path: str = MODEL_PATH):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")

        self.model = FallLSTM()
        try:
            state = torch.load(model_path, map_location=self.device,
                               weights_only=True)
            self.model.load_state_dict(state)
            self.model.eval()
            self.model.to(self.device)
            self._loaded = True
            print(f"LSTM model loaded from {model_path}")
        except FileNotFoundError:
            print(f"WARNING: Model not found at {model_path}.")
            print("         Run tools/train_fall_model.py first.")
            self._loaded = False
        except Exception as e:
            print(f"WARNING: Model load failed — {e}")
            self._loaded = False

        # Rolling sequence buffer
        self.seq_buffer  = deque(maxlen=SEQUENCE_LENGTH)

        # Prediction history for majority-vote smoothing
        self.pred_history = deque(maxlen=SMOOTHING_WINDOW)

        # Latest confidence score
        self.last_conf = 0.0

    # ─────────────────────────────────────────────────────────
    def update(self, norm_keypoints) -> tuple[bool, float]:
        """
        Parameters
        ----------
        norm_keypoints : (99,) normalized array  OR  None

        Returns
        -------
        (fall_confirmed: bool, confidence: float)
        """
        if not self._loaded:
            return False, 0.0

        # Reject invalid frames — do not add to buffer
        if norm_keypoints is None:
            return False, self.last_conf

        self.seq_buffer.append(norm_keypoints)

        # Need a full sequence before predicting
        if len(self.seq_buffer) < SEQUENCE_LENGTH:
            return False, 0.0

        # ── LSTM inference ────────────────────────────────────
        seq   = np.array(self.seq_buffer, dtype=np.float32)  # (30, 99)
        x     = torch.tensor(seq).unsqueeze(0).to(self.device)  # (1,30,99)

        with torch.no_grad():
            logits = self.model(x)                          # (1, 2)
            probs  = torch.softmax(logits, dim=1)
            fall_prob  = float(probs[0, 1])
            fall_raw   = fall_prob >= FALL_CONF_THRESHOLD

        self.last_conf = fall_prob

        # ── Temporal smoothing (majority vote) ────────────────
        self.pred_history.append(int(fall_raw))
        fall_votes = sum(self.pred_history)
        majority   = len(self.pred_history) // 2

        fall_confirmed = fall_votes > majority

        return fall_confirmed, fall_prob

    @property
    def is_ready(self) -> bool:
        return self._loaded

    def reset(self):
        self.seq_buffer.clear()
        self.pred_history.clear()
        self.last_conf = 0.0
