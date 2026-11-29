import numpy as np
import torch
import torch.nn as nn


class LightweightHeadPoseCNN(nn.Module):
    """
    Lightweight 1D CNN operating over a 15-frame temporal window of
    [pitch, yaw, roll, ear, mar, nose_y_offset] features.
    Outputs logits for 3 classes:
      0: Looking at Screen (Focused)
      1: Distracted (Looking Left/Right/Up)
      2: Nodding Off (Head Drop / Fatigue)
    """
    def __init__(self, in_features: int = 6, num_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels=in_features, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.classifier = nn.Linear(32, num_classes)
        self._calibrate_synthetic_weights()

    def _calibrate_synthetic_weights(self):
        """
        Pre-trains the tiny CNN in <0.2s on synthetic biomechanical head-pose trajectories
        so it works immediately out-of-the-box without external weight files.
        """
        torch.manual_seed(42)
        X, y = [], []
        # Class 0: Focused (pitch in [-12, 12], yaw in [-15, 15], ear > 0.24)
        for _ in range(120):
            seq = np.column_stack([
                np.random.uniform(-10, 10, 15),
                np.random.uniform(-12, 12, 15),
                np.random.uniform(-10, 10, 15),
                np.random.uniform(0.25, 0.34, 15),
                np.random.uniform(0.15, 0.40, 15),
                np.random.uniform(0.42, 0.55, 15),
            ])
            X.append(seq.T)
            y.append(0)

        # Class 1: Distracted (|yaw| > 22 or pitch < -18)
        for _ in range(120):
            yaw_sign = np.random.choice([-1, 1])
            seq = np.column_stack([
                np.random.uniform(-15, 15, 15),
                yaw_sign * np.random.uniform(24, 48, 15),
                np.random.uniform(-20, 20, 15),
                np.random.uniform(0.23, 0.33, 15),
                np.random.uniform(0.15, 0.45, 15),
                np.random.uniform(0.40, 0.58, 15),
            ])
            X.append(seq.T)
            y.append(1)

        # Class 2: Nodding Off (pitch > 18 downward drop or low EAR + head tilt)
        for _ in range(120):
            seq = np.column_stack([
                np.random.uniform(19, 42, 15),
                np.random.uniform(-15, 15, 15),
                np.random.uniform(-25, 25, 15),
                np.random.uniform(0.12, 0.22, 15),
                np.random.uniform(0.20, 0.70, 15),
                np.random.uniform(0.58, 0.78, 15),
            ])
            X.append(seq.T)
            y.append(2)

        X_tensor = torch.tensor(np.array(X), dtype=torch.float32)
        y_tensor = torch.tensor(np.array(y), dtype=torch.long)

        optimizer = torch.optim.Adam(self.parameters(), lr=0.02)
        criterion = nn.CrossEntropyLoss()
        self.train()
        for _ in range(35):
            optimizer.zero_grad()
            out = self(X_tensor)
            loss = criterion(out, y_tensor)
            loss.backward()
            optimizer.step()
        self.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, features, seq_len)
        h = self.features(x).squeeze(-1)
        return self.classifier(h)

    @torch.no_grad()
    def predict_state(self, window: np.ndarray) -> tuple[str, float]:
        """
        window shape: (15, 6)
        Returns (state_label, confidence)
        """
        labels = ["Looking at Screen", "Distracted", "Nodding Off"]
        tensor_in = torch.tensor(window.T[None, :, :], dtype=torch.float32)
        probs = torch.softmax(self(tensor_in), dim=-1)[0].numpy()
        idx = int(np.argmax(probs))
        return labels[idx], float(probs[idx])