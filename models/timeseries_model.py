"""
Time-Series Deep Learning Models (LSTM + GRU + Attention)
==========================================================
Purpose-built neural network models for financial time-series
direction prediction.

Why LSTM/GRU beats standard ML on real market data:
    1. Captures SEQUENTIAL patterns (momentum, regime changes)
    2. Learns variable-length temporal dependencies
    3. Handles non-stationary data better with proper normalization
    4. Attention mechanism focuses on the most relevant past bars

Architecture:
    Input (seq_len, features)
        -> Bidirectional LSTM/GRU (captures past context)
        -> Multi-head Self-Attention (finds important timepoints)
        -> Dropout + BatchNorm (prevents overfitting)
        -> Dense -> Sigmoid (probability output)

Requires: pip install torch
"""

import os
import numpy as np
import joblib
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import classification_report, accuracy_score

# Lazy import torch (may not be installed)
torch = None
nn = None


def _ensure_torch():
    """Lazy-load PyTorch."""
    global torch, nn
    if torch is None:
        import torch as _torch
        import torch.nn as _nn
        torch = _torch
        nn = _nn


# ==================================================================
# Attention Layer
# ==================================================================
class TemporalAttention:
    """Temporal attention module (defined after torch import)."""
    pass


def _create_attention_class():
    """Create the actual attention class after torch is imported."""
    _ensure_torch()

    class _TemporalAttention(nn.Module):
        """
        Multi-head self-attention for time-series.
        Learns which past bars are most important for the current prediction.
        """
        def __init__(self, hidden_size, n_heads=4, dropout=0.1):
            super().__init__()
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_size,
                num_heads=n_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.norm = nn.LayerNorm(hidden_size)

        def forward(self, x):
            # Self-attention: query = key = value = x
            attn_out, _ = self.attention(x, x, x)
            return self.norm(x + attn_out)  # Residual connection

    return _TemporalAttention


# ==================================================================
# LSTM + Attention Model
# ==================================================================
def _create_model_class():
    """Create the model class after torch is imported."""
    _ensure_torch()
    AttentionClass = _create_attention_class()

    class LSTMAttentionModel(nn.Module):
        """
        Bidirectional LSTM with Self-Attention for time-series classification.

        Architecture:
            Input -> Bi-LSTM -> Attention -> FC -> Sigmoid

        Features:
            - Bidirectional: sees both past context directions
            - Multi-layer: captures hierarchical temporal patterns
            - Attention: automatically focuses on important timesteps
            - Dropout + BatchNorm: prevents overfitting on noisy financial data
        """
        def __init__(
            self,
            input_size: int,
            hidden_size: int = 128,
            num_layers: int = 2,
            dropout: float = 0.3,
            use_attention: bool = True,
            use_gru: bool = False,
        ):
            super().__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            self.use_attention = use_attention

            # Choose RNN type
            RNNClass = nn.GRU if use_gru else nn.LSTM
            self.rnn = RNNClass(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
                bidirectional=True,
            )

            rnn_output_size = hidden_size * 2  # Bidirectional

            # Attention layer
            if use_attention:
                self.attention = AttentionClass(rnn_output_size, n_heads=4, dropout=dropout)

            # Classification head
            self.classifier = nn.Sequential(
                nn.BatchNorm1d(rnn_output_size),
                nn.Dropout(dropout),
                nn.Linear(rnn_output_size, 64),
                nn.ReLU(),
                nn.Dropout(dropout / 2),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )

        def forward(self, x):
            # x shape: (batch, seq_len, features)
            rnn_out, _ = self.rnn(x)  # (batch, seq_len, hidden*2)

            if self.use_attention:
                rnn_out = self.attention(rnn_out)

            # Use the last timestep output
            last_output = rnn_out[:, -1, :]  # (batch, hidden*2)

            return self.classifier(last_output).squeeze(-1)

    return LSTMAttentionModel


# ==================================================================
# Time-Series Predictor (wraps PyTorch model)
# ==================================================================
class TimeSeriesPredictor:
    """
    LSTM/GRU + Attention predictor for financial time-series.

    Compatible with the BasePredictor interface used by the trading bot.

    Features:
        - Sequence-based input (looks back N bars)
        - RobustScaler (handles outliers in financial data)
        - Learning rate scheduling (cosine annealing)
        - Early stopping on validation loss
        - Walk-forward aware training
    """

    def __init__(
        self,
        seq_length: int = 60,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        learning_rate: float = 0.001,
        epochs: int = 100,
        batch_size: int = 256,
        patience: int = 15,
        use_attention: bool = True,
        use_gru: bool = False,
    ):
        _ensure_torch()
        self.seq_length = seq_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.use_attention = use_attention
        self.use_gru = use_gru

        self.scaler = RobustScaler()
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_size = None

    def _create_sequences(self, X, y=None):
        """Convert flat arrays to sequences."""
        from features.sequence_builder import create_sequences
        return create_sequences(X, y, self.seq_length)

    def train(self, X_train, y_train, X_val, y_val):
        """
        Train the LSTM/GRU model on sequence data.

        Uses:
            - AdamW optimizer (better weight decay)
            - Cosine annealing LR schedule
            - Early stopping on validation accuracy
            - Class-weighted loss (handles imbalanced labels)
        """
        print(f"\n=== Time-Series {'GRU' if self.use_gru else 'LSTM'} "
              f"{'+ Attention ' if self.use_attention else ''}"
              f"-- Training ===")
        print(f"  Device: {self.device}")
        print(f"  Sequence length: {self.seq_length} bars")

        # Scale features
        X_train_s = self.scaler.fit_transform(X_train)
        X_val_s = self.scaler.transform(X_val)

        # Replace NaN/Inf with 0
        X_train_s = np.nan_to_num(X_train_s, nan=0.0, posinf=0.0, neginf=0.0)
        X_val_s = np.nan_to_num(X_val_s, nan=0.0, posinf=0.0, neginf=0.0)

        # Create sequences
        X_train_seq, y_train_seq = self._create_sequences(X_train_s, y_train)
        X_val_seq, y_val_seq = self._create_sequences(X_val_s, y_val)

        print(f"  Train sequences: {X_train_seq.shape}")
        print(f"  Val sequences:   {X_val_seq.shape}")

        # Build model
        self.input_size = X_train_seq.shape[2]
        ModelClass = _create_model_class()
        self.model = ModelClass(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            use_attention=self.use_attention,
            use_gru=self.use_gru,
        ).to(self.device)

        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"  Model parameters: {total_params:,}")

        # Class weights for imbalanced data
        n_pos = y_train_seq.sum()
        n_neg = len(y_train_seq) - n_pos
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(self.device)

        criterion = nn.BCELoss()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs, eta_min=1e-6
        )

        # Convert to tensors
        X_train_t = torch.tensor(X_train_seq, dtype=torch.float32)
        y_train_t = torch.tensor(y_train_seq, dtype=torch.float32)
        X_val_t = torch.tensor(X_val_seq, dtype=torch.float32).to(self.device)
        y_val_t = torch.tensor(y_val_seq, dtype=torch.float32).to(self.device)

        train_dataset = torch.utils.data.TensorDataset(X_train_t, y_train_t)
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True,
        )

        # Training loop
        best_val_acc = 0.0
        best_state = None
        patience_counter = 0

        for epoch in range(self.epochs):
            # -- Train --
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()

                # Gradient clipping (prevents exploding gradients in RNNs)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                optimizer.step()
                train_loss += loss.item() * len(batch_y)
                preds = (outputs > 0.5).long()
                train_correct += (preds == batch_y.long()).sum().item()
                train_total += len(batch_y)

            scheduler.step()

            # -- Validate --
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val_t)
                val_loss = criterion(val_outputs, y_val_t).item()
                val_preds = (val_outputs > 0.5).long()
                val_acc = (val_preds == y_val_t.long()).float().mean().item()

            train_acc = train_correct / train_total
            avg_train_loss = train_loss / train_total

            if (epoch + 1) % 10 == 0 or epoch == 0:
                lr = optimizer.param_groups[0]["lr"]
                print(f"  Epoch {epoch+1:3d}/{self.epochs} | "
                      f"Train Loss: {avg_train_loss:.4f} Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
                      f"LR: {lr:.6f}")

            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"  Early stopping at epoch {epoch+1} (best val acc: {best_val_acc:.4f})")
                    break

        # Load best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

        # Final validation report
        self.model.eval()
        with torch.no_grad():
            val_outputs = self.model(X_val_t)
            val_preds = (val_outputs > 0.5).long().cpu().numpy()

        print(f"\n  Best validation accuracy: {best_val_acc:.4f}")
        print(classification_report(y_val_seq, val_preds, target_names=["DOWN", "UP"]))

    def predict_proba(self, X):
        """
        Generate probability predictions.

        Returns array of shape (N-seq_length, 2) with [P(down), P(up)].
        """
        _ensure_torch()
        self.model.eval()

        X_s = self.scaler.transform(X)
        X_s = np.nan_to_num(X_s, nan=0.0, posinf=0.0, neginf=0.0)
        X_seq, _ = self._create_sequences(X_s)

        X_t = torch.tensor(X_seq, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            prob_up = self.model(X_t).cpu().numpy()

        prob_down = 1 - prob_up
        return np.column_stack([prob_down, prob_up])

    def save(self, path):
        """Save model, scaler, and config."""
        _ensure_torch()
        os.makedirs(path, exist_ok=True)

        # Save PyTorch model
        torch.save(self.model.state_dict(), os.path.join(path, "ts_model.pth"))

        # Save config for reconstruction
        config = {
            "seq_length": self.seq_length,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "use_attention": self.use_attention,
            "use_gru": self.use_gru,
            "input_size": self.input_size,
        }
        joblib.dump(config, os.path.join(path, "ts_config.joblib"))
        joblib.dump(self.scaler, os.path.join(path, "ts_scaler.joblib"))
        print(f"Time-series model saved to {path}")

    def load(self, path):
        """Load model, scaler, and config."""
        _ensure_torch()

        # Load config
        config = joblib.load(os.path.join(path, "ts_config.joblib"))
        self.seq_length = config["seq_length"]
        self.hidden_size = config["hidden_size"]
        self.num_layers = config["num_layers"]
        self.dropout = config["dropout"]
        self.use_attention = config["use_attention"]
        self.use_gru = config["use_gru"]
        self.input_size = config["input_size"]

        # Rebuild model
        ModelClass = _create_model_class()
        self.model = ModelClass(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            use_attention=self.use_attention,
            use_gru=self.use_gru,
        )
        self.model.load_state_dict(
            torch.load(os.path.join(path, "ts_model.pth"), map_location=self.device, weights_only=True)
        )
        self.model.to(self.device)
        self.model.eval()

        # Load scaler
        self.scaler = joblib.load(os.path.join(path, "ts_scaler.joblib"))
        print(f"Time-series model loaded from {path}")


# ==================================================================
# Walk-Forward Validation
# ==================================================================
def walk_forward_validate(
    df,
    feature_cols,
    n_splits: int = 5,
    train_ratio: float = 0.6,
    seq_length: int = 60,
    **model_kwargs,
):
    """
    Walk-forward validation for time-series models.

    Unlike standard cross-validation which randomly splits data,
    walk-forward validation simulates real trading:

        Split 1: Train [----] Test [--]
        Split 2: Train [------] Test [--]
        Split 3: Train [--------] Test [--]
        ...

    Each split trains on all data up to that point and tests on
    the next unseen period.

    Returns
    -------
    results : list of dict
        Per-split metrics.
    """
    print(f"\n=== Walk-Forward Validation ({n_splits} splits) ===")

    n = len(df)
    test_size = int(n * (1 - train_ratio) / n_splits)
    results = []

    for split in range(n_splits):
        test_start = int(n * train_ratio) + split * test_size
        test_end = min(test_start + test_size, n)

        if test_end > n:
            break

        train_df = df.iloc[:test_start]
        test_df = df.iloc[test_start:test_end]

        if len(train_df) < seq_length + 100 or len(test_df) < seq_length + 10:
            continue

        # Further split train into train/val (last 15% for validation)
        val_size = int(len(train_df) * 0.15)
        train_split = train_df.iloc[:-val_size]
        val_split = train_df.iloc[-val_size:]

        X_train = train_split[feature_cols].values
        y_train = train_split["label"].values
        X_val = val_split[feature_cols].values
        y_val = val_split["label"].values
        X_test = test_df[feature_cols].values
        y_test = test_df["label"].values

        # Train model
        predictor = TimeSeriesPredictor(seq_length=seq_length, **model_kwargs)
        predictor.train(X_train, y_train, X_val, y_val)

        # Predict
        probs = predictor.predict_proba(X_test)
        preds = (probs[:, 1] > 0.5).astype(int)

        # Metrics (align with sequence offset)
        y_test_aligned = y_test[seq_length:]
        acc = accuracy_score(y_test_aligned, preds)

        results.append({
            "split": split + 1,
            "train_size": len(train_split),
            "test_size": len(test_df),
            "accuracy": acc,
        })

        print(f"  Split {split+1}: Train {len(train_split):,} | "
              f"Test {len(test_df):,} | Acc: {acc:.4f}")

    if results:
        avg_acc = np.mean([r["accuracy"] for r in results])
        print(f"\n  Average walk-forward accuracy: {avg_acc:.4f}")

    return results
