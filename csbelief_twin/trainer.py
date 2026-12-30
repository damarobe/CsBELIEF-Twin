"""Training loop following the reference protocol (Section VII, Table II).

- Optimizer: AdamW, lr = 3e-4, weight_decay = 1e-4
- Scheduler: linear warmup (10 epochs) + cosine decay
- Gradient clipping: max norm 1.0
- Early stopping: patience 35 epochs, cap 300 epochs
- Fixed seeds: {11, 29, 47, 71, 101}
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def set_global_seed(seed: int) -> None:
    """Fix RNG seeds for reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainHistory:
    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    val_crps: List[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    max_epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(warmup_epochs, 1))
        progress = float(epoch - warmup_epochs) / float(max(max_epochs - warmup_epochs, 1))
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _move_batch(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _mask_random_compartment_batch(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Self-supervised compartment masking during training (matches T1 masked-compartment protocol).

    For each (site, step) with >=2 observed compartments, randomly hides all measurements
    of one compartment from `obs_mask` (conditioning) while scoring `obs_eval_mask` on the
    hidden target compartment (and keeping all obs scored when only 1 compartment is present).
    """
    obs_mask = batch["obs_mask"]
    obs_comp = batch["obs_comp"]
    B, T, M = obs_mask.shape
    if M <= 1:
        return batch
    new_cond = obs_mask.clone()
    new_eval = obs_mask.clone()
    for b in range(B):
        for t in range(T):
            present = obs_mask[b, t] > 0.5
            if int(present.sum().item()) <= 1:
                continue
            comps = torch.unique(obs_comp[b, t][present])
            if len(comps) <= 1:
                continue
            chosen = comps[torch.randint(0, len(comps), (1,), device=comps.device).item()]
            is_chosen = (obs_comp[b, t] == chosen) & present
            new_cond[b, t] = torch.where(is_chosen, torch.zeros_like(new_cond[b, t]), new_cond[b, t])
            # Evaluate on both masked target (primary) and conditioning obs so all supports calibrate
            new_eval[b, t] = torch.where(is_chosen, torch.ones_like(new_eval[b, t]), 0.25 * new_eval[b, t])
    b_out = dict(batch)
    b_out["obs_mask"] = new_cond
    b_out["obs_eval_mask"] = new_eval
    return b_out


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 10,
    max_epochs: int = 300,
    early_stopping_patience: int = 35,
    grad_clip_norm: float = 1.0,
    seed: int = 11,
    device: Optional[torch.device] = None,
    train_num_samples: int = 32,
    val_num_samples: int = 128,
    verbose: bool = False,
    dynamic_masking: bool = True,
) -> Tuple[nn.Module, TrainHistory]:
    """Train CsBELIEF-Twin or any PyTorch baseline sharing `.forward(batch)` and `.compute_loss(batch, out)`."""
    set_global_seed(seed)
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = _build_warmup_cosine_scheduler(optimizer, warmup_epochs, max_epochs)

    history = TrainHistory()
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0

    for epoch in range(max_epochs):
        model.train()
        train_loss_sum = 0.0
        n_train_batches = 0

        for batch in train_loader:
            batch = _move_batch(batch, dev)
            if dynamic_masking:
                batch = _mask_random_compartment_batch(batch)
            optimizer.zero_grad(set_to_none=True)

            # Support both CsBELIEFTwin (accepts num_samples) and simpler baselines
            if hasattr(model, "bp"):
                out = model(batch, num_samples=train_num_samples)
            else:
                out = model(batch)
            loss_dict = model.compute_loss(batch, out)
            loss = loss_dict["loss"]
            if torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            train_loss_sum += float(loss.item())
            n_train_batches += 1

        scheduler.step()
        avg_train = train_loss_sum / max(n_train_batches, 1)
        history.train_losses.append(avg_train)

        if val_loader is not None:
            model.eval()
            val_loss_sum = 0.0
            val_crps_sum = 0.0
            n_val = 0
            with torch.no_grad():
                for batch in val_loader:
                    batch = _move_batch(batch, dev)
                    if hasattr(model, "bp"):
                        out = model(batch, num_samples=val_num_samples)
                    else:
                        out = model(batch)
                    loss_dict = model.compute_loss(batch, out)
                    val_loss_sum += float(loss_dict["loss"].item())
                    val_crps_sum += float(loss_dict.get("loss_cal", loss_dict["loss"]).item())
                    n_val += 1

            avg_val = val_loss_sum / max(n_val, 1)
            avg_crps = val_crps_sum / max(n_val, 1)
            history.val_losses.append(avg_val)
            history.val_crps.append(avg_crps)

            if avg_val < history.best_val_loss - 1e-5:
                history.best_val_loss = avg_val
                history.best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    break
        else:
            if avg_train < history.best_val_loss:
                history.best_val_loss = avg_train
                history.best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

        if verbose and ((epoch + 1) % 10 == 0 or epoch == 0):
            val_str = f" | val={history.val_losses[-1]:.4f}" if history.val_losses else ""
            print(f"[Epoch {epoch + 1:03d}/{max_epochs}] train={avg_train:.4f}{val_str}")

    model.load_state_dict(best_state)
    return model, history
