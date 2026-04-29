#!/usr/bin/env python3
"""
PI-CL (Physics-Informed Continual Learning) Experiment Suite
=============================================================
For: "Physics-Informed Continual Learning for Battery SOH Estimation"
Target: Elsevier Journal of Power Sources

Implements 6 continual learning methods for sequential SOH prediction
across aging stages, with physics constraints (P1-P4) using softplus barriers.

Usage:
    python run_experiments.py

Output:
    experiments/results/aggregated_results.json
    experiments/figures/*.pdf
"""

import os
import sys
import json
import time
import copy
import math
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ============================================================
# Configuration
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
FIGURES_DIR = SCRIPT_DIR / "figures"
DATASET_PATH = SCRIPT_DIR / "data" / "Battery_dataset.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456, 789, 1024]
METHODS = ['fine_tuning', 'ewc', 'si', 'lwf', 'joint', 'picl']
EPOCHS_PER_STAGE = 200
LR = 0.003
HIDDEN_DIM = 64
NUM_LAYERS = 3
BATCH_SIZE = 16  # smaller batches for small stages

# Physics hyperparameters
MU = 0.05            # physics loss weight (gentle)
BETA = 5.0           # softplus sharpness
LAMBDA_D = 1.0       # data importance weight
LAMBDA_P = 5.0       # physics importance weight
EWC_LAMBDA = 400.0   # EWC penalty (needs to be high for small Fisher values)
SI_C = 1.0           # SI surrogate loss coefficient
SI_EPSILON = 1e-3
LWF_ALPHA = 1.0      # LwF distillation weight
REPLAY_BUFFER_SIZE = 50

# SOH stage thresholds
STAGE_THRESHOLDS = [95.0, 90.0, 80.0]

# Sensitivity sweep
SENSITIVITY_RATIOS = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 1. Data Loading & Preprocessing
# ============================================================
def load_dataset(path):
    import csv
    with open(path, 'r') as f:
        rows = list(csv.DictReader(f))
    data = {}
    for row in rows:
        bid = row['battery_id']
        if bid not in data:
            data[bid] = {'features': [], 'soh': [], 'cycle': []}
        data[bid]['features'].append([
            float(row['chI']), float(row['chV']), float(row['chT']),
            float(row['disI']), float(row['disV']), float(row['disT']),
            float(row['BCt']),
        ])
        data[bid]['soh'].append(float(row['SOH']))
        data[bid]['cycle'].append(int(row['cycle']))

    for bid in data:
        data[bid]['features'] = np.array(data[bid]['features'], dtype=np.float32)
        data[bid]['soh'] = np.array(data[bid]['soh'], dtype=np.float32)
        data[bid]['cycle'] = np.array(data[bid]['cycle'], dtype=np.int32)
        max_cycle = data[bid]['cycle'].max()
        cycle_norm = data[bid]['cycle'].astype(np.float32) / max_cycle
        data[bid]['features'] = np.column_stack([data[bid]['features'], cycle_norm])
    return data


def assign_stages(soh_values):
    stages = np.zeros(len(soh_values), dtype=np.int32)
    for i, soh in enumerate(soh_values):
        if soh >= STAGE_THRESHOLDS[0]:
            stages[i] = 0
        elif soh >= STAGE_THRESHOLDS[1]:
            stages[i] = 1
        elif soh >= STAGE_THRESHOLDS[2]:
            stages[i] = 2
        else:
            stages[i] = 3
    return stages


def prepare_data(data):
    """Prepare data splits. Scaler fit on ALL B5 data (not just stage 1)."""
    scaler = StandardScaler()
    scaler.fit(data['B5']['features'])  # fit on all B5

    splits = {}
    for bid, role in [('B5', 'train'), ('B6', 'val'), ('B7', 'test')]:
        features_scaled = scaler.transform(data[bid]['features']).astype(np.float32)
        soh_norm = data[bid]['soh'] / 100.0
        stages = assign_stages(data[bid]['soh'])
        splits[role] = {
            'features': features_scaled,
            'features_raw': data[bid]['features'].copy(),
            'soh': soh_norm.astype(np.float32),
            'stages': stages,
            'cycles': data[bid]['cycle'],
            'soh_raw': data[bid]['soh'],
        }
    return splits, scaler


def get_stage_data(split_data, stage_id):
    mask = split_data['stages'] == stage_id
    if mask.sum() == 0:
        return None
    return {
        'features': split_data['features'][mask],
        'features_raw': split_data['features_raw'][mask],
        'soh': split_data['soh'][mask],
        'cycles': split_data['cycles'][mask],
        'soh_raw': split_data['soh_raw'][mask],
    }


def to_tensors(stage_data):
    x = torch.tensor(stage_data['features'], dtype=torch.float32)
    y = torch.tensor(stage_data['soh'], dtype=torch.float32).unsqueeze(1)
    x_raw = torch.tensor(stage_data['features_raw'], dtype=torch.float32)
    return x, y, x_raw


# ============================================================
# 2. PINN Model (no Sigmoid -- free output for regression)
# ============================================================
class SOH_PINN(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 1))
        # No sigmoid: free regression output
        self.network = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.network:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.constant_(m.bias, 0.0)
        # Initialize last layer to predict ~0.7 (mid SOH)
        last_linear = [m for m in self.network if isinstance(m, nn.Linear)][-1]
        nn.init.constant_(last_linear.bias, 0.7)
        nn.init.normal_(last_linear.weight, 0, 0.01)

    def forward(self, x):
        return self.network(x)


# ============================================================
# 3. Physics Constraints (P1-P4)
# ============================================================
def physics_loss(model, x, y_pred, x_raw=None, beta=BETA, mu=MU):
    """Physics-informed loss using raw features and model predictions."""
    softplus = nn.Softplus(beta=beta)
    feat = x_raw if x_raw is not None else x

    bct = feat[:, 6]
    cycle_norm = feat[:, 7]
    y_flat = y_pred.view(-1)  # safe for single-sample batches

    # P1: SOH should correlate with battery capacity (BCt)
    bct_soh = bct / 2.0  # nominal capacity ~2 Ah
    p1 = softplus(torch.abs(y_flat - bct_soh) - 0.08).mean()

    # P2: Monotonic degradation -- SOH should not increase with cycle
    if len(y_flat) > 1:
        sort_idx = torch.argsort(cycle_norm)
        y_sorted = y_flat[sort_idx]
        c_sorted = cycle_norm[sort_idx]
        delta_soh = y_sorted[1:] - y_sorted[:-1]
        delta_c = c_sorted[1:] - c_sorted[:-1]
        mask = delta_c > 1e-4
        if mask.sum() > 0:
            p2 = softplus(delta_soh[mask] - 0.003).mean()
        else:
            p2 = torch.tensor(0.0)
    else:
        p2 = torch.tensor(0.0)

    # P3: SOH bounded in [0, 1]
    p3 = (softplus(-y_flat) + softplus(y_flat - 1.0)).mean()

    # P4: SOH should decrease roughly with sqrt(cycle)
    if len(y_flat) > 3:
        csqrt = torch.sqrt(cycle_norm + 1e-6)
        # correlation between SOH and (1 - sqrt(n)) should be positive
        trend = 1.0 - csqrt
        tc = trend - trend.mean()
        yc = y_flat - y_flat.mean()
        if tc.norm() > 1e-6 and yc.norm() > 1e-6:
            corr = (tc * yc).sum() / (tc.norm() * yc.norm())
            p4 = softplus(-corr + 0.3)  # encourage corr > 0.3
        else:
            p4 = torch.tensor(0.0)
    else:
        p4 = torch.tensor(0.0)

    total = mu * (p1 + p2 + p3 + p4)
    return total, {'P1': p1.item(), 'P2': p2.item(),
                   'P3': p3.item(), 'P4': p4.item()}


def compute_physics_violations(model, x, x_raw):
    """
    PVR: fraction of consecutive-cycle pairs where the model violates
    monotonicity, plus fraction of points where SOH-BCt consistency fails.
    """
    model.eval()
    with torch.no_grad():
        y_pred = model(x).squeeze().numpy()
    bct = x_raw[:, 6].numpy()
    cycle_norm = x_raw[:, 7].numpy()

    sort_idx = np.argsort(cycle_norm)
    y_s = y_pred[sort_idx]
    c_s = cycle_norm[sort_idx]
    bct_s = bct[sort_idx]

    checks = 0
    violations = 0

    # Monotonicity violations
    for i in range(len(y_s) - 1):
        if c_s[i+1] > c_s[i] + 1e-4:
            checks += 1
            if y_s[i+1] > y_s[i] + 0.005:  # SOH increased by >0.5%
                violations += 1

    # BCt-SOH consistency
    bct_soh = np.clip(bct / 2.0, 0, 1)
    for i in range(len(y_pred)):
        checks += 1
        if abs(y_pred[i] - bct_soh[i]) > 0.15:
            violations += 1

    # Bounds violations
    for i in range(len(y_pred)):
        checks += 1
        if y_pred[i] < 0.0 or y_pred[i] > 1.05:
            violations += 1

    return violations / max(checks, 1)


# ============================================================
# 4. Continual Learning Methods
# ============================================================

class FineTuning:
    def __init__(self, model):
        self.model = model

    def penalty(self):
        return torch.tensor(0.0)

    def after_stage(self, model, stage_data, stage_id):
        pass


class EWC:
    def __init__(self, model, lambda_ewc=EWC_LAMBDA):
        self.model = model
        self.lambda_ewc = lambda_ewc
        self.fisher = {}
        self.anchor = {}
        self.initialized = False

    def compute_fisher(self, model, x, y):
        fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()
                  if p.requires_grad}
        model.eval()
        for i in range(len(x)):
            model.zero_grad()
            y_pred = model(x[i:i+1])
            loss = nn.MSELoss()(y_pred, y[i:i+1])
            loss.backward()
            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.data ** 2
        for n in fisher:
            fisher[n] /= len(x)
        return fisher

    def after_stage(self, model, stage_data, stage_id):
        x, y, _ = to_tensors(stage_data)
        new_fisher = self.compute_fisher(model, x, y)
        if self.initialized:
            for n in self.fisher:
                self.fisher[n] = 0.5 * self.fisher[n] + 0.5 * new_fisher[n]
        else:
            self.fisher = new_fisher
            self.initialized = True
        self.anchor = {n: p.data.clone() for n, p in model.named_parameters()
                       if p.requires_grad}

    def penalty(self):
        if not self.initialized:
            return torch.tensor(0.0)
        loss = torch.tensor(0.0)
        for n, p in self.model.named_parameters():
            if n in self.fisher and p.requires_grad:
                loss = loss + (self.fisher[n] * (p - self.anchor[n]) ** 2).sum()
        return self.lambda_ewc * loss


class SI:
    def __init__(self, model, c=SI_C, epsilon=SI_EPSILON):
        self.model = model
        self.c = c
        self.epsilon = epsilon
        self.omega = {}
        self.anchor = {}
        self.running_sum = {}
        self.prev_params = {}
        self.initialized = False
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.running_sum[n] = torch.zeros_like(p)
                self.prev_params[n] = p.data.clone()

    def update_running_sum(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad and p.grad is not None:
                delta = p.data - self.prev_params[n]
                self.running_sum[n] += (-p.grad.data * delta)
                self.prev_params[n] = p.data.clone()

    def after_stage(self, model, stage_data, stage_id):
        new_omega = {}
        for n, p in model.named_parameters():
            if p.requires_grad:
                if self.initialized:
                    delta = p.data - self.anchor[n]
                else:
                    delta = torch.ones_like(p)
                new_omega[n] = torch.clamp(
                    self.running_sum[n] / (delta ** 2 + self.epsilon), min=0.0)
                self.running_sum[n] = torch.zeros_like(p)
        if self.initialized:
            for n in self.omega:
                self.omega[n] = 0.5 * self.omega[n] + 0.5 * new_omega[n]
        else:
            self.omega = new_omega
            self.initialized = True
        self.anchor = {n: p.data.clone() for n, p in model.named_parameters()
                       if p.requires_grad}
        self.prev_params = {n: p.data.clone() for n, p in model.named_parameters()
                            if p.requires_grad}

    def penalty(self):
        if not self.initialized:
            return torch.tensor(0.0)
        loss = torch.tensor(0.0)
        for n, p in self.model.named_parameters():
            if n in self.omega and p.requires_grad:
                loss = loss + (self.omega[n] * (p - self.anchor[n]) ** 2).sum()
        return self.c * loss


class LwF:
    def __init__(self, model, alpha=LWF_ALPHA):
        self.alpha = alpha
        self.old_model = None
        self.initialized = False

    def after_stage(self, model, stage_data, stage_id):
        self.old_model = copy.deepcopy(model)
        self.old_model.eval()
        self.initialized = True

    def distillation_loss(self, model, x):
        if not self.initialized:
            return torch.tensor(0.0)
        with torch.no_grad():
            old_out = self.old_model(x)
        return self.alpha * nn.MSELoss()(model(x), old_out)

    def penalty(self):
        return torch.tensor(0.0)


class PICL:
    """PI-CL: dual importance matrices + experience replay."""

    def __init__(self, model, lambda_d=LAMBDA_D, lambda_p=LAMBDA_P,
                 mu=MU, beta=BETA, buffer_size=REPLAY_BUFFER_SIZE):
        self.model = model
        self.lambda_d = lambda_d
        self.lambda_p = lambda_p
        self.mu = mu
        self.beta = beta
        self.buffer_size = buffer_size
        self.F_data = {}
        self.F_phys = {}
        self.anchor = {}
        self.replay_x = []
        self.replay_y = []
        self.replay_xr = []
        self.initialized = False

    def _compute_fisher(self, model, x, y, loss_fn):
        F = {n: torch.zeros_like(p) for n, p in model.named_parameters()
             if p.requires_grad}
        model.eval()
        for i in range(len(x)):
            model.zero_grad()
            out = model(x[i:i+1])
            loss = loss_fn(out, y[i:i+1] if y is not None else None)
            if loss.requires_grad:
                loss.backward()
                for n, p in model.named_parameters():
                    if p.requires_grad and p.grad is not None:
                        F[n] += p.grad.data ** 2
        for n in F:
            F[n] /= max(len(x), 1)
        return F

    def after_stage(self, model, stage_data, stage_id):
        x, y, x_raw = to_tensors(stage_data)

        # Data Fisher
        def data_loss(out, target):
            return nn.MSELoss()(out, target)
        new_Fd = self._compute_fisher(model, x, y, data_loss)

        # Physics Fisher -- compute per-sample gradients from physics
        F_phys = {n: torch.zeros_like(p) for n, p in model.named_parameters()
                  if p.requires_grad}
        model.train()
        for i in range(len(x)):
            model.zero_grad()
            out = model(x[i:i+1])
            pl, _ = physics_loss(model, x[i:i+1], out, x_raw=x_raw[i:i+1],
                                 beta=self.beta, mu=self.mu)
            if pl.requires_grad:
                pl.backward()
                for n, p in model.named_parameters():
                    if p.requires_grad and p.grad is not None:
                        F_phys[n] += p.grad.data ** 2
        for n in F_phys:
            F_phys[n] /= max(len(x), 1)

        if self.initialized:
            for n in self.F_data:
                self.F_data[n] = 0.5 * self.F_data[n] + 0.5 * new_Fd[n]
                self.F_phys[n] = 0.5 * self.F_phys[n] + 0.5 * F_phys[n]
        else:
            self.F_data = new_Fd
            self.F_phys = F_phys
            self.initialized = True

        self.anchor = {n: p.data.clone() for n, p in model.named_parameters()
                       if p.requires_grad}

        # Replay buffer
        n_buf = min(self.buffer_size, len(x))
        idx = np.random.choice(len(x), n_buf, replace=False)
        self.replay_x.append(x[idx].clone())
        self.replay_y.append(y[idx].clone())
        self.replay_xr.append(x_raw[idx].clone())

    def get_replay(self):
        if not self.replay_x:
            return None, None, None
        return (torch.cat(self.replay_x), torch.cat(self.replay_y),
                torch.cat(self.replay_xr))

    def penalty(self):
        if not self.initialized:
            return torch.tensor(0.0)
        loss = torch.tensor(0.0)
        for n, p in self.model.named_parameters():
            if n in self.F_data and p.requires_grad:
                d = p - self.anchor[n]
                loss = loss + (self.lambda_d * self.F_data[n] * d**2).sum()
                loss = loss + (self.lambda_p * self.F_phys[n] * d**2).sum()
        return loss


# ============================================================
# 5. Training
# ============================================================

def train_stage(model, method, method_name, stage_data, val_data,
                stage_id, epochs=EPOCHS_PER_STAGE, use_physics=True):
    """Train one stage. Returns best validation loss."""
    x_train, y_train, x_raw_train = to_tensors(stage_data)

    if val_data is not None and len(val_data['features']) >= 2:
        x_val, y_val, _ = to_tensors(val_data)
    else:
        x_val, y_val = x_train, y_train

    # Use all data in each batch for small stages
    bs = min(BATCH_SIZE, len(x_train))
    ds = TensorDataset(x_train, y_train, x_raw_train)
    loader = DataLoader(ds, batch_size=bs, shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                                                      eta_min=LR * 0.01)
    best_val = float('inf')
    best_state = None
    patience = 40
    no_improve = 0

    model.train()
    for epoch in range(epochs):
        for xb, yb, xrb in loader:
            optimizer.zero_grad()
            yp = model(xb)
            loss = nn.MSELoss()(yp, yb)
            if use_physics:
                pl, _ = physics_loss(model, xb, yp, x_raw=xrb)
                loss = loss + pl
            pen = method.penalty()
            loss = loss + pen
            if isinstance(method, LwF):
                loss = loss + method.distillation_loss(model, xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if isinstance(method, SI):
                method.update_running_sum()

        # Replay for PI-CL
        if isinstance(method, PICL):
            rx, ry, rxr = method.get_replay()
            if rx is not None:
                optimizer.zero_grad()
                rp = model(rx)
                rloss = nn.MSELoss()(rp, ry) * 0.5
                if use_physics:
                    rpl, _ = physics_loss(model, rx, rp, x_raw=rxr)
                    rloss = rloss + rpl * 0.5
                rloss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        scheduler.step()

        # Validation
        model.eval()
        with torch.no_grad():
            vl = nn.MSELoss()(model(x_val), y_val).item()
        model.train()

        if vl < best_val:
            best_val = vl
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience and epoch > 60:
            break

    if best_state:
        model.load_state_dict(best_state)
    return best_val


def evaluate_model(model, x, y):
    model.eval()
    with torch.no_grad():
        yp = model(x).squeeze().numpy()
        yt = y.squeeze().numpy()
    yp100 = yp * 100
    yt100 = yt * 100
    rmse = np.sqrt(np.mean((yp100 - yt100) ** 2))
    mae = np.mean(np.abs(yp100 - yt100))
    ss_res = np.sum((yt100 - yp100) ** 2)
    ss_tot = np.sum((yt100 - yt100.mean()) ** 2) + 1e-8
    r2 = 1.0 - ss_res / ss_tot
    return {'rmse': rmse, 'mae': mae, 'r2': r2}


def run_method(method_name, splits, seed, use_physics=True,
               lambda_d=LAMBDA_D, lambda_p=LAMBDA_P, use_replay=True):
    """Run one method across all 4 stages sequentially."""
    set_seed(seed)
    model = SOH_PINN()
    num_stages = 4

    train_stages = [get_stage_data(splits['train'], s) for s in range(num_stages)]
    val_stages = [get_stage_data(splits['val'], s) for s in range(num_stages)]
    test_stages = [get_stage_data(splits['test'], s) for s in range(num_stages)]

    # Build method
    if method_name == 'fine_tuning':
        method = FineTuning(model)
    elif method_name == 'ewc':
        method = EWC(model, lambda_ewc=EWC_LAMBDA)
    elif method_name == 'si':
        method = SI(model, c=SI_C)
    elif method_name == 'lwf':
        method = LwF(model, alpha=LWF_ALPHA)
    elif method_name == 'joint':
        method = None  # handled separately
    elif method_name == 'picl':
        method = PICL(model, lambda_d=lambda_d, lambda_p=lambda_p,
                      buffer_size=REPLAY_BUFFER_SIZE if use_replay else 0)
    else:
        raise ValueError(method_name)

    acc_matrix = np.zeros((num_stages, num_stages))
    stage_metrics = {}
    pvr_per_stage = {}

    if method_name == 'joint':
        # Joint: retrain on accumulated data at each stage
        all_x, all_y, all_xr = [], [], []
        for sid in range(num_stages):
            td = train_stages[sid]
            if td is None or len(td['features']) < 2:
                for s in range(num_stages):
                    acc_matrix[sid][s] = acc_matrix[max(0, sid-1)][s]
                continue

            xt, yt, xrt = to_tensors(td)
            all_x.append(xt); all_y.append(yt); all_xr.append(xrt)
            cx = torch.cat(all_x); cy = torch.cat(all_y); cxr = torch.cat(all_xr)

            # Retrain from scratch
            set_seed(seed)
            model = SOH_PINN()
            vd = val_stages[sid]
            if vd and len(vd['features']) >= 2:
                xv, yv, _ = to_tensors(vd)
            else:
                xv, yv = cx, cy

            ds = TensorDataset(cx, cy, cxr)
            loader = DataLoader(ds, batch_size=min(BATCH_SIZE, len(cx)), shuffle=True)
            opt = optim.Adam(model.parameters(), lr=LR)
            sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_PER_STAGE,
                                                          eta_min=LR*0.01)
            best_vl = float('inf')
            best_st = None
            model.train()
            for ep in range(EPOCHS_PER_STAGE):
                for xb, yb, xrb in loader:
                    opt.zero_grad()
                    yp = model(xb)
                    loss = nn.MSELoss()(yp, yb)
                    if use_physics:
                        pl, _ = physics_loss(model, xb, yp, x_raw=xrb)
                        loss = loss + pl
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                model.eval()
                with torch.no_grad():
                    vl = nn.MSELoss()(model(xv), yv).item()
                if vl < best_vl:
                    best_vl = vl
                    best_st = {k: v.clone() for k, v in model.state_dict().items()}
                model.train()
            if best_st:
                model.load_state_dict(best_st)

            # Evaluate
            for es in range(num_stages):
                ed = test_stages[es]
                if ed and len(ed['features']) >= 2:
                    xe, ye, _ = to_tensors(ed)
                    m = evaluate_model(model, xe, ye)
                    acc_matrix[sid][es] = -m['rmse']
                    if sid == num_stages - 1:
                        stage_metrics[f'stage_{es+1}'] = m

            xt_all = torch.tensor(splits['test']['features'], dtype=torch.float32)
            xr_all = torch.tensor(splits['test']['features_raw'], dtype=torch.float32)
            pvr_per_stage[f'after_stage_{sid+1}'] = compute_physics_violations(
                model, xt_all, xr_all)

    else:
        # Sequential training
        for sid in range(num_stages):
            td = train_stages[sid]
            if td is None or len(td['features']) < 2:
                for s in range(num_stages):
                    acc_matrix[sid][s] = acc_matrix[max(0, sid-1)][s]
                continue

            vd = val_stages[sid]
            train_stage(model, method, method_name, td, vd, sid,
                        use_physics=use_physics)
            method.after_stage(model, td, sid)

            for es in range(num_stages):
                ed = test_stages[es]
                if ed and len(ed['features']) >= 2:
                    xe, ye, _ = to_tensors(ed)
                    m = evaluate_model(model, xe, ye)
                    acc_matrix[sid][es] = -m['rmse']
                    if sid == num_stages - 1:
                        stage_metrics[f'stage_{es+1}'] = m

            xt_all = torch.tensor(splits['test']['features'], dtype=torch.float32)
            xr_all = torch.tensor(splits['test']['features_raw'], dtype=torch.float32)
            pvr_per_stage[f'after_stage_{sid+1}'] = compute_physics_violations(
                model, xt_all, xr_all)

    # Final eval
    xt = torch.tensor(splits['test']['features'], dtype=torch.float32)
    yt = torch.tensor(splits['test']['soh'], dtype=torch.float32).unsqueeze(1)
    xr = torch.tensor(splits['test']['features_raw'], dtype=torch.float32)
    final = evaluate_model(model, xt, yt)
    final_pvr = compute_physics_violations(model, xt, xr)

    K = num_stages
    bwt = sum(acc_matrix[K-1][i] - acc_matrix[i][i]
              for i in range(K-1) if acc_matrix[i][i] != 0)
    bwt_n = sum(1 for i in range(K-1) if acc_matrix[i][i] != 0)
    bwt = bwt / max(bwt_n, 1)

    fwt = sum(acc_matrix[i-1][i] - (-15.0) for i in range(1, K))
    fwt = fwt / max(K-1, 1)

    results = {
        'overall_rmse': final['rmse'],
        'overall_mae': final['mae'],
        'overall_r2': final['r2'],
        'pvr': final_pvr,
        'bwt': bwt,
        'fwt': fwt,
        'per_stage': stage_metrics,
        'pvr_per_stage': pvr_per_stage,
        'acc_matrix': acc_matrix.tolist(),
    }

    extra = {}
    if method_name == 'picl' and isinstance(method, PICL) and method.initialized:
        extra['F_data'] = {n: v.numpy().copy() for n, v in method.F_data.items()}
        extra['F_phys'] = {n: v.numpy().copy() for n, v in method.F_phys.items()}

    return results, model, extra


# ============================================================
# 6. Cross-cell evaluation
# ============================================================
def cross_cell_evaluation(model, splits):
    results = {}
    for role, bat in [('train', 'B5'), ('val', 'B6'), ('test', 'B7')]:
        x = torch.tensor(splits[role]['features'], dtype=torch.float32)
        y = torch.tensor(splits[role]['soh'], dtype=torch.float32).unsqueeze(1)
        xr = torch.tensor(splits[role]['features_raw'], dtype=torch.float32)
        m = evaluate_model(model, x, y)
        m['pvr'] = compute_physics_violations(model, x, xr)
        results[bat] = m
    return results


# ============================================================
# 7. Main
# ============================================================
def run_all_experiments():
    print("=" * 70)
    print("PI-CL Experiment Suite")
    print("=" * 70)

    print("\n[1/6] Loading data...")
    raw_data = load_dataset(DATASET_PATH)
    splits, scaler = prepare_data(raw_data)

    for role, bid in [('train', 'B5'), ('val', 'B6'), ('test', 'B7')]:
        st = splits[role]['stages']
        print(f"  {bid} ({role}):", " ".join(f"S{s+1}={(st==s).sum()}" for s in range(4)))

    # --- Main experiments ---
    print(f"\n[2/6] Main experiments ({len(METHODS)} methods x {len(SEEDS)} seeds)...")
    all_results = defaultdict(lambda: defaultdict(list))
    all_models = {}
    all_extras = {}

    for si, seed in enumerate(SEEDS):
        for method in METHODS:
            print(f"  Seed {seed} ({si+1}/{len(SEEDS)}) {method}...", end=" ", flush=True)
            t0 = time.time()
            res, mdl, ext = run_method(method, splits, seed)
            dt = time.time() - t0
            print(f"RMSE={res['overall_rmse']:.2f}% PVR={res['pvr']:.3f} {dt:.1f}s")

            for k in ['overall_rmse', 'overall_mae', 'overall_r2', 'pvr', 'bwt', 'fwt']:
                all_results[method][k].append(res[k])
            all_results[method]['time'].append(dt)
            for sk, sv in res['per_stage'].items():
                for mk, mv in sv.items():
                    all_results[method][f'{sk}_{mk}'].append(mv)
            for pk, pv in res['pvr_per_stage'].items():
                all_results[method][f'pvr_{pk}'].append(pv)
            all_models[method] = mdl
            if ext:
                all_extras[method] = ext

        # Intermediate save
        _save_intermediate(all_results, seed)

    # --- Ablation ---
    print(f"\n[3/6] Ablation study...")
    ablation_cfgs = {
        'picl_full': {'lambda_d': LAMBDA_D, 'lambda_p': LAMBDA_P, 'use_replay': True},
        'picl_no_replay': {'lambda_d': LAMBDA_D, 'lambda_p': LAMBDA_P, 'use_replay': False},
        'picl_data_only': {'lambda_d': LAMBDA_D, 'lambda_p': 0.0, 'use_replay': True},
        'picl_phys_only': {'lambda_d': 0.0, 'lambda_p': LAMBDA_P, 'use_replay': True},
    }
    abl_results = defaultdict(lambda: defaultdict(list))
    for si, seed in enumerate(SEEDS):
        for var, cfg in ablation_cfgs.items():
            print(f"  Seed {seed} ({si+1}/{len(SEEDS)}) {var}...", end=" ", flush=True)
            res, _, _ = run_method('picl', splits, seed, **cfg)
            print(f"RMSE={res['overall_rmse']:.2f}% PVR={res['pvr']:.3f}")
            for k in ['overall_rmse', 'overall_mae', 'pvr', 'bwt']:
                abl_results[var][k].append(res[k])

    # --- Sensitivity ---
    print(f"\n[4/6] Sensitivity analysis...")
    sens_results = defaultdict(lambda: defaultdict(list))
    for si, seed in enumerate(SEEDS):
        for ratio in SENSITIVITY_RATIOS:
            lp = LAMBDA_D * ratio
            print(f"  Seed {seed} ratio={ratio}...", end=" ", flush=True)
            res, _, _ = run_method('picl', splits, seed, lambda_d=LAMBDA_D, lambda_p=lp)
            print(f"RMSE={res['overall_rmse']:.2f}% PVR={res['pvr']:.3f}")
            sens_results[str(ratio)]['rmse'].append(res['overall_rmse'])
            sens_results[str(ratio)]['pvr'].append(res['pvr'])

    # --- Cross-cell ---
    print("\n[5/6] Cross-cell evaluation...")
    cross_cell = {}
    for m in METHODS:
        if m in all_models:
            cross_cell[m] = cross_cell_evaluation(all_models[m], splits)

    # --- Importance analysis ---
    print("[5.5/6] Importance analysis...")
    imp_analysis = {}
    if 'picl' in all_extras:
        Fd = all_extras['picl']['F_data']
        Fp = all_extras['picl']['F_phys']
        fd_flat = np.concatenate([v.flatten() for v in Fd.values()])
        fp_flat = np.concatenate([v.flatten() for v in Fp.values()])
        k = max(1, len(fd_flat) // 10)
        td = set(np.argsort(fd_flat)[-k:])
        tp = set(np.argsort(fp_flat)[-k:])
        imp_analysis['jaccard_index'] = len(td & tp) / max(len(td | tp), 1)
        lc = {}
        for name in Fd:
            if 'weight' in name:
                dn = float(np.linalg.norm(Fd[name]))
                pn = float(np.linalg.norm(Fp[name]))
                lc[name] = {'F_data_norm': dn, 'F_phys_norm': pn,
                            'ratio': pn / (dn + 1e-10)}
        imp_analysis['layer_concentration'] = lc

    # --- Overhead ---
    print("[5.7/6] Computational overhead...")
    comp_oh = {}
    for m in METHODS:
        t = all_results[m]['time']
        comp_oh[m] = {
            'training_time_s': {'mean': float(np.mean(t)), 'std': float(np.std(t))},
            'params': sum(p.numel() for p in SOH_PINN().parameters()),
        }

    # --- Aggregate ---
    print("\n[6/6] Saving results...")
    main_res = {}
    for m in METHODS:
        main_res[m] = {}
        for k in ['overall_rmse', 'overall_mae', 'overall_r2', 'pvr', 'bwt', 'fwt']:
            v = all_results[m][k]
            main_res[m][k] = {'mean': float(np.mean(v)), 'std': float(np.std(v))}

    per_stage_res = {}
    for m in METHODS:
        per_stage_res[m] = {}
        for s in range(4):
            sk = f'stage_{s+1}'
            per_stage_res[m][sk] = {}
            for metric in ['rmse', 'mae', 'r2']:
                vals = all_results[m].get(f'{sk}_{metric}', [])
                if vals:
                    per_stage_res[m][sk][metric] = {
                        'mean': float(np.mean(vals)), 'std': float(np.std(vals))}
        for s in range(4):
            vals = all_results[m].get(f'pvr_after_stage_{s+1}', [])
            if vals:
                per_stage_res[m][f'pvr_stage_{s+1}'] = {
                    'mean': float(np.mean(vals)), 'std': float(np.std(vals))}

    abl_agg = {}
    for var in ablation_cfgs:
        abl_agg[var] = {}
        for k in ['overall_rmse', 'overall_mae', 'pvr', 'bwt']:
            v = abl_results[var][k]
            abl_agg[var][k] = {'mean': float(np.mean(v)), 'std': float(np.std(v))}

    sens_agg = {}
    for r in SENSITIVITY_RATIOS:
        rk = str(r)
        sens_agg[rk] = {
            'rmse': {'mean': float(np.mean(sens_results[rk]['rmse'])),
                     'std': float(np.std(sens_results[rk]['rmse']))},
            'pvr': {'mean': float(np.mean(sens_results[rk]['pvr'])),
                    'std': float(np.std(sens_results[rk]['pvr']))},
        }

    cc_ser = {}
    for m in cross_cell:
        cc_ser[m] = {}
        for b in cross_cell[m]:
            cc_ser[m][b] = {k: float(v) for k, v in cross_cell[m][b].items()}

    output = {
        'main_results': main_res,
        'per_stage_results': per_stage_res,
        'ablation': abl_agg,
        'sensitivity': sens_agg,
        'computational_overhead': comp_oh,
        'cross_cell_results': cc_ser,
        'importance_analysis': imp_analysis,
        'config': {
            'seeds': SEEDS, 'epochs_per_stage': EPOCHS_PER_STAGE,
            'lr': LR, 'hidden_dim': HIDDEN_DIM, 'num_layers': NUM_LAYERS,
            'batch_size': BATCH_SIZE, 'mu': MU, 'beta': BETA,
            'lambda_d': LAMBDA_D, 'lambda_p': LAMBDA_P,
            'ewc_lambda': EWC_LAMBDA, 'si_c': SI_C,
            'lwf_alpha': LWF_ALPHA, 'replay_buffer_size': REPLAY_BUFFER_SIZE,
            'stage_thresholds': STAGE_THRESHOLDS,
        }
    }

    rp = RESULTS_DIR / 'aggregated_results.json'
    with open(rp, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"  Saved to {rp}")

    print("\nGenerating figures...")
    generate_figures(output, all_models, splits, all_extras)
    print_summary(output)
    return output


def _save_intermediate(all_results, seed):
    d = {}
    for m in all_results:
        d[m] = {}
        for k in all_results[m]:
            v = all_results[m][k]
            if v:
                d[m][k] = {'mean': float(np.mean(v)), 'std': float(np.std(v)),
                            'n': len(v)}
    with open(RESULTS_DIR / f'intermediate_seed_{seed}.json', 'w') as f:
        json.dump(d, f, indent=2)


# ============================================================
# 8. Figures
# ============================================================
def generate_figures(output, models, splits, extras):
    plt.rcParams.update({
        'font.family': 'serif', 'font.size': 10,
        'axes.labelsize': 11, 'axes.titlesize': 12,
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'legend.fontsize': 9, 'figure.dpi': 150,
        'savefig.dpi': 300, 'savefig.bbox': 'tight',
    })

    labels = {'fine_tuning': 'Fine-tuning', 'ewc': 'EWC', 'si': 'SI',
              'lwf': 'LwF', 'joint': 'Joint', 'picl': 'PI-CL (ours)'}
    colors = {'fine_tuning': '#d62728', 'ewc': '#ff7f0e', 'si': '#2ca02c',
              'lwf': '#9467bd', 'joint': '#8c564b', 'picl': '#1f77b4'}

    # Fig 1: PVR per stage
    print("  fig_pvr_stages.pdf...")
    fig, ax = plt.subplots(figsize=(7, 4))
    xp = np.arange(4)
    w = 0.12
    offs = np.linspace(-0.3, 0.3, len(METHODS))
    for i, m in enumerate(METHODS):
        pvr_m = []
        pvr_s = []
        for s in range(4):
            k = f'pvr_stage_{s+1}'
            d = output['per_stage_results'].get(m, {})
            if k in d:
                pvr_m.append(d[k]['mean'])
                pvr_s.append(d[k]['std'])
            else:
                pvr_m.append(0); pvr_s.append(0)
        ax.bar(xp + offs[i], pvr_m, w, yerr=pvr_s, label=labels[m],
               color=colors[m], capsize=2, alpha=0.85)
    ax.set_xlabel('Aging Stage')
    ax.set_ylabel('Physics Violation Rate (PVR)')
    ax.set_xticks(xp)
    ax.set_xticklabels(['Stage 1\n($\\geq$95%)', 'Stage 2\n(90-95%)',
                        'Stage 3\n(80-90%)', 'Stage 4\n(<80%)'])
    ax.legend(ncol=3, loc='upper left', framealpha=0.9)
    ax.set_ylim(bottom=0)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / 'fig_pvr_stages.pdf')
    plt.close(fig)

    # Fig 2: SOH prediction
    print("  fig_soh_prediction.pdf...")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ai, (role, title) in enumerate([('test', 'B7 (test)'),
                                         ('val', 'B6 (val)'),
                                         ('train', 'B5 (train)')]):
        ax = axes[ai]
        xd = torch.tensor(splits[role]['features'], dtype=torch.float32)
        yt = splits[role]['soh_raw']
        cy = splits[role]['cycles']
        si_ = np.argsort(cy)
        ax.plot(cy[si_], yt[si_], 'k-', lw=1.5, label='Ground truth', zorder=10)
        for m in ['fine_tuning', 'ewc', 'picl', 'joint']:
            if m in models:
                models[m].eval()
                with torch.no_grad():
                    yp = models[m](xd).squeeze().numpy() * 100
                ax.plot(cy[si_], yp[si_],
                        '--' if m != 'picl' else '-',
                        lw=1.2 if m != 'picl' else 2.0,
                        color=colors[m], label=labels[m], alpha=0.8)
        ax.set_xlabel('Cycle')
        if ai == 0:
            ax.set_ylabel('SOH (%)')
        ax.set_title(title)
        ax.grid(alpha=0.3)
        if ai == 0:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / 'fig_soh_prediction.pdf')
    plt.close(fig)

    # Fig 3: Importance heatmap
    print("  fig_importance_heatmap.pdf...")
    if 'picl' in extras:
        Fd = extras['picl']['F_data']
        Fp = extras['picl']['F_phys']
        wk = [k for k in sorted(Fd.keys()) if 'weight' in k]
        ln = [k.replace('network.', 'L').replace('.weight', '') for k in wk]
        dn = [np.log10(np.linalg.norm(Fd[k]) + 1e-10) for k in wk]
        pn = [np.log10(np.linalg.norm(Fp[k]) + 1e-10) for k in wk]

        fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12, 3.5))
        if wk:
            im1 = a1.imshow(np.log10(Fd[wk[0]] + 1e-10), aspect='auto', cmap='YlOrRd')
            a1.set_title('$\\mathbf{F}_{data}$ (Layer 0)')
            a1.set_xlabel('Input features'); a1.set_ylabel('Hidden neurons')
            plt.colorbar(im1, ax=a1, label='log$_{10}$')
            im2 = a2.imshow(np.log10(Fp[wk[0]] + 1e-10), aspect='auto', cmap='YlGnBu')
            a2.set_title('$\\mathbf{F}_{phys}$ (Layer 0)')
            a2.set_xlabel('Input features'); a2.set_ylabel('Hidden neurons')
            plt.colorbar(im2, ax=a2, label='log$_{10}$')
        xb = np.arange(len(ln))
        bw = 0.35
        a3.bar(xb - bw/2, dn, bw, label='$F_{data}$', color='#d62728', alpha=0.8)
        a3.bar(xb + bw/2, pn, bw, label='$F_{phys}$', color='#1f77b4', alpha=0.8)
        a3.set_xticks(xb); a3.set_xticklabels(ln, rotation=45, ha='right')
        a3.set_ylabel('log$_{10}$ $\\|F\\|$')
        a3.set_title('Layer-wise importance')
        a3.legend(); a3.grid(axis='y', alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / 'fig_importance_heatmap.pdf')
        plt.close(fig)

    # Fig 4: BWT/FWT
    print("  fig_bwt_fwt.pdf...")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    xp = np.arange(len(METHODS))
    bm = [output['main_results'][m]['bwt']['mean'] for m in METHODS]
    bs = [output['main_results'][m]['bwt']['std'] for m in METHODS]
    fm = [output['main_results'][m]['fwt']['mean'] for m in METHODS]
    fs = [output['main_results'][m]['fwt']['std'] for m in METHODS]
    cl = [colors[m] for m in METHODS]
    lb = [labels[m] for m in METHODS]
    a1.bar(xp, bm, yerr=bs, capsize=3, color=cl, alpha=0.85)
    a1.set_xticks(xp); a1.set_xticklabels(lb, rotation=30, ha='right')
    a1.set_ylabel('BWT'); a1.set_title('Backward Transfer')
    a1.axhline(0, color='k', ls='--', lw=0.5); a1.grid(axis='y', alpha=0.3)
    a2.bar(xp, fm, yerr=fs, capsize=3, color=cl, alpha=0.85)
    a2.set_xticks(xp); a2.set_xticklabels(lb, rotation=30, ha='right')
    a2.set_ylabel('FWT'); a2.set_title('Forward Transfer')
    a2.axhline(0, color='k', ls='--', lw=0.5); a2.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / 'fig_bwt_fwt.pdf')
    plt.close(fig)

    # Fig 5: Sensitivity
    print("  fig_sensitivity.pdf...")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    ratios = SENSITIVITY_RATIOS
    rm = [output['sensitivity'][str(r)]['rmse']['mean'] for r in ratios]
    rs = [output['sensitivity'][str(r)]['rmse']['std'] for r in ratios]
    pm = [output['sensitivity'][str(r)]['pvr']['mean'] for r in ratios]
    ps = [output['sensitivity'][str(r)]['pvr']['std'] for r in ratios]
    a1.errorbar(ratios, rm, yerr=rs, fmt='o-', color='#d62728', lw=1.5, capsize=3, ms=5)
    a1.set_xscale('log'); a1.set_xlabel('$\\lambda_p/\\lambda_d$')
    a1.set_ylabel('RMSE (%)'); a1.set_title('Accuracy vs. physics weight')
    a1.grid(alpha=0.3)
    a2.errorbar(ratios, pm, yerr=ps, fmt='s-', color='#1f77b4', lw=1.5, capsize=3, ms=5)
    a2.set_xscale('log'); a2.set_xlabel('$\\lambda_p/\\lambda_d$')
    a2.set_ylabel('PVR'); a2.set_title('Physics compliance vs. physics weight')
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / 'fig_sensitivity.pdf')
    plt.close(fig)

    # Fig 6: Pareto
    print("  fig_pareto.pdf...")
    fig, ax = plt.subplots(figsize=(6, 5))
    for m in METHODS:
        r = output['main_results'][m]['overall_rmse']['mean']
        p = output['main_results'][m]['pvr']['mean']
        re = output['main_results'][m]['overall_rmse']['std']
        pe = output['main_results'][m]['pvr']['std']
        ax.errorbar(r, p, xerr=re, yerr=pe, fmt='o', ms=10, capsize=3,
                    color=colors[m], label=labels[m])
        ax.annotate(labels[m], (r, p), textcoords="offset points",
                    xytext=(8, 5), fontsize=8)
    ax.set_xlabel('RMSE (%)'); ax.set_ylabel('PVR')
    ax.set_title('Accuracy--Physics compliance trade-off')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / 'fig_pareto.pdf')
    plt.close(fig)

    print("  All figures saved to", FIGURES_DIR)


# ============================================================
# 9. Summary
# ============================================================
def print_summary(output):
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n{'Method':<14} {'RMSE(%)':<14} {'MAE(%)':<14} {'PVR':<11} {'BWT':<11} {'R2':<11}")
    print("-" * 75)
    for m in METHODS:
        r = output['main_results'][m]
        print(f"{m:<14} {r['overall_rmse']['mean']:.2f}+/-{r['overall_rmse']['std']:.2f}  "
              f"{r['overall_mae']['mean']:.2f}+/-{r['overall_mae']['std']:.2f}  "
              f"{r['pvr']['mean']:.3f}+/-{r['pvr']['std']:.3f}  "
              f"{r['bwt']['mean']:.2f}+/-{r['bwt']['std']:.2f}  "
              f"{r['overall_r2']['mean']:.3f}+/-{r['overall_r2']['std']:.3f}")

    print(f"\n--- Ablation ---")
    for v in output['ablation']:
        a = output['ablation'][v]
        print(f"  {v:<18} RMSE={a['overall_rmse']['mean']:.2f}+/-{a['overall_rmse']['std']:.2f}  "
              f"PVR={a['pvr']['mean']:.3f}  BWT={a['bwt']['mean']:.2f}")

    print(f"\n--- Sensitivity ---")
    for r in SENSITIVITY_RATIOS:
        s = output['sensitivity'][str(r)]
        print(f"  ratio={r:<5} RMSE={s['rmse']['mean']:.2f}+/-{s['rmse']['std']:.2f}  "
              f"PVR={s['pvr']['mean']:.3f}")

    if output.get('importance_analysis', {}).get('jaccard_index') is not None:
        print(f"\nJaccard(F_data, F_phys) = {output['importance_analysis']['jaccard_index']:.4f}")

    if 'picl' in output.get('cross_cell_results', {}):
        print("\n--- Cross-cell (PI-CL) ---")
        for b, m in output['cross_cell_results']['picl'].items():
            print(f"  {b}: RMSE={m['rmse']:.2f}% MAE={m['mae']:.2f}% PVR={m['pvr']:.3f}")

    print("\n--- Overhead ---")
    for m in METHODS:
        c = output['computational_overhead'][m]
        print(f"  {m}: {c['training_time_s']['mean']:.1f}s +/-{c['training_time_s']['std']:.1f}s, "
              f"{c['params']} params")

    print("\n" + "=" * 70)
    print(f"Results: {RESULTS_DIR / 'aggregated_results.json'}")
    print(f"Figures: {FIGURES_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    run_all_experiments()
