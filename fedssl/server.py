"""FedAvg loop, precomputed client sampling schedule, and update history store."""
from __future__ import annotations

import copy
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from fedssl.client import local_train
from fedssl.config import Config
from fedssl.data import ClientData, DeviceData
from fedssl.metrics import MetricsWriter, evaluate, git_commit, pseudo_label_scan


GLOBAL = "global"  # pseudo-labeler = the current global model, refreshed every round


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_schedule(num_clients: int, rounds: int, participation: float, seed: int) -> list[list[int]]:
    """Client set per round. Generated once per seed and saved; never resampled."""
    rng = np.random.default_rng(seed)
    k = max(1, round(participation * num_clients))
    return [sorted(rng.choice(num_clients, k, replace=False).tolist()) for _ in range(rounds)]


def without_client(schedule: list[list[int]], cid: int) -> list[list[int]]:
    """The retrain schedule: same rounds, `cid` dropped from each round's set."""
    return [[c for c in s if c != cid] for s in schedule]


def round_lr(cfg: Config, r: int) -> float:
    if cfg.fed.lr_schedule == "constant":
        return cfg.train.lr
    if cfg.fed.lr_schedule == "cosine":
        return cfg.train.lr * math.cos(7 * math.pi * r / (16 * cfg.fed.rounds))
    raise ValueError(f"unknown lr_schedule {cfg.fed.lr_schedule!r}")


def apply_update(weights: dict[str, torch.Tensor], updates: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Unweighted FedAvg (every client runs the same number of local steps)."""
    new = dict(weights)
    for k in updates[0]:
        new[k] = weights[k] + torch.stack([u[k] for u in updates]).mean(0)
    return new


def save_update(path: Path, update: dict[str, torch.Tensor]) -> None:
    torch.save({k: v.half().cpu() for k, v in update.items()}, path)


def save_atomic(obj: object, path: Path) -> None:
    """Write to a temp file, then rename: a crash mid-write leaves the previous file intact."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_checkpoint(path: Path, r: int, weights: dict[str, torch.Tensor],
                    last_update: dict[int, dict[str, torch.Tensor]], log: MetricsWriter) -> None:
    """Everything fedavg needs to continue after round r. Training draws only from torch's RNGs."""
    try:
        save_atomic({"round": r, "weights": weights, "log_size": log.size(),
                     "last_update": {cid: {k: v.half().cpu() for k, v in u.items()} for cid, u in last_update.items()},
                     "rng_cpu": torch.get_rng_state(),
                     "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None}, path)
    except OSError as e:  # e.g. disk full or file briefly locked: keep training, the old checkpoint still stands
        print(f"checkpoint after round {r} failed: {e}", flush=True)


def fedavg(cfg: Config, data: DeviceData, clients: list[ClientData], schedule: list[list[int]],
           model: nn.Module, run_dir: Path, log: MetricsWriter, labeler: nn.Module | None | str = GLOBAL,
           save_history: bool = True) -> dict[str, torch.Tensor]:
    """Runs len(schedule) rounds from model's current weights. Writes one metrics line per round,
    fp16 client updates to run_dir/history every history_interval rounds, final.pt at the end.
    labeler: GLOBAL, a fixed frozen model, or None (no pseudo-labels).
    Continues from run_dir/ckpt.pt if an interrupted run left one."""
    history = run_dir / "history"
    if save_history:
        history.mkdir(exist_ok=True)
    weights = copy.deepcopy(model.state_dict())
    global_copy = copy.deepcopy(model)
    last_update: dict[int, dict[str, torch.Tensor]] = {}
    ckpt, start = run_dir / "ckpt.pt", 0
    if ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu")
        weights = {k: v.to(weights[k].device) for k, v in ck["weights"].items()}
        last_update, start = ck["last_update"], ck["round"] + 1
        torch.set_rng_state(ck["rng_cpu"])
        if ck["rng_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(ck["rng_cuda"])
        log.truncate(ck["log_size"])
        log.write({"resumed_after_round": ck["round"], "git_commit": git_commit()})
        print(f"resumed after round {ck['round']}", flush=True)

    # disable=None: no bar when output is redirected to a log file
    bar = tqdm(schedule[start:], initial=start, total=len(schedule), desc=run_dir.name, unit="round", disable=None)
    for r, participants in enumerate(bar, start):
        t0 = time.time()
        lr = round_lr(cfg, r)
        if labeler == GLOBAL:
            global_copy.load_state_dict(weights)
        pl = global_copy if labeler == GLOBAL else labeler
        updates, stats = [], []
        for cid in participants:
            u, s = local_train(weights, clients[cid], cfg.train, pl, model=model, data=data, lr=lr)
            updates.append(u)
            stats.append(s)
            last_update[cid] = u
            if save_history and r % cfg.fed.history_interval == 0:
                save_update(history / f"r{r:04d}_c{cid:02d}.pt", u)
        if updates:
            weights = apply_update(weights, updates)

        line = {"round": r, "clients": participants, "lr": lr, "train": stats}
        if (r + 1) % cfg.fed.eval_interval == 0 or r == len(schedule) - 1:
            model.load_state_dict(weights)
            line["eval"] = evaluate(model, data)
            line["eval"]["pl_scan"] = pseudo_label_scan(model, data, clients, cfg.train.threshold)
        line["time"] = time.time() - t0
        log.write(line)
        if "eval" in line:
            k = cfg.data.forget_class
            tqdm.write(f"round {r:4d}  test_acc {line['eval']['test_acc']:.4f}  "
                       f"class{k}_acc {line['eval']['class_acc'][k]:.4f}  {line['time']:.1f}s/round")
        if cfg.fed.checkpoint_interval and (r + 1) % cfg.fed.checkpoint_interval == 0:
            save_checkpoint(ckpt, r, weights, last_update, log)

    model.load_state_dict(weights)
    # client 0's last local update is what PGA needs to build its reference model
    torch.save({cid: {k: v.half().cpu() for k, v in u.items()} for cid, u in last_update.items()},
               run_dir / "last_updates.pt")
    save_atomic(weights, run_dir / "final.pt")  # written last: its presence marks the run as finished
    ckpt.unlink(missing_ok=True)
    return weights
