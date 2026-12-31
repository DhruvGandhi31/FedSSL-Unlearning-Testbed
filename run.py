"""Train one federated run: python run.py --config configs/xxx.yaml [--seed N]
Continue an interrupted one: python run.py --resume results/<name>/<run>"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from fedssl.config import Config, load_config, save_config
from fedssl.data import ClientData, DeviceData, class_counts, load_data
from fedssl.metrics import MetricsWriter, git_commit
from fedssl.models import WideResNet
from fedssl.server import fedavg, make_schedule, seed_everything


def train(cfg: Config, data: DeviceData, clients: list[ClientData], schedule: list[list[int]],
          model: WideResNet, run_dir: Path, log: MetricsWriter) -> None:
    print(f"run dir: {run_dir}", flush=True)
    t0 = time.time()
    fedavg(cfg, data, clients, schedule, model, run_dir, log)
    log.close()
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--config")
    what.add_argument("--resume", help="run directory with a ckpt.pt; uses its saved config and schedule")
    parser.add_argument("--seed", type=int, default=None, help="overrides the config's training seed")
    parser.add_argument("--data-seed", type=int, default=None,
                        help="another client partition; results go to results/<name>_split<N>/")
    args = parser.parse_args()
    if args.resume and not (Path(args.resume) / "ckpt.pt").exists():
        parser.error(f"no ckpt.pt in {args.resume}")
    cfg = load_config(Path(args.resume) / "config.yaml" if args.resume else args.config)
    if args.resume and (args.seed is not None or args.data_seed is not None):
        parser.error("the seeds come from the saved config when resuming")
    if args.seed is not None:
        cfg.seed = args.seed
    if args.data_seed is not None:
        cfg.data.data_seed = args.data_seed
        cfg.name += f"_split{args.data_seed}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    seed_everything(cfg.seed)

    data, clients = load_data(cfg.data, device)
    model = WideResNet(bn_momentum=cfg.train.bn_momentum).to(device)
    if args.resume:
        run_dir = Path(args.resume)
        schedule = json.loads((run_dir / "schedule.json").read_text())
        train(cfg, data, clients, schedule, model, run_dir, MetricsWriter(run_dir / "metrics.jsonl"))
        return

    run_dir = Path(cfg.out_dir) / cfg.name / f"s{cfg.seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True)
    save_config(cfg, run_dir / "config.yaml")
    y_train = data.y_train.cpu().numpy()
    partition = [{"cid": c.cid, "labeled": class_counts(c.labeled, y_train).tolist(),
                  "unlabeled": class_counts(c.unlabeled, y_train).tolist()} for c in clients]
    (run_dir / "partition.json").write_text(json.dumps(partition))

    schedule = make_schedule(cfg.data.num_clients, cfg.fed.rounds, cfg.fed.participation, cfg.seed)
    (run_dir / "schedule.json").write_text(json.dumps(schedule))

    torch.save(model.state_dict(), run_dir / "init.pt")

    log = MetricsWriter(run_dir / "metrics.jsonl")
    log.write({"header": True, "git_commit": git_commit(), "device": str(device),
               "torch": torch.__version__, "started": time.strftime("%Y-%m-%dT%H:%M:%S")})
    train(cfg, data, clients, schedule, model, run_dir, log)


if __name__ == "__main__":
    main()
