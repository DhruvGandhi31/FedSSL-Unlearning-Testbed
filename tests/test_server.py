import copy
import json

import numpy as np
import pytest
import torch

from fedssl import server
from fedssl.config import Config
from fedssl.data import ClientData, DeviceData
from fedssl.metrics import MetricsWriter
from fedssl.models import WideResNet
from fedssl.server import apply_update, fedavg, make_schedule, without_client


def test_schedule_deterministic_per_seed():
    a = make_schedule(10, 50, 0.5, seed=0)
    assert a == make_schedule(10, 50, 0.5, seed=0)
    assert a != make_schedule(10, 50, 0.5, seed=1)
    assert len(a) == 50 and all(len(s) == 5 and len(set(s)) == 5 for s in a)


def test_retrain_schedule_only_drops_forgotten_client():
    s = make_schedule(10, 50, 0.5, seed=0)
    r = without_client(s, 0)
    for orig, re in zip(s, r):
        assert 0 not in re
        assert re == [c for c in orig if c != 0]


def test_apply_update_averages_float_keys_only():
    w = {"w": torch.zeros(2), "n": torch.tensor(3)}
    new = apply_update(w, [{"w": torch.tensor([1.0, 2.0])}, {"w": torch.tensor([3.0, 4.0])}])
    assert torch.equal(new["w"], torch.tensor([2.0, 3.0]))
    assert new["n"] is w["n"]


def test_resumed_run_matches_uninterrupted(tmp_path, monkeypatch):
    img = lambda n: torch.randint(0, 256, (n, 3, 32, 32), dtype=torch.uint8)
    data = DeviceData(img(40), torch.arange(40) % 10, img(10), torch.arange(10))
    clients = [ClientData(i, np.arange(i * 20, i * 20 + 8), np.arange(i * 20 + 8, i * 20 + 20)) for i in range(2)]
    cfg = Config()
    cfg.train.local_steps, cfg.train.batch_size, cfg.train.threshold, cfg.train.amp = 1, 4, 0.0, False
    cfg.fed.rounds, cfg.fed.eval_interval, cfg.fed.history_interval, cfg.fed.checkpoint_interval = 5, 1, 2, 2
    schedule = [[0, 1], [0], [1], [0, 1], [1]]
    init = WideResNet().state_dict()

    def run(name):
        (tmp_path / name).mkdir(exist_ok=True)
        model = WideResNet()
        model.load_state_dict(copy.deepcopy(init))
        log = MetricsWriter(tmp_path / name / "metrics.jsonl")
        torch.manual_seed(1)
        try:
            return fedavg(cfg, data, clients, schedule, model, tmp_path / name, log)
        finally:
            log.close()

    whole = run("whole")

    # die in round 3's second client: rounds 0-2 are logged, the last checkpoint is after round 1
    real, calls = server.local_train, []

    def dies(*a, **kw):
        calls.append(1)
        if len(calls) == 6:
            raise KeyboardInterrupt
        return real(*a, **kw)

    monkeypatch.setattr(server, "local_train", dies)
    with pytest.raises(KeyboardInterrupt):
        run("cut")
    assert (tmp_path / "cut" / "ckpt.pt").exists() and not (tmp_path / "cut" / "final.pt").exists()
    monkeypatch.setattr(server, "local_train", real)
    resumed = run("cut")

    assert all(torch.equal(whole[k], resumed[k]) for k in whole)
    assert not (tmp_path / "cut" / "ckpt.pt").exists()
    lines = {n: [json.loads(x) for x in open(tmp_path / n / "metrics.jsonl")] for n in ("whole", "cut")}
    rounds = [{k: v for k, v in x.items() if k != "time"} for x in lines["cut"] if "round" in x]
    assert rounds == [{k: v for k, v in x.items() if k != "time"} for x in lines["whole"]]
    a, b = (torch.load(tmp_path / n / "last_updates.pt") for n in ("whole", "cut"))
    assert a.keys() == b.keys() and all(torch.equal(a[c][k], b[c][k]) for c in a for k in a[c])
