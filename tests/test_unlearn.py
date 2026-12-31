import numpy as np
import torch

from fedssl.config import Config
from fedssl.data import ClientData, DeviceData
from fedssl.metrics import MetricsWriter
from fedssl.models import WideResNet
from fedssl.unlearn.federaser import calibrate
from fedssl.unlearn import pga as pga_module
from fedssl.unlearn.pga import project_, reference_weights


def test_calibrate_keeps_old_norm_and_new_direction():
    old = {"w": torch.tensor([3.0, 4.0])}  # norm 5
    new = {"w": torch.tensor([0.0, 0.5])}
    out = calibrate(old, new)["w"]
    assert torch.isclose(out.norm(), torch.tensor(5.0))
    assert torch.allclose(out, torch.tensor([0.0, 5.0]))


def test_project_into_ball():
    ref = [torch.zeros(3), torch.zeros(2)]
    params = [torch.full((3,), 2.0), torch.full((2,), 2.0)]  # distance sqrt(20)
    project_(params, ref, radius=1.0)
    dist = torch.sqrt(sum(((p - r) ** 2).sum() for p, r in zip(params, ref)))
    assert torch.isclose(dist, torch.tensor(1.0))
    inside = [torch.full((3,), 0.1)]
    project_(inside, [torch.zeros(3)], radius=1.0)
    assert torch.allclose(inside[0], torch.full((3,), 0.1))  # untouched


def test_reference_removes_forget_client_share():
    # 5 participants: global = mean of local models; dropping one local model of delta d
    final = {"w": torch.tensor([1.0]), "n": torch.tensor(7)}
    ref = reference_weights(final, {"w": torch.tensor([4.0])}, n_participants=5)
    assert torch.allclose(ref["w"], torch.tensor([0.0]))
    assert ref["n"] is final["n"]


def test_pga_reference_never_has_negative_bn_variance(tmp_path, monkeypatch):
    img = lambda n: torch.randint(0, 256, (n, 3, 32, 32), dtype=torch.uint8)
    data = DeviceData(img(40), torch.arange(40) % 10, img(10), torch.arange(10))
    clients = [ClientData(i, np.arange(i * 20, i * 20 + 8), np.arange(i * 20 + 8, i * 20 + 20)) for i in range(2)]
    cfg = Config()
    cfg.train.batch_size, cfg.unlearn.pga_steps, cfg.unlearn.federaser_bn_samples = 4, 0, 16
    model = WideResNet()
    final = {k: v.clone() for k, v in model.state_dict().items()}
    # a variance delta this large made the subtracted running variance negative before the fix
    update = {k: torch.full_like(v, 50.0) if k.endswith("running_var") else torch.zeros_like(v)
              for k, v in final.items() if v.is_floating_point()}
    monkeypatch.setattr(pga_module, "fedavg", lambda *a, **kw: a[4].state_dict())  # skip the recovery rounds
    log = MetricsWriter(tmp_path / "metrics.jsonl")
    out = pga_module.pga(cfg, data, clients, [[0, 1]], final, {0: update}, model, tmp_path, log)
    log.close()
    assert all((v > 0).all() for k, v in out.items() if k.endswith("running_var"))
