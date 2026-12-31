"""Every experiment in the paper: training runs, their retrains and all unlearning variants.
python run_final.py [--stages 1 2 3 4] [--workers 3]
Resumable: finished steps (final.pt exists) are skipped, and an interrupted original or retrain continues
from its last checkpoint, so rerunning the same command picks up where it stopped. Ctrl+C stops everything."""
from __future__ import annotations

import argparse
import json
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from tqdm import tqdm

from fedssl.config import Config, load_config

ARMS = {"ssl": "configs/excl_class_ssl.yaml", "sup": "configs/excl_class_sup.yaml",
        "block0": "configs/excl_class_block0.yaml", "block1": "configs/excl_class_block1.yaml"}
# (method, labeler). With lambda_u = 0 the labeler only affects logging, so the supervised arm runs one variant.
FEDERASER = {"ssl": [("federaser", "current"), ("federaser", "original")], "sup": [("federaser", "current")]}
PGA = {"ssl": ["original", "filtered", "none", "current", "retrain"], "sup": ["current"],
       "block0": ["original", "unfiltered", "none"], "block1": ["original"]}
# (arm, training seed, data split). Stages run in this order; see docs/analysis_plan.md.
STAGES = {
    1: [("ssl", s, 0) for s in (0, 1, 2)] + [("sup", s, 0) for s in (0, 1, 2)] + [("block0", s, 0) for s in (0, 1, 2)],
    2: [(a, s, 0) for s in (3, 4) for a in ("ssl", "block0", "sup")],
    3: [(a, d - 1, d) for d in (1, 2, 3) for a in ("ssl", "block0", "sup")],
    4: [("block1", s, 0) for s in (0, 1, 2)],
}


def methods(arm: str, split: int) -> list[tuple[str, str]]:
    """FedEraser is a secondary question, so it is only run on the original data split."""
    return [("retrain", "current"), *(FEDERASER.get(arm, []) if split == 0 else []), *(("pga", x) for x in PGA[arm])]


LOG_DIR = Path("results/final_logs")
STOPPED = LOG_DIR / "stopped"  # touched after Ctrl+C has ended every training process
_print_lock = threading.Lock()
stop = threading.Event()
overall: tqdm


def say(msg: str) -> None:
    with _print_lock:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        tqdm.write(line)
        with open(LOG_DIR / "progress.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")


def finished_run(name: str, seed: int) -> Path | None:
    done = [r for r in sorted(Path("results", name).glob(f"s{seed}-*")) if (r / "final.pt").exists()]
    return done[-1] if done else None


def unlearn_done(run: Path, method: str, labeler: str) -> bool:
    prefix = "retrain-" if method == "retrain" else f"{method}-{labeler}-"
    return any((d / "final.pt").exists() for d in (run / "unlearn").glob(prefix + "*"))


def interrupted(parent: Path, glob: str) -> Path | None:
    """Latest unfinished run that left a checkpoint."""
    found = [d for d in sorted(parent.glob(glob)) if (d / "ckpt.pt").exists() and not (d / "final.pt").exists()]
    return found[-1] if found else None


def show_progress(bar: tqdm, metrics: Path, k: int) -> None:
    """Moves the bar to the last round (FedEraser: step) in the run's metrics.jsonl."""
    lines = [json.loads(x) for x in metrics.read_text(encoding="utf-8").split("\n")[:-1]]  # last piece may be partial
    done = [x.get("step", x.get("round")) for x in lines if "round" in x]
    evals = [x["eval"] for x in lines if "eval" in x]
    if done:
        if bar.n == 0 and done[-1] > 0:  # resumed: keep the earlier rounds out of the speed estimate
            bar.initial = bar.n = done[-1]
        bar.update(done[-1] + 1 - bar.n)
    if evals:
        bar.set_postfix_str(f"test {evals[-1]['test_acc']:.3f}  class{k} {evals[-1]['class_acc'][k]:.3f}")


def step(cmd: list[str], log: Path, runs: tuple[Path, str], total: int, what: str, cfg: Config) -> bool:
    """Runs cmd with its output in `log`, showing a bar fed by the newest run directory matching `runs`."""
    began, parent, glob = time.time(), *runs
    # own process group: Ctrl+C reaches only this script, which then ends the training processes itself
    group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    with open(log, "a", encoding="utf-8") as f, tqdm(total=total, desc=what, leave=False) as bar:
        p = subprocess.Popen([sys.executable, "-u", *cmd], stdout=f, stderr=subprocess.STDOUT, creationflags=group)
        try:
            while p.poll() is None and not stop.wait(2):
                live = [m for m in parent.glob(f"{glob}/metrics.jsonl") if m.stat().st_mtime >= began]
                if live:
                    show_progress(bar, max(live, key=lambda m: m.stat().st_mtime), cfg.data.forget_class)
        finally:  # stopped, or this loop failed: never leave a training process behind
            if p.poll() is None:
                p.kill()
            p.wait()
    return p.returncode == 0


def long_step(cmd: list[str], resume_cmd: list[str], runs: tuple[Path, str], log: Path, what: str,
              cfg: Config) -> bool:
    """A step with checkpoints: continues an interrupted attempt, and retries twice if it crashes."""
    for _ in range(3):
        partial = interrupted(*runs)
        say(f"{what} {f'resume {partial}' if partial else 'start'}")
        if step([*resume_cmd, "--resume", str(partial)] if partial else cmd, log, runs,
                cfg.fed.rounds, what, cfg):
            return True
        if stop.is_set():
            return False
        say(f"{what} crashed, see {log}")
    return False


def chain(arm: str, seed: int, split: int) -> None:
    """Original run, then every unlearning method on it."""
    path = ARMS[arm]
    cfg = load_config(path)
    name = cfg.name + (f"_split{split}" if split else "")
    tag = f"{arm} s{seed}" + (f" split{split}" if split else "")
    log_name = tag.replace(" ", "_")
    train_cmd = ["run.py", "--config", path, "--seed", str(seed)] + (["--data-seed", str(split)] if split else [])
    run = finished_run(name, seed)
    if run is None:
        if not long_step(train_cmd, ["run.py"],
                         (Path("results", name), f"s{seed}-*"), LOG_DIR / f"{log_name}_original.log",
                         f"{tag}: original", cfg):
            if stop.is_set():
                return
            say(f"{tag}: original FAILED, skipping its unlearning")
            return
        run = finished_run(name, seed)
        say(f"{tag}: original done -> {run}")
    else:
        say(f"{tag}: original already done ({run})")
    overall.update()
    for method, labeler in methods(arm, split):
        what = f"{method}/{labeler}"
        if unlearn_done(run, method, labeler):
            say(f"{tag}: {what} already done")
            overall.update()
            continue
        cmd = ["unlearn.py", "--run", str(run), "--method", method]
        log = LOG_DIR / f"{log_name}_{method}_{labeler}.log"
        if method == "retrain":
            ok = long_step(cmd, cmd, (run / "unlearn", "retrain-*"), log, f"{tag}: {what}", cfg)
        else:
            say(f"{tag}: {what} start")
            # FedEraser logs one line per stored round, PGA one per recovery round
            total = -(-cfg.fed.rounds // cfg.fed.history_interval) if method == "federaser" \
                else cfg.unlearn.pga_recovery_rounds
            ok = step([*cmd, "--labeler", labeler], log, (run / "unlearn", f"{method}-{labeler}-*"), total,
                      f"{tag}: {what}", cfg)
        if stop.is_set():
            return
        overall.update()
        say(f"{tag}: {what} {'done' if ok else 'FAILED'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", type=int, nargs="+", default=sorted(STAGES), choices=sorted(STAGES))
    parser.add_argument("--workers", type=int, default=3, help="chains run in parallel on the one GPU")
    parser.add_argument("--smoke", action="store_true", help="run every step once on configs/smoke.yaml")
    args = parser.parse_args()
    if args.smoke:
        STAGES.clear()
        STAGES[1] = [("ssl", 100, 0), ("ssl", 100, 1), ("sup", 101, 0), ("block0", 102, 0)]
        args.stages = [1]
        ARMS.update({arm: "configs/smoke.yaml" for arm in ARMS})

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    # Two launches would train into the same run directories. The bound port is this launch's lock (freed on
    # exit); training processes can outlive a killed launch, so also refuse while a checkpointed run is fresh.
    lock = socket.socket()
    try:
        lock.bind(("127.0.0.1", 47613))
    except OSError:
        sys.exit("run_final.py is already running")
    for path in set(ARMS.values()):
        for ck in Path("results").glob(f"{load_config(path).name}*/**/ckpt.pt"):
            wrote = (ck.parent / "metrics.jsonl").stat().st_mtime
            if time.time() - wrote < 120 and not (STOPPED.exists() and STOPPED.stat().st_mtime >= wrote):
                sys.exit(f"{ck.parent} was written in the last 2 minutes: a training process may still be alive. "
                         "Stop it, or wait 2 minutes and retry.")
    if sys.platform == "win32":  # keep the machine awake until this process exits (ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)  # accept Ctrl+C however this was launched
    # The code the runs used: HEAD is in each metrics.jsonl header; record any uncommitted changes too.
    diff = subprocess.run(["git", "diff"], capture_output=True, text=True, encoding="utf-8").stdout
    (LOG_DIR / f"launch-{time.strftime('%Y%m%d-%H%M%S')}.diff").write_text(diff, encoding="utf-8")

    todo = [job for stage in args.stages for job in STAGES[stage]]
    jobs: queue.Queue = queue.Queue()
    for job in todo:
        jobs.put(job)
    say(f"start: stages {args.stages}, {args.workers} workers, uncommitted diff {len(diff)} chars")

    def worker() -> None:
        while not stop.is_set():
            try:
                job = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                chain(*job)
            except Exception as e:  # keep the other chains going
                say(f"{job}: CRASHED {e!r}")

    global overall
    overall = tqdm(total=sum(1 + len(methods(arm, split)) for arm, _, split in todo), desc="all steps", unit="step",
                   bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}]")
    threads = [threading.Thread(target=worker) for _ in range(args.workers)]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(0.5)
    except KeyboardInterrupt:
        say("Ctrl+C: stopping (originals and retrains resume from their last checkpoint next time)")
        stop.set()
        for t in threads:
            t.join()
        STOPPED.touch()
    overall.close()
    say("stopped" if stop.is_set() else "all done")


if __name__ == "__main__":
    main()
