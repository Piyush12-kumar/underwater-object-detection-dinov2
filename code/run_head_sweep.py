"""Train the detection-head comparison (FCOS vs SSD vs DETR) on up to two GPUs."""
import argparse
import csv
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

from run_uw_sweep import gpu_inventory
from uw_cache import write_json

# name: (epochs, batch size, learning rate, weight decay, gradient clip)
SUITES = {
    "heads": {
        "det_detr_adapter": (60, 16, 2e-4, 1e-4, 0.1),
        "det_detr": (60, 16, 2e-4, 1e-4, 0.1),
        "det_ssd_adapter": (20, 16, 1e-3, 0.01, 1.0),
        "det_ssd": (20, 16, 1e-3, 0.01, 1.0),
        "det_fcos_adapter": (20, 16, 3e-4, 0.01, 1.0),
    },
    # Same 20-epoch recipe as confirm/det_pyramid_linear (pyramid + FCOS, 40.47 test AP).
    "isolation": {
        "det_single_linear": (20, 16, 3e-4, 0.01, 1.0),
        "mask_conv_pyramid": (20, 32, 3e-4, 0.01, 1.0),
        "mask_conv_single": (20, 32, 3e-4, 0.01, 1.0),
        "dinov2_linear_probe": (20, 32, 3e-4, 0.01, 1.0),
    },
}
RUNS = SUITES["heads"]


def summarize(base, suite="heads"):
    rows = []
    for name in SUITES[suite]:
        result_file = base / "runs" / name / "result.json"
        if not result_file.exists():
            continue
        result = json.loads(result_file.read_text())
        test = result["test"]
        rows.append({"experiment": name, "epochs": result["configuration"]["epochs"],
                     "best_epoch": result["best_epoch"], "val_AP": result["validation"]["AP"],
                     "test_AP": test["AP"], "test_AP50": test["AP50"], "test_AP75": test["AP75"],
                     "test_AP_small": test["AP_small"],
                     "scallop_AP": test["per_class"]["scallop"]["AP"],
                     "parameters": result["trainable_parameters"]})
    if rows:
        with (base / f"{suite}_results.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--gpus", required=True, help="physical nvidia-smi indices, e.g. 4,1")
    parser.add_argument("--memory-fraction", type=float, default=0.3)
    parser.add_argument("--suite", default="heads", choices=sorted(SUITES))
    args = parser.parse_args()
    runs = SUITES[args.suite]
    base = Path(args.base).resolve()
    inventory = {gpu["index"]: gpu for gpu in gpu_inventory()}
    gpus = [inventory[int(index)] for index in args.gpus.split(",")]
    tasks = queue.Queue()
    for name in runs:
        tasks.put(name)
    statuses, lock = {name: "pending" for name in runs}, threading.Lock()

    def record(name, state, **extra):
        with lock:
            statuses[name] = {"state": state, **extra}
            write_json(base / f"{args.suite}_status.json", statuses)
            summarize(base, args.suite)

    def worker(gpu):
        while True:
            try:
                name = tasks.get_nowait()
            except queue.Empty:
                return
            output = base / "runs" / name
            output.mkdir(parents=True, exist_ok=True)
            if (output / "result.json").exists():
                record(name, "completed", reused=True)
                continue
            epochs, batch, lr, decay, clip = runs[name]
            command = [sys.executable, "-u", str(Path(__file__).with_name("train_uw_experiment.py")),
                       "--cache", str(base / "cache"), "--experiment", name, "--output", str(output),
                       "--epochs", str(epochs), "--batch-size", str(batch), "--lr", str(lr),
                       "--weight-decay", str(decay), "--grad-clip", str(clip),
                       "--memory-fraction", str(args.memory_fraction), "--evaluate-test",
                       "--workers", "2", "--cpu-threads", "4", "--eval-every", "2"]
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"],
                               CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="4",
                               PYTHONUNBUFFERED="1")
            started = time.monotonic()
            with (output / "train.log").open("a") as log:
                process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT)
                record(name, "running", gpu=gpu["index"], gpu_uuid=gpu["uuid"], pid=process.pid)
                print("RUN_STARTED", name, f"gpu={gpu['index']} pid={process.pid}", flush=True)
                code = process.wait()
            done = code == 0 and (output / "result.json").exists()
            record(name, "completed" if done else "failed", gpu=gpu["index"], return_code=code,
                   minutes=round((time.monotonic() - started) / 60, 1))
            print("RUN_FINISHED", name, f"exit={code}", flush=True)

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    failed = [name for name, status in statuses.items()
              if not isinstance(status, dict) or status["state"] != "completed"]
    print(f"{args.suite.upper()}_FINISHED", "failed=" + ",".join(failed) if failed else "all completed",
          flush=True)


if __name__ == "__main__":
    main()
