"""Restartable, resource-bounded experiment queue with validation-only promotion."""
import argparse
import concurrent.futures
import csv
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

from uw_cache import file_digest, write_json
from uw_experiments import experiment_matrix


def gpu_inventory():
    result = subprocess.run([
        "nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], check=True, capture_output=True, text=True)
    return [{"index": int(values[0]), "uuid": values[1], "free": int(values[2]),
             "total": int(values[3]), "utilization": int(values[4])}
            for values in csv.reader(result.stdout.splitlines(), skipinitialspace=True)]


def promoted_experiments(results):
    configurations = {configuration.name: configuration for configuration in experiment_matrix()}
    successful = [result for result in results
                  if result.get("validation", {}).get("AP") is not None]
    selected = set()
    masks = [result for result in successful
             if result["configuration"]["experiment"]["family"] == "mask"]
    if masks:
        best = max(masks, key=lambda result: result["validation"]["AP"])
        configuration = configurations[best["configuration"]["experiment"]["name"]]
        suffix = f"{'adapter' if configuration.adapter else 'frozen'}_{configuration.loss}"
        selected.update(f"mask_{fusion}_{suffix}" for fusion in ("none", "mean", "hard", "gated"))
    detectors = [result for result in successful
                 if result["configuration"]["experiment"]["family"] == "detector"]
    if detectors:
        best = max(detectors, key=lambda result: result["validation"]["AP"])
        name = best["configuration"]["experiment"]["name"]
        selected.update((name, "det_pyramid_linear", "det_pyramid_text"))
        if configurations[name].fusion == "gated":
            selected.add("det_pyramid_text_gated")
        if configurations[name].adapter:
            selected.add("det_pyramid_text_gated_balanced")
    return sorted(selected)


def summarize(base):
    rows, details = [], []
    for phase in ("screen", "confirm"):
        for result_file in sorted((base / phase).glob("*/result.json")):
            result = json.loads(result_file.read_text())
            configuration = result["configuration"]
            test = result.get("test", {})
            row = {
                "phase": phase, "experiment": configuration["experiment"]["name"],
                "epochs": configuration["epochs"], "seed": configuration["seed"],
                "best_epoch": result["best_epoch"], "val_AP": result["validation"]["AP"],
                "test_AP": test.get("AP"), "test_AP50": test.get("AP50"),
                "test_AP75": test.get("AP75"), "test_AP_small": test.get("AP_small"),
                "scallop_AP": test.get("per_class", {}).get("scallop", {}).get("AP"),
                "parameters": result["trainable_parameters"],
                "result_path": str(result_file),
            }
            rows.append(row)
            details.append({"phase": phase, **result})
    write_json(base / "results.json", details)
    if rows:
        temporary = base / "results.csv.tmp"
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(base / "results.csv")
    return rows


def run_phase(args, phase, names, epochs, gpus):
    base = Path(args.base)
    tasks = queue.Queue()
    for name in names:
        tasks.put(name)
    statuses, synchronization = {}, threading.Lock()
    for name in names:
        result_file = base / phase / name / "result.json"
        statuses[name] = "completed" if result_file.exists() else "pending"

    def update_status(name, status, **extra):
        with synchronization:
            statuses[name] = {"state": status, **extra}
            write_json(base / f"{phase}_status.json", statuses)
            summarize(base)

    def worker(gpu):
        while True:
            try:
                name = tasks.get_nowait()
            except queue.Empty:
                return
            output = base / phase / name
            output.mkdir(parents=True, exist_ok=True)
            if (output / "result.json").exists():
                update_status(name, "completed", reused=True)
                continue
            current = next(item for item in gpu_inventory() if item["index"] == gpu)
            needed = int(current["total"] * args.memory_fraction) + 1536
            if current["free"] < needed:
                update_status(name, "pending", blocked_gpu=gpu, free_mib=current["free"],
                              required_mib=needed)
                tasks.put(name)
                print("GPU_WORKER_RETIRED", gpu, f"free={current['free']} required={needed}", flush=True)
                return
            batch_size = args.detector_batch if name.startswith("det_") else args.mask_batch
            command = [
                sys.executable, "-u", str(Path(__file__).with_name("train_uw_experiment.py")),
                "--cache", str(base / "cache"), "--experiment", name,
                "--output", str(output), "--epochs", str(epochs),
                "--batch-size", str(batch_size), "--lr", str(args.lr),
                "--memory-fraction", str(args.memory_fraction), "--evaluate-test",
                "--workers", "2", "--cpu-threads", "4", "--eval-every", "2",
            ]
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=current["uuid"],
                               CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="4",
                               MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", PYTHONUNBUFFERED="1")
            started = time.monotonic()
            with (output / "train.log").open("a") as log:
                process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT)
                update_status(name, "running", gpu=gpu, gpu_uuid=current["uuid"], pid=process.pid)
                print("RUN_STARTED", phase, name,
                      f"gpu={gpu} uuid={current['uuid']} pid={process.pid}", flush=True)
                return_code = process.wait()
            completed = return_code == 0 and (output / "result.json").exists()
            update_status(name, "completed" if completed else "failed", gpu=gpu,
                          return_code=return_code, elapsed_seconds=time.monotonic() - started)
            print("RUN_FINISHED", phase, name, f"exit={return_code}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, gpu) for gpu in gpus]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    return [json.loads(path.read_text()) for path in sorted((base / phase).glob("*/result.json"))]


def run_sweep(args):
    base = Path(args.base).resolve()
    if not (base / "cache/COMPLETE.json").exists():
        raise ValueError("Full feature cache must be complete before launching training")
    lock_stream = (base / "sweep.lock").open("a")
    try:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("Another sweep supervisor is already active") from None
    inventory = gpu_inventory()
    if args.gpus:
        gpus = [int(value) for value in args.gpus.split(",")]
        if len(set(gpus)) != len(gpus) or len(gpus) > 2:
            raise ValueError("Choose at most two distinct GPUs")
    else:
        candidates = [gpu for gpu in inventory
                      if gpu["free"] >= 9000 and gpu["utilization"] < 80]
        gpus = [gpu["index"] for gpu in sorted(candidates, key=lambda gpu: gpu["free"],
                                               reverse=True)[:2]]
    if not gpus:
        raise RuntimeError("No GPU currently meets the memory/headroom policy")
    configurations = experiment_matrix()
    policy = {
        "screen_epochs": args.screen_epochs, "confirm_epochs": args.confirm_epochs,
        "max_concurrent_jobs": 2, "gpus": gpus, "memory_fraction": args.memory_fraction,
        "mask_batch": args.mask_batch, "detector_batch": args.detector_batch,
        "learning_rate": args.lr, "seed": 42, "selection": "validation AP only",
        "promotion": "best mask plus all matched fusion controls; best detector plus matched controls",
        "experiments": [asdict(configuration) for configuration in configurations],
        "source_sha256": {path.name: file_digest(path) for path in Path(__file__).parent.glob("*.py")},
    }
    policy_file = base / "sweep_policy.json"
    if policy_file.exists():
        existing = json.loads(policy_file.read_text())
        if {key: value for key, value in existing.items() if key != "gpus"} != {
            key: value for key, value in policy.items() if key != "gpus"
        }:
            raise ValueError("Sweep policy or source changed; use a new versioned run directory")
    else:
        write_json(policy_file, policy)
    write_json(base / "sweep_status.json", {"state": "screening", "pid": os.getpid(), "gpus": gpus})
    masks = [configuration.name for configuration in configurations if configuration.family == "mask"]
    detectors = [configuration.name for configuration in configurations if configuration.family == "detector"]
    ordered = []
    for index in range(max(len(masks), len(detectors))):
        if index < len(masks):
            ordered.append(masks[index])
        if index < len(detectors):
            ordered.append(detectors[index])
    screening = run_phase(args, "screen", ordered, args.screen_epochs, gpus)
    if len(screening) != len(configurations):
        write_json(base / "sweep_status.json", {"state": "incomplete_screening",
                                                "completed": len(screening), "expected": len(configurations)})
        raise RuntimeError("Some screen jobs failed or lacked resources; inspect their logs before promotion")
    selected = promoted_experiments(screening)
    write_json(base / "promotion.json", {"selected": selected, "selection_metric": "validation AP",
                                         "test_scores_used": False})
    print("PROMOTED", json.dumps(selected), flush=True)
    write_json(base / "sweep_status.json", {"state": "confirmation", "pid": os.getpid(),
                                            "selected": selected, "gpus": gpus})
    confirmed = run_phase(args, "confirm", selected, args.confirm_epochs, gpus)
    state = "completed" if len(confirmed) == len(selected) else "incomplete_confirmation"
    write_json(base / "sweep_status.json", {"state": state, "screen_completed": len(screening),
                                            "confirm_completed": len(confirmed), "confirm_expected": len(selected)})
    summarize(base)
    print("SWEEP_FINISHED", state, flush=True)
    if state != "completed":
        raise RuntimeError("Some confirmation jobs did not finish")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--gpus", default="")
    parser.add_argument("--screen-epochs", type=int, default=4)
    parser.add_argument("--confirm-epochs", type=int, default=20)
    parser.add_argument("--mask-batch", type=int, default=32)
    parser.add_argument("--detector-batch", type=int, default=16)
    parser.add_argument("--memory-fraction", type=float, default=0.14)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--summarize", action="store_true")
    arguments = parser.parse_args()
    if arguments.summarize:
        print(json.dumps(summarize(Path(arguments.base)), indent=2))
    else:
        run_sweep(arguments)