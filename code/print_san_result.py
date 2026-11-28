"""Print SAN-DINO (SUIM semantic segmentation, pre-midsem work) results in
human-readable form, mirroring experiments/print_result.py used for the
underwater detection runs. Metrics are parsed from the training logs, plus
the run's config.json."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
WORK_DIRS = ROOT / "work_dirs"

NUM = r"([0-9]+(?:\.[0-9]+)?)%"


def parse(log_path):
    text = log_path.read_text(errors="replace")
    info = {"log": log_path.name, "work_dir": None, "fusion": None,
            "best_val": None, "test": None, "test_no_tta": None, "per_class": []}
    for line in text.splitlines():
        if line.startswith("Work dir:"):
            info["work_dir"] = line.split(":", 1)[1].strip().replace("work_dirs/", "")
        elif line.startswith("Fusion:"):
            info["fusion"] = line.split(":", 1)[1].strip()
    for match in re.finditer(r"Best val mIoU:\s*" + NUM, text):
        info["best_val"] = float(match.group(1))
    for match in re.finditer(r"Test mIoU \(no TTA\):\s*" + NUM, text):
        info["test_no_tta"] = float(match.group(1))
    for match in re.finditer(r"(?<!no TTA\):)Test mIoU:\s*" + NUM, text):
        info["test"] = float(match.group(1))
    for match in re.finditer(r"Test mIoU:\s*" + NUM, text):
        info["test"] = float(match.group(1))
    blocks = [m.start() for m in re.finditer(r"Per-class IoU:", text)]
    if blocks:
        tail = text[blocks[-1]:].splitlines()[1:]
        for line in tail:
            found = re.match(r"\s*([A-Za-z_]+)\s*:\s*" + NUM, line)
            if found:
                info["per_class"].append((found.group(1), float(found.group(2))))
            elif info["per_class"] and not line.strip():
                break
    return info


def config_of(name):
    path = WORK_DIRS / name / "config.json"
    return json.loads(path.read_text()) if path.exists() else {}


def show(info):
    config = config_of(info["work_dir"]) if info["work_dir"] else {}
    print(f"Run            : {info['work_dir']}")
    print(f"Task           : SUIM semantic segmentation (8 classes)")
    print(f"Fusion         : {config.get('fusion', info['fusion'])}")
    print(f"Epochs trained : {config.get('epochs', '?')}   "
          f"lr: {config.get('lr', '?')}   image: {config.get('img_size', '?')}   "
          f"frozen backbone: {config.get('unfreeze_last_n', 0) == 0}")
    if config.get("unfreeze_last_n"):
        print(f"Unfrozen blocks: last {config['unfreeze_last_n']} "
              f"(backbone lr x{config.get('backbone_lr_mult', '?')}), "
              f"class_weights={config.get('class_weights')}, patience={config.get('patience')}")
    print(f"Log            : logs/{info['log']}")
    print()
    print(f"Best val mIoU  : {info['best_val']:.2f}" if info["best_val"] is not None else "Best val mIoU  : --")
    if info["test_no_tta"] is not None:
        print(f"Test mIoU (no TTA): {info['test_no_tta']:.2f}")
    print(f"Test mIoU      : {info['test']:.2f}" if info["test"] is not None else "Test mIoU      : --")
    if info["per_class"]:
        print("Per-class test IoU:")
        for name, value in info["per_class"]:
            print(f"  {name:<15}: {value:5.2f}")
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", help="work_dir name, log file name, or 'all'")
    parser.add_argument("--all", action="store_true", help="summarise every SAN run")
    args = parser.parse_args()
    logs = sorted(LOGS.glob("sandino*.log"))
    infos = [parse(log) for log in logs]
    if args.all or args.run == "all" or args.run is None:
        print(f"{'run':42s} {'fusion':16s} {'ep':>4s} {'val':>6s} {'test':>6s} {'noTTA':>6s}")
        for info in infos:
            config = config_of(info["work_dir"]) if info["work_dir"] else {}
            fmt = lambda value: f"{value:6.2f}" if value is not None else "     -"  # noqa: E731
            print(f"{str(info['work_dir']):42s} {str(config.get('fusion', info['fusion'])):16s} "
                  f"{str(config.get('epochs', '?')):>4s} {fmt(info['best_val'])} "
                  f"{fmt(info['test'])} {fmt(info['test_no_tta'])}")
        return
    wanted = args.run
    for info in infos:
        names = {info["log"], info["log"][:-4], str(info["work_dir"])}
        if wanted in names or wanted.endswith(info["log"]):
            show(info)
            return
    raise SystemExit(f"Unknown run {wanted!r}. Try --all, or one of: "
                     + ", ".join(str(i['work_dir']) for i in infos))


if __name__ == "__main__":
    main()
