"""Read-only report: flattens every result.json (validation + test, all metrics,
per-class AP/AP50) across the main sweep and the head comparison into one CSV.
Does not modify any training file."""
import csv
import json
from pathlib import Path

HOME = Path.home()
BATCHES = [
    ("main_sweep_screen_4ep", HOME / "marine/UW-Talk2DINO/experiments/20261009_v1_recovery2/screen"),
    ("main_sweep_confirm_20ep", HOME / "marine/UW-Talk2DINO/experiments/20261009_v1_recovery2/confirm"),
    ("head_comparison", HOME / "marine/UW-Talk2DINO/experiments/20261104_heads/runs"),
]
METRIC_KEYS = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
               "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
CLASSES = ["holothurian", "echinus", "scallop", "starfish"]

rows = []
for batch_name, directory in BATCHES:
    if not directory.exists():
        continue
    for run_dir in sorted(directory.iterdir()):
        result_file = run_dir / "result.json"
        if not result_file.exists():
            continue
        result = json.loads(result_file.read_text())
        experiment = result["configuration"]["experiment"]
        row = {
            "batch": batch_name, "experiment": experiment["name"], "family": experiment["family"],
            "epochs": result["configuration"]["epochs"], "best_epoch": result["best_epoch"],
            "selected_threshold": result["threshold"], "trainable_parameters": result["trainable_parameters"],
        }
        for split in ("validation", "test"):
            metrics = result.get(split)
            if metrics is None:
                continue
            for key in METRIC_KEYS:
                row[f"{split}_{key}"] = metrics.get(key)
            for class_name in CLASSES:
                per_class = metrics.get("per_class", {}).get(class_name, {})
                row[f"{split}_{class_name}_AP"] = per_class.get("AP")
                row[f"{split}_{class_name}_AP50"] = per_class.get("AP50")
        rows.append(row)

if not rows:
    raise SystemExit("No result.json files found; check the batch paths above")

fieldnames = list(rows[0])
for row in rows[1:]:
    for key in row:
        if key not in fieldnames:
            fieldnames.append(key)

output = HOME / "marine/UW-Talk2DINO/experiments/full_metrics.csv"
with output.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
print("WROTE", output, "rows:", len(rows), "columns:", len(fieldnames))
