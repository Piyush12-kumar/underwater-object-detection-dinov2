"""GPU sanity check: each new head must overfit 32 real images, plus speed/memory at full batch."""
import sys
import time

import torch

from train_uw_experiment import evaluate
from uw_cache import CachedDUO, collate_cached
from uw_experiments import build_experiment, head_experiments

CACHE = sys.argv[1]
SETTINGS = {"det_ssd": (1e-3, 0.01, 1.0, 800), "det_detr": (2e-4, 1e-4, 0.1, 1500)}

torch.manual_seed(0)
device = torch.device("cuda")
configurations = {configuration.name: configuration for configuration in head_experiments()}
subset = CachedDUO(CACHE, "train", augment=False)
subset.ids = subset.ids[:32]
full = CachedDUO(CACHE, "train", augment=True)
validation = CachedDUO(CACHE, "val")
batch = collate_cached([subset[index] for index in range(len(subset))])
features = batch["features"].to(device).float()
targets = [{key: value.to(device) for key, value in target.items()} for target in batch["targets"]]

for name, (lr, decay, clip, steps) in SETTINGS.items():
    model = build_experiment(configurations[name], CACHE).to(device).train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=decay)
    for step in range(steps):
        chosen = torch.randperm(32)[:8].tolist()
        losses = model(features[chosen], None, [targets[index] for index in chosen])
        loss = sum(losses.values())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
        optimizer.step()
        if step % 200 == 0 or step == steps - 1:
            print(name, "step", step, {key: round(float(value), 4) for key, value in losses.items()}, flush=True)
    metrics, _ = evaluate(model, subset, 8, device)
    print("OVERFIT", name, "AP", round(metrics["detector"]["AP"], 2), "AP50",
          round(metrics["detector"]["AP50"], 2), flush=True)

    model = build_experiment(configurations[name], CACHE).to(device).train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    loader = torch.utils.data.DataLoader(full, batch_size=16, shuffle=True, num_workers=2,
                                         collate_fn=collate_cached)
    torch.cuda.reset_peak_memory_stats()
    started = None
    for step, item in enumerate(loader):
        if step == 3:
            torch.cuda.synchronize()
            started = time.time()
        if step == 23:
            break
        losses = model(item["features"].to(device).float(), None,
                       [{key: value.to(device) for key, value in target.items()} for target in item["targets"]])
        optimizer.zero_grad(set_to_none=True)
        sum(losses.values()).backward()
        optimizer.step()
    torch.cuda.synchronize()
    per_step = (time.time() - started) / 20
    started = time.time()
    validation.ids = validation.ids[:160]
    evaluate(model, validation, 16, device)
    per_val_image = (time.time() - started) / 160
    validation.ids = CachedDUO(CACHE, "val").ids
    print("SPEED", name, "sec/step", round(per_step, 3), "train_min/epoch", round(per_step * 376 / 60, 2),
          "val_min/pass", round(per_val_image * 667 / 60, 2), "peak_GB",
          round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
    del model, optimizer
    torch.cuda.empty_cache()
print("CHECK_DONE")
