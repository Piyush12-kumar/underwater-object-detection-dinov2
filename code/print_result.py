"""Print one experiment's result.json in a readable form. Usage: print_result.py <result.json>"""
import json
import sys

result = json.load(open(sys.argv[1]))
test = result.get("test")
validation = result["validation"]
config = result["configuration"]["experiment"]

print(f"Experiment    : {config['name']}")
print(f"Family        : {config['family']}  (fusion={config['fusion']}, adapter={config['adapter']}, "
      f"head={config.get('head', 'fcos')}, text={config['text_classifier']}, balanced={config['balanced']})")
print(f"Epochs trained: {result['configuration']['epochs']}   Best epoch: {result['best_epoch']}")
print(f"Trainable params: {result['trainable_parameters']:,}")
print()
print(f"Validation AP : {validation['AP']:.2f}   AP50: {validation['AP50']:.2f}")
if test:
    print(f"Test AP       : {test['AP']:.2f}   AP50: {test['AP50']:.2f}   AP75: {test['AP75']:.2f}")
    print(f"Test AP small/medium/large: {test['AP_small']:.2f} / {test['AP_medium']:.2f} / {test['AP_large']:.2f}")
    print("Per-class test AP / AP50:")
    for name, metrics in test["per_class"].items():
        print(f"  {name:12s}: {metrics['AP']:.2f} / {metrics['AP50']:.2f}")
else:
    print("Test          : not evaluated for this run")
