import math
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from uw_model import GatedHeadFusion, UWTalk2DINO


class DataTests(unittest.TestCase):
    def test_split_is_reproducible_and_disjoint(self):
        from uw_cache import split_ids
        train, validation = split_ids(list(range(100)))
        self.assertEqual((train, validation), split_ids(list(reversed(range(100)))))
        self.assertEqual(len(validation), 10)
        self.assertFalse(set(train) & set(validation))
        self.assertEqual(set(train) | set(validation), set(range(100)))

    def test_boxes_keep_instances_and_flip_consistently(self):
        from uw_cache import box_masks, box_targets
        annotations = [
            {"bbox": [10, 20, 20, 20], "category_id": 1},
            {"bbox": [30, 20, 10, 20], "category_id": 1},
        ]
        original = box_targets(annotations, {1: 0}, 100, 100, 100)
        flipped = box_targets(annotations, {1: 0}, 100, 100, 100, True)
        self.assertEqual(len(original["boxes"]), 2)
        torch.testing.assert_close(flipped["boxes"][0], torch.tensor([70., 20., 90., 40.]))
        torch.testing.assert_close(box_masks(flipped, 10, 100),
                                   box_masks(original, 10, 100).flip(-1))

    def test_empty_and_invalid_boxes(self):
        from uw_cache import box_masks, box_targets
        target = box_targets([{"bbox": [110, 0, 2, 2], "category_id": 1}],
                             {1: 0}, 100, 100, 448)
        self.assertEqual(target["boxes"].shape, (0, 4))
        self.assertEqual(target["labels"].dtype, torch.int64)
        self.assertEqual(float(box_masks(target, 32, 448).sum()), 0)


class EvaluationTests(unittest.TestCase):
    def test_perfect_and_empty_coco_predictions(self):
        from train_uw_experiment import coco_metrics
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "annotations.json"
            dataset = {
                "images": [{"id": 1, "width": 100, "height": 100}],
                "categories": [{"id": 7, "name": "test"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 7,
                                 "bbox": [10, 20, 30, 40], "area": 1200, "iscrowd": 0}],
            }
            with path.open("w") as stream:
                json.dump(dataset, stream)
            prediction = {"image_id": 1, "category_id": 7,
                          "bbox": [10, 20, 30, 40], "score": 0.9}
            self.assertAlmostEqual(coco_metrics(path, [1], [prediction])["AP"], 100)
            self.assertEqual(coco_metrics(path, [1], [])["AP"], 0)
            from pycocotools.coco import COCO
            ground_truth = COCO(str(path))
            self.assertAlmostEqual(coco_metrics(ground_truth, [1], [prediction])["AP"], 100)
            self.assertEqual(coco_metrics(ground_truth, [1], [])["AP"], 0)

    def test_detector_coordinate_conversion_and_category_mapping(self):
        from train_uw_experiment import detector_records
        prediction = {"boxes": torch.tensor([[44.8, 89.6, 224., 313.6]]),
                      "scores": torch.tensor([0.9]), "labels": torch.tensor([0])}
        records = detector_records([prediction], [123], [(100, 200)], 448, [9])
        self.assertEqual(records[0]["image_id"], 123)
        self.assertEqual(records[0]["category_id"], 9)
        torch.testing.assert_close(torch.tensor(records[0]["bbox"]), torch.tensor([20., 20., 80., 50.]))


class HeadTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.features = torch.randn(2, 1024, 768)
        self.targets = [
            {"boxes": torch.tensor([[10., 20., 60., 90.], [200., 200., 240., 230.]]),
             "labels": torch.tensor([0, 3])},
            {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.int64)},
        ]

    def _build(self, head):
        from uw_experiments import Experiment, CachedPyramid
        from uw_heads import CachedDETR, CachedSSD
        configuration = Experiment("test", family="detector", pyramid=True, head=head)
        if head == "ssd":
            return CachedSSD(configuration, CachedPyramid(True), torch.nn.Identity(), 4, 448)
        backbone = CachedPyramid(True, channels=256, scales=(1, 0.5, 0.25, 0.125))
        return CachedDETR(configuration, backbone, torch.nn.Identity(), 4, 448, queries=50,
                          encoder_layers=1, decoder_layers=2)

    def _check_predictions(self, predictions):
        self.assertEqual(len(predictions), 2)
        for prediction in predictions:
            self.assertLessEqual(len(prediction["boxes"]), 100)
            self.assertTrue(torch.isfinite(prediction["boxes"]).all())
            if len(prediction["boxes"]):
                self.assertGreaterEqual(float(prediction["boxes"].min()), 0)
                self.assertLessEqual(float(prediction["boxes"].max()), 448)
            if len(prediction["labels"]):
                self.assertGreaterEqual(int(prediction["labels"].min()), 0)
                self.assertLessEqual(int(prediction["labels"].max()), 3)

    def test_heads_train_and_predict_in_detector_format(self):
        for head in ("ssd", "detr"):
            with self.subTest(head=head):
                model = self._build(head).train()
                losses = model(self.features, None, self.targets)
                total = sum(losses.values())
                self.assertTrue(torch.isfinite(total))
                total.backward()
                model.eval()
                with torch.no_grad():
                    self._check_predictions(model(self.features, None))

    def test_isolation_mask_heads_train_on_matching_grids(self):
        from uw_cache import box_masks
        from uw_experiments import CachedDenseMask, isolation_experiments
        for configuration in isolation_experiments():
            with self.subTest(name=configuration.name):
                model = CachedDenseMask(configuration, 4).train()
                logits = model(self.features, None)
                expected = 32 if configuration.head == "linear" else 64
                self.assertEqual(tuple(logits.shape), (2, 4, expected, expected))
                masks = torch.stack([box_masks(target, expected, 448) for target in self.targets])
                total = sum(model.loss(logits, masks).values())
                self.assertTrue(torch.isfinite(total))
                total.backward()
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                if configuration.head == "linear":
                    self.assertEqual(trainable, 768 * 4 + 4)

    def test_ssd_reserves_background_label(self):
        model = self._build("ssd").train()
        seen = {}

        def capture(images, targets=None):
            seen["labels"] = [target["labels"].tolist() for target in targets]
            return {}
        model.detector.forward = capture
        model(self.features, None, self.targets)
        self.assertEqual(seen["labels"], [[1, 4], []])
        self.assertEqual(self.targets[0]["labels"].tolist(), [0, 3])

    def test_hungarian_matcher_recovers_permutation(self):
        from uw_heads import HungarianMatcher
        target_boxes = torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.7, 0.6, 0.2, 0.3], [0.5, 0.5, 0.4, 0.4]])
        order = torch.tensor([2, 0, 1])
        boxes = torch.cat([target_boxes[order], torch.tensor([[0.9, 0.9, 0.05, 0.05]])]).unsqueeze(0)
        labels = torch.tensor([1, 2, 3])
        logits = torch.full((1, 4, 4), -6.0)
        logits[0, torch.arange(3), labels[order]] = 6.0
        rows, columns = HungarianMatcher()(logits, boxes, [{"labels": labels, "boxes": target_boxes}])[0]
        assignment = dict(zip(rows.tolist(), columns.tolist()))
        self.assertEqual(assignment, {0: 2, 1: 0, 2: 1})

    def test_detr_box_losses_vanish_for_exact_boxes(self):
        from uw_heads import detr_losses
        target = {"labels": torch.tensor([1]), "boxes": torch.tensor([[0.4, 0.5, 0.2, 0.1]])}
        boxes = torch.tensor([[[0.4, 0.5, 0.2, 0.1], [0.8, 0.8, 0.1, 0.1]]])
        matches = [(torch.tensor([0]), torch.tensor([0]))]
        _, l1, giou = detr_losses(torch.zeros(1, 2, 4), boxes, [target], matches, 4)
        self.assertAlmostEqual(float(l1), 0.0, places=6)
        self.assertAlmostEqual(float(giou), 0.0, places=6)

    def test_detr_postprocess_converts_to_pixel_corners(self):
        model = self._build("detr")
        logits = torch.full((1, 50, 4), -9.0)
        logits[0, 7, 2] = 9.0
        boxes = torch.full((1, 50, 4), 0.1)
        boxes[0, 7] = torch.tensor([0.5, 0.25, 0.2, 0.1])
        prediction = model.postprocess(logits, boxes)[0]
        self.assertEqual(int(prediction["labels"][0]), 2)
        torch.testing.assert_close(prediction["boxes"][0], torch.tensor([179.2, 89.6, 268.8, 134.4]))


class SweepTests(unittest.TestCase):
    def test_inventory_keeps_physical_gpu_uuid(self):
        from run_uw_sweep import gpu_inventory
        response = SimpleNamespace(stdout="2, GPU-physical-two, 23002, 32768, 0\n")
        with patch("run_uw_sweep.subprocess.run", return_value=response):
            inventory = gpu_inventory()
        self.assertEqual(inventory[0], {"index": 2, "uuid": "GPU-physical-two",
                                       "free": 23002, "total": 32768, "utilization": 0})

    def test_worker_uses_uuid_not_cuda_ordinal(self):
        from run_uw_sweep import run_phase
        with tempfile.TemporaryDirectory() as directory:
            arguments = SimpleNamespace(base=directory, memory_fraction=0.14,
                                        detector_batch=16, mask_batch=32, lr=3e-4)
            available = [{"index": 2, "uuid": "GPU-physical-two", "free": 23002,
                          "total": 32768, "utilization": 0}]
            with patch("run_uw_sweep.gpu_inventory", return_value=available):
                with patch("run_uw_sweep.subprocess.Popen") as launch:
                    launch.return_value.pid = 123
                    launch.return_value.wait.return_value = 1
                    run_phase(arguments, "screen", ["mask_test"], 4, [2])
            environment = launch.call_args.kwargs["env"]
            self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "GPU-physical-two")
            self.assertEqual(environment["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")

    def test_suite_runner_launches_every_run_with_its_own_recipe(self):
        import run_head_sweep
        from uw_experiments import all_experiments
        known = {configuration.name for configuration in all_experiments()}
        for suite, runs in run_head_sweep.SUITES.items():
            self.assertTrue(set(runs) <= known, suite)
        gpu = {"index": 4, "uuid": "GPU-four", "free": 40000, "total": 40960, "utilization": 0}
        with tempfile.TemporaryDirectory() as directory:
            argv = ["run_head_sweep.py", "--suite", "isolation", "--base", directory, "--gpus", "4"]
            with patch("sys.argv", argv), patch("run_head_sweep.gpu_inventory", return_value=[gpu]), \
                    patch("run_head_sweep.subprocess.Popen") as launch:
                launch.return_value.pid = 1
                launch.return_value.wait.return_value = 1
                run_head_sweep.main()
            launched = {}
            for call in launch.call_args_list:
                command = call.args[0]
                launched[command[command.index("--experiment") + 1]] = command
                self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-four")
            self.assertEqual(set(launched), set(run_head_sweep.SUITES["isolation"]))
            for name, (epochs, batch, *_rest) in run_head_sweep.SUITES["isolation"].items():
                command = launched[name]
                self.assertEqual(command[command.index("--epochs") + 1], str(epochs))
                self.assertEqual(command[command.index("--batch-size") + 1], str(batch))
            self.assertTrue((Path(directory) / "isolation_status.json").exists())

    def test_unavailable_gpu_leaves_remaining_jobs_pending(self):
        from run_uw_sweep import run_phase
        with tempfile.TemporaryDirectory() as directory:
            arguments = SimpleNamespace(base=directory, memory_fraction=0.14)
            unavailable = [{"index": 5, "free": 50, "total": 40960, "utilization": 100}]
            with patch("run_uw_sweep.gpu_inventory", return_value=unavailable) as inventory:
                with patch("run_uw_sweep.subprocess.Popen") as launch:
                    results = run_phase(arguments, "screen", ["first", "second", "third"], 4, [5])
            self.assertEqual(results, [])
            inventory.assert_called_once()
            launch.assert_not_called()
            statuses = json.loads((Path(directory) / "screen_status.json").read_text())
            self.assertEqual(statuses["first"]["state"], "pending")
            self.assertEqual(statuses["second"], "pending")
            self.assertEqual(statuses["third"], "pending")

    def test_promotion_uses_validation_not_test(self):
        from dataclasses import asdict
        from run_uw_sweep import promoted_experiments
        from uw_experiments import experiment_matrix
        configurations = {configuration.name: configuration for configuration in experiment_matrix()}
        results = []
        for name, validation, test in [
            ("mask_gated_frozen_bce", 10, 1),
            ("mask_gated_adapter_focal", 5, 99),
            ("det_pyramid_text_gated_balanced_adapter", 20, 1),
            ("det_single_linear", 2, 99),
        ]:
            results.append({"configuration": {"experiment": asdict(configurations[name])},
                            "validation": {"AP": validation}, "test": {"AP": test}})
        selected = promoted_experiments(results)
        self.assertIn("mask_none_frozen_bce", selected)
        self.assertIn("mask_hard_frozen_bce", selected)
        self.assertNotIn("mask_gated_adapter_focal", selected)
        self.assertIn("det_pyramid_text_gated_balanced_adapter", selected)
        self.assertIn("det_pyramid_text_gated_balanced", selected)
        self.assertNotIn("det_single_linear", selected)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_patch_attention_uses_one_spatial_softmax(self):
        cached = torch.randn(2, 7, 24) * 3
        model = SimpleNamespace(
            _attn={"qkv": cached}, num_heads=2, dino_dim=8, num_global=2
        )
        actual = UWTalk2DINO._attention_maps(model, 7)
        projected = cached.reshape(2, 7, 3, 2, 4).permute(2, 0, 3, 1, 4)
        logits = projected[0][:, :, :1] @ projected[1].transpose(-2, -1)
        expected = (logits[:, :, 0, 2:] / math.sqrt(4)).softmax(dim=-1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual.sum(dim=-1), torch.ones(2, 2))
        self.assertGreater(float(actual.max()), 0.5)

    def test_saturated_gates_stay_normalized_and_differentiable(self):
        fusion = GatedHeadFusion(dim=8, num_heads=3, gate_dim=4)
        with torch.no_grad():
            fusion.gate_proj.weight.zero_()
            fusion.gate_proj.bias.fill_(-1000)
        heads = torch.randn(2, 3, 8)
        maps = torch.randn(2, 3, 9).softmax(dim=-1)
        text = torch.randn(4, 8)
        prior, gates = fusion(heads, maps, text)
        torch.testing.assert_close(gates.sum(dim=-1), torch.ones(2, 4))
        torch.testing.assert_close(prior.sum(dim=-1), torch.ones(2, 4))
        (prior * torch.randn_like(prior)).sum().backward()
        for name, parameter in fusion.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all().item(), name)
        self.assertGreater(float(fusion.q_proj.weight.grad.abs().sum()), 0)

    def test_log_space_gates_match_normalized_product(self):
        fusion = GatedHeadFusion(dim=8, num_heads=3, gate_dim=4)
        heads = torch.randn(2, 3, 8)
        maps = torch.randn(2, 3, 9).softmax(dim=-1)
        text = torch.randn(4, 8)
        _, actual = fusion(heads, maps, text)
        queries = fusion.q_proj(text)
        keys = fusion.k_proj(heads)
        scores = torch.einsum("mg,bng->bmn", queries, keys) * fusion.scale * fusion.tau
        distances = 1 - torch.einsum(
            "mg,bng->bmn", F.normalize(queries, dim=-1), F.normalize(keys, dim=-1)
        )
        scores = scores - fusion.beta * distances
        query_pairs = queries[None, :, None].expand(2, 4, 3, 4)
        key_pairs = keys[:, None].expand(2, 4, 3, 4)
        sigmoid_gates = fusion.gate_proj(
            torch.cat([query_pairs, key_pairs], dim=-1)
        ).squeeze(-1).sigmoid()
        expected = scores.softmax(dim=-1) * sigmoid_gates
        expected = expected / expected.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()