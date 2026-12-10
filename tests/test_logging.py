import csv
import json
import os
import tempfile
import unittest

import torch

from highway_fm.models.forward_model_latent_with_reward_unet import ForwardModel as UNetFM
from highway_fm.utils.logging import (
    RunLogger,
    compute_latent_and_action_metrics,
    compute_sharpness_metrics,
    save_rollout_visuals,
)


def _dummy_sample(batch_size: int = 2, seq_len: int = 18, state_dim: int = 5) -> dict:
    return {
        "states": torch.randn(batch_size, seq_len, state_dim),
        "images": torch.rand(batch_size, seq_len, 3, 64, 288),
        "actions": torch.randint(0, 5, (batch_size, seq_len)),
        "done": torch.zeros(batch_size, seq_len, dtype=torch.bool),
        "reward": torch.rand(batch_size, seq_len),
    }


class TestLoggingAndDiagnostics(unittest.TestCase):
    def test_compute_sharpness_metrics_identical_tensors(self):
        gt = torch.rand(2, 15, 3, 64, 288)
        metrics = compute_sharpness_metrics(gt, gt.clone(), steps=(0, 4, 9, 14))
        for step in (1, 5, 10, 15):
            self.assertIn(f"sharpness/lap_ratio_t{step}", metrics)
            self.assertIn(f"sharpness/psnr_t{step}", metrics)
            self.assertIn(f"sharpness/fg_iou_t{step}", metrics)
            self.assertIn(f"sharpness/car_iou_t{step}", metrics)
            self.assertAlmostEqual(metrics[f"sharpness/lap_ratio_t{step}"], 1.0, places=5)
            self.assertAlmostEqual(metrics[f"sharpness/fg_iou_t{step}"], 1.0, places=5)
            self.assertAlmostEqual(metrics[f"sharpness/car_iou_t{step}"], 1.0, places=5)

    def test_compute_latent_and_action_metrics_both_configs(self):
        device = torch.device("cpu")
        for state_dim, residual in ((5, True), (25, False)):
            model = UNetFM(state_dim=state_dim, residual_image=residual).to(device)
            model.train()
            sample = _dummy_sample(batch_size=1, seq_len=12, state_dim=state_dim)
            metrics = compute_latent_and_action_metrics(
                model, sample, device, n_z_samples=3, action_horizon=3
            )
            self.assertTrue(model.training)
            for key in (
                "latent/mu_mean",
                "latent/mu_std",
                "latent/mu_abs_max",
                "latent/post_std_mean",
                "latent/kld_val",
                "latent/norm_img",
                "latent/norm_state",
                "latent/norm_action",
                "latent/norm_latent_mu",
                "latent/norm_latent_prior",
                "latent/post_vs_zero_mae",
                "latent/across_z1_pixel_std",
                "latent/across_z01_pixel_std",
                "action/across_action_img_std",
                "action/across_action_state_std",
                "action/across_action_rew_std",
            ):
                self.assertIn(key, metrics)
                self.assertGreaterEqual(metrics[key], 0.0) if "mean" not in key else None

    def test_save_rollout_visuals_creates_three_pngs(self):
        device = torch.device("cpu")
        model = UNetFM(state_dim=5, residual_image=True).to(device)
        sample_1 = {k: v[0] for k, v in _dummy_sample(batch_size=1, seq_len=16, state_dim=5).items()}
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = save_rollout_visuals(model, sample_1, device, out_dir=tmpdir, tag="test_ep1")
            self.assertEqual(set(paths.keys()), {"gt_vs_pred", "multimodal_z", "actions"})
            for suffix, path in [
                ("_gt_vs_pred.png", paths["gt_vs_pred"]),
                ("_multimodal_z.png", paths["multimodal_z"]),
                ("_actions.png", paths["actions"]),
            ]:
                self.assertTrue(path.endswith(suffix))
                self.assertTrue(os.path.exists(path))
                self.assertGreater(os.path.getsize(path), 0)

    def test_run_logger_writes_config_jsonl_csv_and_curves(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = os.path.join(tmpdir, "run_001")
            logger = RunLogger(run_dir=run_dir, config={"epochs": 2, "lr": 1e-4}, use_wandb=False)
            logger.log_epoch(
                1,
                {
                    "train/loss": 0.5,
                    "val/loss": 0.4,
                    "val/sharpness/lap_ratio_t1": 0.25,
                    "latent/mu_std": 1.1,
                    "action/across_action_img_std": 0.02,
                    "val/reward_mae": 0.05,
                    "latent/norm_img": 50.0,
                },
            )
            logger.log_epoch(
                2,
                {
                    "train/loss": 0.3,
                    "val/loss": 0.25,
                    "val/sharpness/lap_ratio_t1": 0.4,
                    "latent/mu_std": 1.0,
                    "action/across_action_img_std": 0.03,
                    "val/reward_mae": 0.03,
                    "latent/norm_img": 51.0,
                    "extra_metric": 1.23,
                },
            )
            curves_path = logger.plot_curves()
            logger.close()

            self.assertTrue(os.path.exists(os.path.join(run_dir, "config.json")))
            self.assertTrue(os.path.exists(os.path.join(run_dir, "metrics.jsonl")))
            self.assertTrue(os.path.exists(os.path.join(run_dir, "metrics.csv")))
            self.assertTrue(os.path.exists(curves_path))

            with open(os.path.join(run_dir, "config.json"), "r", encoding="utf-8") as f:
                cfg = json.load(f)
            self.assertEqual(cfg["epochs"], 2)

            with open(os.path.join(run_dir, "metrics.jsonl"), "r", encoding="utf-8") as f:
                lines = [json.loads(line) for line in f]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[1]["extra_metric"], 1.23)

            with open(os.path.join(run_dir, "metrics.csv"), "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertIn("extra_metric", rows[1])


if __name__ == "__main__":
    unittest.main()
