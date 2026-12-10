import unittest

import numpy as np
import torch

from highway_fm.data.buffer import Buffer
from highway_fm.evaluation.plan_with_reward import cem_planner, predict_trajectory
from highway_fm.models.forward_model import ForwardModel as BaseDetFM
from highway_fm.models.forward_model_latent import ForwardModel as LatentFM
from highway_fm.models.forward_model_latent_with_reward import ForwardModel as LatentRewardFM
from highway_fm.models.forward_model_latent_with_reward_unet import ForwardModel as UNetFM
from highway_fm.models.forward_model_with_done import ForwardModel as DoneFM
from highway_fm.utils.training import get_lr, grad_norm


def _dummy_sample(batch_size: int = 2, seq_len: int = 12) -> dict:
    return {
        "states": torch.randn(batch_size, seq_len, 5),
        "images": torch.rand(batch_size, seq_len, 3, 64, 288),
        "actions": torch.randint(0, 5, (batch_size, seq_len)),
        "done": torch.zeros(batch_size, seq_len, dtype=torch.bool),
        "reward": torch.rand(batch_size, seq_len),
    }


class TestModelsAndPlanner(unittest.TestCase):
    def test_grad_norm_handles_none_grads(self):
        lin = torch.nn.Linear(4, 2)
        self.assertEqual(float(grad_norm(lin).item()), 0.0)
        lin(torch.randn(2, 4)).sum().backward()
        self.assertGreater(float(grad_norm(lin).item()), 0.0)

    def test_get_lr_schedule(self):
        lr0 = get_lr(0, warmup_iters=10, lr_decay_iters=100, learning_rate=1e-3, min_lr=1e-4)
        lr10 = get_lr(10, warmup_iters=10, lr_decay_iters=100, learning_rate=1e-3, min_lr=1e-4)
        lr100 = get_lr(100, warmup_iters=10, lr_decay_iters=100, learning_rate=1e-3, min_lr=1e-4)
        self.assertAlmostEqual(lr0, 0.0)
        self.assertAlmostEqual(lr10, 1e-3)
        self.assertAlmostEqual(lr100, 1e-4)

    def test_buffer(self):
        buf = Buffer(max_size=3)
        for i in range(5):
            buf.add(i)
        self.assertEqual(buf.count(), 3)
        self.assertEqual(len(buf.sample(2)), 2)

    def test_deterministic_models_forward_and_inference(self):
        sample = _dummy_sample(batch_size=2, seq_len=8)
        m1 = BaseDetFM()
        p_img, p_st, g_img, g_st = m1(sample)
        self.assertEqual(p_img.shape, (2, 5, 3, 64, 288))
        self.assertEqual(p_st.shape, (2, 5, 5))
        inf_img, inf_st = m1.inference(sample, action=1, n_steps=4)
        self.assertEqual(inf_img.shape, (2, 4, 3, 64, 288))

        m2 = DoneFM()
        p_img, p_st, p_done, g_img, g_st, g_done = m2(sample)
        self.assertEqual(p_done.shape, (2, 5, 1))
        inf_img, inf_st, inf_done = m2.inference(sample, action=None, n_steps=4)
        self.assertEqual(inf_done.shape, (2, 4, 1))

    def test_latent_models_teacher_forcing_and_autoregressive(self):
        sample = _dummy_sample(batch_size=2, seq_len=10)
        for cls in (LatentFM, LatentRewardFM, UNetFM):
            model = cls()
            for ar in (False, True):
                (p_img, p_st, p_done, p_rew), kld = model(
                    sample, n_steps=4, start_idx=1, latent_dropout=0.0, autoregressive=ar
                )
                self.assertEqual(p_img.shape, (2, 4, 3, 64, 288))
                self.assertEqual(p_st.shape, (2, 4, 5))
                self.assertEqual(p_done.shape, (2, 4, 1))
                self.assertEqual(p_rew.shape, (2, 4, 1))
                self.assertGreaterEqual(float(kld.item()), 0.0)

            inf_img, inf_st, inf_done, inf_rew = model.inference(sample, action=None, n_steps=5)
            self.assertEqual(inf_img.shape, (2, 5, 3, 64, 288))
            self.assertEqual(inf_rew.shape, (2, 5, 1))

    def test_cem_planner_and_predict_trajectory(self):
        model = UNetFM().eval()
        states = torch.randn(1, 3, 5)
        images = torch.rand(1, 3, 3, 64, 288)
        actions = torch.randint(0, 5, (3, 4))
        p_img, p_st, p_done, p_rew = predict_trajectory(
            states.expand(4, -1, -1),
            images.expand(4, -1, -1, -1, -1),
            actions,
            model,
            action_repeat=2,
        )
        self.assertEqual(p_img.shape, (4, 6, 3, 64, 288))
        self.assertEqual(p_rew.shape, (4, 6, 1))

        best_action = cem_planner(
            model, states, images, action_size=5, action_repeat=2, horizon=3, population=10, selection=3, iterations=2
        )
        self.assertIn(best_action, range(5))

    def test_unet_all_vehicles_state_dim_25(self):
        model = UNetFM(state_dim=25).eval()
        sample = {
            "states": torch.randn(2, 10, 25),
            "images": torch.rand(2, 10, 3, 64, 288),
            "actions": torch.randint(0, 5, (2, 10)),
            "done": torch.zeros(2, 10, dtype=torch.bool),
            "reward": torch.rand(2, 10),
        }
        (p_img, p_st, p_done, p_rew), kld = model(
            sample, n_steps=4, start_idx=0, latent_dropout=0.0, autoregressive=True
        )
        self.assertEqual(p_st.shape, (2, 4, 25))
        self.assertEqual(p_img.shape, (2, 4, 3, 64, 288))
        best_action = cem_planner(
            model, sample["states"][:1, :3], sample["images"][:1, :3],
            action_size=5, action_repeat=2, horizon=3, population=10, selection=3, iterations=2,
        )
        self.assertIn(best_action, range(5))


if __name__ == "__main__":
    unittest.main()
