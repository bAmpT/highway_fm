import os
import pickle
import sys
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from highway_fm.data.dataset import (
    LMDBSampleWriter,
    Sample,
    SampleDataset,
    convert_npz_to_lmdb,
)


class TestSampleDatasetLMDB(unittest.TestCase):
    def _make_sample(self, with_reward: bool = True) -> Sample:
        t = 20
        return Sample(
            states=np.random.randn(t, 5, 5).astype(np.float32),
            images=np.random.randint(0, 255, size=(t, 128, 576, 3), dtype=np.uint8),
            actions=np.random.randint(0, 5, size=(t,), dtype=np.int64),
            speeds=np.random.rand(t).astype(np.float64),
            done=np.zeros(t, dtype=bool),
            reward=np.random.rand(t).astype(np.float64) if with_reward else None,
        )

    def test_write_and_read_lmdb_with_dataloader_workers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lmdb_path = os.path.join(tmpdir, "test.lmdb")
            with LMDBSampleWriter(lmdb_path, map_size=256 * 1024**2, commit_interval=2) as writer:
                for i in range(4):
                    writer.put(self._make_sample(with_reward=(i % 2 == 0)))

            dataset = SampleDataset(lmdb_path, image_size=(128, 576))
            self.assertEqual(len(dataset), 4)

            item = dataset[0]
            self.assertEqual(item["states"].shape, (20, 5))
            self.assertEqual(item["images"].shape, (20, 3, 64, 288))
            self.assertEqual(item["actions"].shape, (20,))
            self.assertEqual(item["speeds"].shape, (20,))
            self.assertEqual(item["done"].shape, (20,))
            self.assertEqual(item["reward"].shape, (20,))

            # Missing reward in legacy samples should fall back to zeros.
            item_no_reward = dataset[1]
            self.assertTrue(np.all(item_no_reward["reward"] == 0.0))

            # Verify multiprocessing DataLoader works with num_workers > 0.
            loader = DataLoader(dataset, batch_size=2, num_workers=2, shuffle=True)
            batches = list(loader)
            self.assertEqual(len(batches), 2)
            self.assertEqual(batches[0]["images"].shape, (2, 20, 3, 64, 288))
            dataset.close()

    def test_convert_npz_to_lmdb(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            npz_dir = os.path.join(tmpdir, "npz")
            lmdb_path = os.path.join(tmpdir, "out.lmdb")
            os.makedirs(npz_dir, exist_ok=True)

            for i in range(3):
                sample = self._make_sample(with_reward=True)
                np.savez_compressed(os.path.join(npz_dir, f"sample_{i:04d}.npz"), sample=sample)

            count = convert_npz_to_lmdb(npz_dir, lmdb_path, map_size=256 * 1024**2)
            self.assertEqual(count, 3)

            dataset = SampleDataset(lmdb_path)
            self.assertEqual(len(dataset), 3)
            self.assertEqual(dataset[2]["images"].shape, (20, 3, 64, 288))
            dataset.close()

    def test_pickle_dataset_is_safe(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lmdb_path = os.path.join(tmpdir, "test.lmdb")
            with LMDBSampleWriter(lmdb_path, map_size=128 * 1024**2) as writer:
                writer.put(self._make_sample())

            dataset = SampleDataset(lmdb_path)
            _ = dataset[0]  # opens self.env
            self.assertIsNotNone(dataset.env)
            dumped = pickle.dumps(dataset)
            restored = pickle.loads(dumped)
            self.assertIsNone(restored.env)
            self.assertEqual(len(restored), 1)
            dataset.close()
            restored.close()

    def test_uncompressed_backward_compatibility(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            lmdb_path = os.path.join(tmpdir, "uncompressed.lmdb")
            with LMDBSampleWriter(lmdb_path, map_size=128 * 1024**2, compress_level=0) as writer:
                writer.put(self._make_sample())

            dataset = SampleDataset(lmdb_path)
            self.assertEqual(len(dataset), 1)
            self.assertEqual(dataset[0]["images"].shape, (20, 3, 64, 288))
            dataset.close()


if __name__ == "__main__":
    unittest.main()
