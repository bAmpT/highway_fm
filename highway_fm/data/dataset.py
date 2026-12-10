import glob
import os
import pickle
import sys
import types
import zlib
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union

import lmdb
import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset


@dataclass
class Sample:
    states: np.ndarray
    images: np.ndarray
    actions: np.ndarray
    speeds: np.ndarray
    done: np.ndarray
    reward: Optional[np.ndarray] = None


def _sample_to_dict(sample: Union[Sample, Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    if isinstance(sample, dict):
        data = dict(sample)
    else:
        data = {
            "states": sample.states,
            "images": sample.images,
            "actions": sample.actions,
            "speeds": sample.speeds,
            "done": sample.done,
        }
        reward = getattr(sample, "reward", None)
        if reward is not None:
            data["reward"] = reward
    return data


_ZLIB_MAGIC = b"ZLIB"


def _serialize_sample(
    sample: Union[Sample, Dict[str, np.ndarray]],
    compress_level: int = 6,
) -> bytes:
    raw = pickle.dumps(_sample_to_dict(sample), protocol=pickle.HIGHEST_PROTOCOL)
    if compress_level > 0:
        return _ZLIB_MAGIC + zlib.compress(raw, level=compress_level)
    return raw


def _deserialize_sample(raw: bytes) -> Dict[str, np.ndarray]:
    if raw.startswith(_ZLIB_MAGIC):
        raw = zlib.decompress(raw[len(_ZLIB_MAGIC) :])
    return pickle.loads(raw)


class LMDBSampleWriter:
    """Context-managed writer for storing trajectory Samples in an LMDB database."""

    def __init__(
        self,
        path: str,
        map_size: int = 10 * 1024**3,
        commit_interval: int = 500,
        compress_level: int = 6,
    ) -> None:
        self.path = path
        self.map_size = map_size
        self.commit_interval = commit_interval
        self.compress_level = compress_level
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.env = lmdb.open(path, map_size=map_size)
        self.txn = self.env.begin(write=True)
        self.count = self._read_existing_len()

    def _read_existing_len(self) -> int:
        raw_len = self.txn.get(b"__len__")
        if raw_len is not None:
            return int(raw_len.decode("ascii"))
        return 0

    def put(self, sample: Union[Sample, Dict[str, np.ndarray]]) -> int:
        key = f"{self.count:08d}".encode("ascii")
        self.txn.put(key, _serialize_sample(sample, compress_level=self.compress_level))
        self.count += 1
        if self.count % self.commit_interval == 0:
            self.txn.put(b"__len__", str(self.count).encode("ascii"))
            self.txn.commit()
            self.txn = self.env.begin(write=True)
        return self.count - 1

    def close(self) -> None:
        if self.env is not None:
            if self.txn is not None:
                self.txn.put(b"__len__", str(self.count).encode("ascii"))
                self.txn.commit()
                self.txn = None
            self.env.sync()
            self.env.close()
            self.env = None

    def __enter__(self) -> "LMDBSampleWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class SampleDataset(Dataset):
    """PyTorch Dataset backed by an LMDB environment of trajectory samples."""

    def __init__(
        self,
        path: str,
        image_size: Tuple[int, int] = (128, 576),
        scale: int = 2,
        all_vehicles: bool = False,
    ) -> None:
        self.h, self.w = image_size
        self.scale = scale
        self.path = path
        self.all_vehicles = all_vehicles
        self.env: Optional[lmdb.Environment] = None

        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((self.h // scale, self.w // scale)),
            T.ToTensor(),
        ])

        # Read dataset length once without keeping the LMDB handle open across fork/pickle.
        tmp_env = lmdb.open(
            self.path,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        try:
            with tmp_env.begin(write=False) as txn:
                raw_len = txn.get(b"__len__")
                if raw_len is not None:
                    self._length = int(raw_len.decode("ascii"))
                else:
                    self._length = txn.stat()["entries"]
        finally:
            tmp_env.close()

    def _init_db(self) -> None:
        if self.env is None:
            self.env = lmdb.open(
                self.path,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
            )

    def __getitem__(self, index: int) -> Dict[str, Union[np.ndarray, torch.Tensor]]:
        if index < 0 or index >= self._length:
            raise IndexError(f"Index {index} out of range for dataset of length {self._length}")

        self._init_db()
        key = f"{index:08d}".encode("ascii")
        with self.env.begin(write=False) as txn:
            raw = txn.get(key)
        if raw is None:
            raise KeyError(f"Sample key {key!r} not found in LMDB database at {self.path}")

        data = _deserialize_sample(raw)
        images = torch.stack([self.transform(image) for image in data["images"]])
        reward = data.get("reward")
        if reward is None:
            reward = np.zeros(len(data["done"]), dtype=np.float64)

        raw_states = data["states"]
        if self.all_vehicles:
            states = raw_states.reshape(raw_states.shape[0], -1)
        else:
            states = raw_states[:, 0]

        return {
            "states": states,
            "images": images,
            "actions": data["actions"],
            "speeds": data["speeds"],
            "done": data["done"],
            "reward": reward,
        }

    def __len__(self) -> int:
        return self._length

    def __getstate__(self):
        state = self.__dict__.copy()
        state["env"] = None
        return state

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None

    def __del__(self) -> None:
        self.close()


def _register_legacy_dataset_shim() -> None:
    """Allow loading legacy .npz files that pickled `dataset.Sample`."""
    if "dataset" not in sys.modules:
        shim = types.ModuleType("dataset")
        shim.Sample = Sample
        sys.modules["dataset"] = shim


def convert_npz_to_lmdb(
    npz_dir: str,
    lmdb_path: str,
    map_size: int = 10 * 1024**3,
    commit_interval: int = 500,
    compress_level: int = 6,
) -> int:
    """Convert a directory of legacy .npz sample files into an LMDB database."""
    _register_legacy_dataset_shim()
    npz_files = sorted(glob.glob(os.path.join(npz_dir, "*.npz")))
    if not npz_files:
        raise FileNotFoundError(f"No .npz files found in {npz_dir}")

    with LMDBSampleWriter(
        lmdb_path,
        map_size=map_size,
        commit_interval=commit_interval,
        compress_level=compress_level,
    ) as writer:
        for file_path in npz_files:
            with np.load(file_path, allow_pickle=True) as npz:
                sample = npz["sample"].item()
            writer.put(sample)
        return writer.count


if __name__ == "__main__":
    dataset = SampleDataset("data/train.lmdb", image_size=(128, 576))
    loader = DataLoader(dataset, batch_size=2, pin_memory=True)

    for batch_ndx, sample in enumerate(loader):
        print(batch_ndx, sample["states"].shape)
        if batch_ndx >= 2:
            break
