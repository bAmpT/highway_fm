from collections import deque
import random
from typing import Any, List, Optional


class Buffer:
    """Replay buffer for storing experiences and sampling batches for training."""

    def __init__(self, max_size: Optional[int] = None) -> None:
        self.buffer: deque = deque(maxlen=max_size)

    def add(self, sample: Any) -> None:
        self.buffer.append(sample)

    def sample(self, batch_size: int) -> List[Any]:
        if batch_size > len(self.buffer):
            raise ValueError(
                f"Cannot sample {batch_size} items from buffer of size {len(self.buffer)}"
            )
        return random.sample(self.buffer, batch_size)

    def count(self) -> int:
        return len(self.buffer)

    def __len__(self) -> int:
        return len(self.buffer)
