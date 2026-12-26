import numpy as np

class Dataset:
    def __init__(self, tokens, block_size):
        self.block_size = block_size
        self.tokens = tokens

        if len(self.tokens) <= block_size:
            raise ValueError(
                f"Dataset must contain more than {block_size} tokens. "
                f"Got {len(self.tokens)}."
            )

    def __len__(self):
        return len(self.tokens) - self.block_size

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError("Dataset index out of range")

        x = self.tokens[index : index + self.block_size]
        y = self.tokens[index + 1 : index + self.block_size + 1]

        return x, y


class Subset:
    def __init__(self, dataset, size, seed=None):
        if size < 0 or size > len(dataset):
            raise ValueError(
                f"size must be between 0 and {len(dataset)}, got {size}"
            )

        self.dataset = dataset
        self.size = size

        rng = np.random.default_rng(seed)
        self.indices = rng.permutation(len(dataset))[:size]

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]

    def __len__(self):
        return self.size


class DataLoader:
    def __init__(
        self,
        dataset,
        batch_size=32,
        shuffle=True,
        drop_last=False,
        seed=None,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        return DataLoaderIterator(self)

    def __len__(self):
        n = len(self.dataset)

        if self.drop_last:
            return n // self.batch_size

        return (n + self.batch_size - 1) // self.batch_size

    def state_dict(self):
        return {
            "rng_state": self.rng.bit_generator.state,
        }
    
    def load_state_dict(self, state):
        self.rng.bit_generator.state = state["rng_state"]



class DataLoaderIterator:
    def __init__(self, loader):
        self.loader = loader

        self.indices = np.arange(len(loader.dataset))

        if loader.shuffle:
            loader.rng.shuffle(self.indices)

        self.position = 0

    def __iter__(self):
        return self
    def __len__(self):
        remaining = len(self.indices) - self.position

        if self.loader.drop_last:
            return remaining // self.loader.batch_size

        return (remaining + self.loader.batch_size - 1) // self.loader.batch_size

    def __next__(self):
        if self.position >= len(self.indices):
            raise StopIteration

        start = self.position
        end = start + self.loader.batch_size

        batch_indices = self.indices[start:end]
    
        # Handle incomplete final batch
        if (
            self.loader.drop_last
            and len(batch_indices) < self.loader.batch_size
        ):
            self.position = len(self.indices)
            raise StopIteration

        # Advance position
        self.position = end

        # Retrieve samples
        samples = [
            self.loader.dataset[idx]
            for idx in batch_indices
        ]

        # Separate inputs and targets
        X, Y = zip(*samples)

        return np.stack(X), np.stack(Y)

    def state_dict(self):
        return {
            "indices": self.indices.copy(),
            "position": self.position,
            "rng_state": self.loader.rng.bit_generator.state,
        }

    def load_state_dict(self, state):
        self.indices = state["indices"].copy()
        self.position = state["position"]

        self.loader.rng.bit_generator.state = state["rng_state"]


