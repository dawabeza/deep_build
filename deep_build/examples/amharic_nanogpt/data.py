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

    

class DataLoader:
    def __init__(
        self,
        dataset,
        batch_size=64,
        shuffle=True,
        drop_last=False,
        random_state=None
    ):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

        self.rng = np.random.default_rng(random_state)

    def __len__(self):
        n = len(self.dataset)

        if self.drop_last:
            return n // self.batch_size
        
        #here minus 1 is here a trick to avoid additional if condition
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        # Generate sample indices
        indices = np.arange(len(self.dataset))

        # Shuffle indices if required
        if self.shuffle:
            self.rng.shuffle(indices)

        # Yield batches
        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start:start + self.batch_size]

            # Handle incomplete final batch
            if self.drop_last and len(batch_indices) < self.batch_size:
                break

            # Retrieve samples
            samples = [
                self.dataset[idx]
                for idx in batch_indices
            ]

            # Separate inputs and targets
            X, Y = zip(*samples)

            #Stack into batches
            X = np.stack(X)
            Y = np.stack(Y)

            yield X, Y