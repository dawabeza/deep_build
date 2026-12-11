from deep_build.tensor import Tensor
import numpy as np


def top_k(logits, k, dim):
    sorted_index = np.argsort(logits, axis=dim, descending=True)
    topk_indices = np.take(sorted_index, indices=range(k), axis=dim)
    values = np.take_along_axis(logits, topk_indices, dim)
    return values, topk_indices

def multinomial(probs, num_samples):
    rng = np.random.default_rng()
    counts = rng.multinomial(n=num_samples, pvals=probs)
    return np.argmax(counts, axis=-1, keepdims=True)