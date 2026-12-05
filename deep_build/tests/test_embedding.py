
import numpy as np
import pytest
import torch

from deep_build.nn.embedding import Embedding


def make_embedding(num_embeddings, embedding_dim):
    return Embedding(num_embeddings, embedding_dim)


def test_embedding_weight_shape():
    emb = make_embedding(10, 4)

    assert emb.weight.shape() == (10, 4)


def test_embedding_output_shape():
    emb = make_embedding(10, 4)

    indices = np.array([1, 3, 5])
    out = emb(indices)

    assert out.shape() == (3, 4)


def test_embedding_forward_values():
    emb = make_embedding(5, 3)

    weight = np.array([
        [1., 2., 3.],
        [4., 5., 6.],
        [7., 8., 9.],
        [10., 11., 12.],
        [13., 14., 15.]
    ])

    emb.weight.data[:] = weight

    indices = np.array([0, 2, 4])
    out = emb(indices)

    expected = weight[indices]

    np.testing.assert_allclose(
        out.numpy(),
        expected
    )


def test_embedding_2d_indices():
    emb = make_embedding(10, 3)

    weight = np.arange(30, dtype=np.float64).reshape(10, 3)
    emb.weight.data[:] = weight

    indices = np.array([
        [0, 1],
        [3, 5]
    ])

    out = emb(indices)

    assert out.shape() == (2, 2, 3)

    np.testing.assert_allclose(
        out.numpy(),
        weight[indices]
    )


def test_embedding_repeated_indices():
    emb = make_embedding(5, 2)

    weight = np.arange(10, dtype=np.float64).reshape(5, 2)
    emb.weight.data[:] = weight

    indices = np.array([1, 1, 3, 1])

    out = emb(indices)

    np.testing.assert_allclose(
        out.numpy(),
        weight[indices]
    )


def test_embedding_backward():
    emb = make_embedding(5, 3)

    indices = np.array([0, 2, 4])

    out = emb(indices)
    loss = out.sum()
    loss.backward()

    expected_grad = np.zeros((5, 3))
    expected_grad[0] = 1
    expected_grad[2] = 1
    expected_grad[4] = 1

    np.testing.assert_allclose(
        emb.weight.grad.numpy(),
        expected_grad
    )


def test_embedding_backward_repeated_indices():
    emb = make_embedding(5, 2)

    indices = np.array([1, 1, 3, 1])

    out = emb(indices)
    loss = out.sum()
    loss.backward()

    expected_grad = np.zeros((5, 2))
    expected_grad[1] = 3
    expected_grad[3] = 1

    np.testing.assert_allclose(
        emb.weight.grad.numpy(),
        expected_grad
    )


def test_embedding_backward_with_custom_gradient():
    emb = make_embedding(5, 2)

    indices = np.array([1, 3])

    out = emb(indices)

    upstream = np.array([
        [2., 3.],
        [4., 5.]
    ])

    loss = (out * upstream).sum()
    loss.backward()

    expected_grad = np.zeros((5, 2))
    expected_grad[1] = [2., 3.]
    expected_grad[3] = [4., 5.]

    np.testing.assert_allclose(
        emb.weight.grad.numpy(),
        expected_grad
    )


def test_embedding_matches_pytorch_forward():
    num_embeddings = 8
    embedding_dim = 4

    emb = make_embedding(num_embeddings, embedding_dim)
    torch_emb = torch.nn.Embedding(
        num_embeddings,
        embedding_dim
    )

    weight = np.random.randn(
        num_embeddings,
        embedding_dim
    )

    emb.weight.data[:] = weight
    torch_emb.weight.data.copy_(
        torch.tensor(weight, dtype=torch.float32)
    )

    indices = np.array([
        [1, 2, 3],
        [4, 2, 1]
    ])

    out = emb(indices)
    torch_out = torch_emb(
        torch.tensor(indices, dtype=torch.long)
    )

    np.testing.assert_allclose(
        out.numpy(),
        torch_out.detach().numpy(),
        rtol=1e-6,
        atol=1e-6
    )


def test_embedding_matches_pytorch_backward():
    num_embeddings = 8
    embedding_dim = 3

    emb = make_embedding(num_embeddings, embedding_dim)
    torch_emb = torch.nn.Embedding(
        num_embeddings,
        embedding_dim
    )

    weight = np.random.randn(
        num_embeddings,
        embedding_dim
    )

    emb.weight.data[:] = weight
    torch_emb.weight.data.copy_(
        torch.tensor(weight, dtype=torch.float32)
    )

    indices = np.array([1, 3, 1, 5])

    out = emb(indices)
    torch_out = torch_emb(
        torch.tensor(indices, dtype=torch.long)
    )

    upstream = np.random.randn(*out.shape())

    loss = (out * upstream).sum()
    torch_loss = (
        torch_out *
        torch.tensor(upstream, dtype=torch.float32)
    ).sum()

    loss.backward()
    torch_loss.backward()

    np.testing.assert_allclose(
        emb.weight.grad.numpy(),
        torch_emb.weight.grad.numpy(),
        rtol=1e-6,
        atol=1e-6
    )
