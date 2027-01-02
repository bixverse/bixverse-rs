"""Weight transfer: scvi-tools' SCANVAE into ours, our torch model into MLX and JAX.

Same weights, same batches, z1 and z2 at their means. The training-mode tests run
without dropout and also compare what one step leaves behind: gradients and BatchNorm
statistics, which the labelled cells update a second time. Skips as
`test_scvi_parity.py` does.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bixverse.nn import _scanvi_torch as bvt  # noqa: E402
from bixverse.nn._params import ScanviParams  # noqa: E402

N_LABELS = 3
N_BATCH = 2
KL_WEIGHT = 0.3
TERMS = ("loss", "reconstruction", "kl", "classification")
CONFIGS = [
    {"gene_likelihood": "nb"},
    {"gene_likelihood": "zinb", "n_layers": 2},
    {"gene_likelihood": "zinb", "linear_classifier": True},
]


@pytest.fixture(scope="module")
def batch(truth):
    """Counts and batch codes of 64 cells, then counts and labels of 20 others."""
    x = torch.from_numpy(np.asarray(truth[:84], dtype=np.float32))
    return x[:64], torch.arange(64) % N_BATCH, x[64:], torch.arange(20) % N_LABELS


@pytest.fixture(params=CONFIGS, ids=["nb", "zinb-deep", "zinb-linear"])
def params(request):
    return ScanviParams(dropout_rate=0.0, n_hidden=32, **request.param)


def _model(params, n_genes, batch):
    """A torch model with BatchNorm statistics off their initial values."""
    torch.manual_seed(0)
    model = bvt.ScanVae(n_genes, N_BATCH, N_LABELS, params)
    with torch.no_grad():
        model.train()(*batch, 1.0)
    return model


def _scvi_loss(ref, batch, ratio):
    """scvi-tools' SCANVAE loss with z1 and z2 at their means."""
    x, b, x_labelled, y = batch
    encoder = ref.encoder_z2_z1
    encode = type(encoder).forward

    def at_the_mean(*args):
        dist, _ = encode(encoder, *args)
        return dist, dist.loc

    encoder.forward = at_the_mean
    tensors = {"X": x, "batch": b[:, None], "labels": torch.zeros(len(x), 1)}
    labelled = {
        "X": x_labelled,
        "batch": torch.zeros(len(y), 1),
        "labels": y[:, None],
    }
    inference = ref._regular_inference(x, b[:, None])
    inference["z"] = inference["qz"].loc
    generative = ref.generative(
        z=inference["z"], library=inference["library"], batch_index=b[:, None]
    )
    out = ref.loss(
        tensors,
        inference,
        generative,
        kl_weight=KL_WEIGHT,
        labelled_tensors=labelled,
        classification_ratio=ratio,
    )
    return {
        "loss": out.loss,
        "reconstruction": out.reconstruction_loss["reconstruction_loss"],
        "kl": out.kl_local["kl_local"],
        "classification": out.classification_loss,
    }


@pytest.mark.parametrize("train", [False, True], ids=["eval", "train"])
def test_scvi_tools_weights_reproduce_its_loss(batch, params, train):
    scvi_module = pytest.importorskip("scvi.module")
    n_genes = batch[0].shape[1]
    torch.manual_seed(0)
    ref = scvi_module.SCANVAE(
        n_genes,
        n_batch=N_BATCH,
        n_labels=N_LABELS,
        n_hidden=params.n_hidden,
        n_layers=params.n_layers,
        dropout_rate=0.0,
        gene_likelihood=params.gene_likelihood,
        linear_classifier=params.linear_classifier,
    )
    with torch.no_grad():
        _scvi_loss(ref.train(), batch, 50)

    ours = bvt.ScanVae(n_genes, N_BATCH, N_LABELS, params)
    state = ref.state_dict()
    ours.load_state_dict({k: state[k] for k in ours.state_dict()}, strict=True)
    ref.train(train)
    ours.train(train)

    want = _scvi_loss(ref, batch, params.classification_ratio)
    got = ours(*batch, KL_WEIGHT, sample=False)
    for name in TERMS:
        np.testing.assert_allclose(
            got[name].detach(), want[name].detach(), rtol=1e-5, atol=1e-5, err_msg=name
        )

    want["loss"].backward()
    got["loss"].backward()
    grads = dict(ref.named_parameters())
    for name, p in ours.named_parameters():
        scale = float(grads[name].grad.abs().max())
        np.testing.assert_allclose(
            p.grad, grads[name].grad, atol=1e-4 * scale + 1e-6, err_msg=name
        )
    after = ref.state_dict()
    for name, value in ours.state_dict().items():
        np.testing.assert_allclose(value, after[name], rtol=1e-5, atol=1e-6)


def _check(got, new_state, want, src, rtol):
    """Compare loss terms and the state a pass leaves behind with torch's."""
    for name in (*TERMS, "accuracy"):
        np.testing.assert_allclose(
            np.asarray(got[name]), want[name], rtol=rtol, atol=rtol, err_msg=name
        )
    after = src.state_dict()
    assert set(new_state) == {k for k in after if "num_batches" not in k}
    for name, value in new_state.items():
        np.testing.assert_allclose(
            value, after[name], rtol=rtol, atol=rtol, err_msg=name
        )


@pytest.mark.parametrize("train", [False, True], ids=["eval", "train"])
def test_torch_weights_reproduce_in_jax(batch, params, train):
    jax = pytest.importorskip("jax")
    from bixverse.nn import _scanvi_jax as bvj

    src = _model(params, batch[0].shape[1], batch).train(train)
    dst = bvj.torch_state_to_jax(src.state_dict(), N_BATCH)
    x, b, x_labelled, y = (jax.numpy.asarray(t.numpy()) for t in batch)
    with torch.no_grad():
        want = src(*batch, KL_WEIGHT, sample=False)
    got, state = bvj.forward(
        dst.params,
        dst.state,
        x,
        b,
        x_labelled,
        y,
        KL_WEIGHT,
        jax.random.key(0),
        n_batch=N_BATCH,
        dropout=0.0,
        classification_ratio=params.classification_ratio,
        train=train,
        sample=False,
    )
    dst.state = state
    _check(got, bvj.to_state(dst), want, src, 1e-5)


@pytest.mark.parametrize("train", [False, True], ids=["eval", "train"])
def test_torch_weights_reproduce_in_mlx(batch, params, train):
    mx = pytest.importorskip("mlx.core")
    from bixverse.nn import _scanvi_mlx as bvm

    n_genes = batch[0].shape[1]
    src = _model(params, n_genes, batch).train(train)
    dst = bvm.ScanVae(n_genes, N_BATCH, N_LABELS, params)
    dst.load_weights(bvm.torch_state_to_mlx(src.state_dict()), strict=True)
    dst.train(train)
    with torch.no_grad():
        want = src(*batch, KL_WEIGHT, sample=False)
    got = dst(*(mx.array(t.numpy()) for t in batch), KL_WEIGHT, sample=False)
    got = {k: np.array(v) for k, v in got.items()}
    _check(got, bvm.to_state(dst), want, src, 1e-4)
