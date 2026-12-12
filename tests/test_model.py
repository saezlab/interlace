"""Small synthetic end-to-end checks of the model API."""

import numpy as np
import pytest
import torch

import interlace as il


def _toy_inputs(seed=0, n_spots=60, sizes=(24, 18), x_dim=6, sparse=False):
    rng = np.random.default_rng(seed)
    adjs, xs, Xsp, weights = [], [], [], []
    for n in sizes:
        blocks = np.arange(n) % 3
        A = (blocks[:, None] == blocks[None, :]).astype(np.float32)
        A[rng.random((n, n)) < 0.1] = 0.0
        A = np.maximum(A, A.T)
        np.fill_diagonal(A, 0.0)
        adjs.append(torch.as_tensor(A).to_sparse() if sparse else A)
        xs.append(rng.normal(size=(n, x_dim)).astype(np.float32))
        pattern = rng.random((n_spots, 3)).astype(np.float32)
        Xsp.append(pattern[:, blocks] + 0.1 * rng.random((n_spots, n)).astype(np.float32))
        weights.append(rng.random(n_spots).astype(np.float32) + 0.5)
    W = np.zeros((n_spots, n_spots), dtype=np.float32)
    for i in range(n_spots):
        W[i, (i + 1) % n_spots] = W[i, (i - 1) % n_spots] = 0.5
    S = np.corrcoef(Xsp[0].T, Xsp[1].T)[: sizes[0], sizes[0]:].astype(np.float32)
    return il.InterlaceInputs(
        adjs=adjs,
        xs=xs,
        Xsp=Xsp,
        spot_W=torch.as_tensor(W).to_sparse() if sparse else W,
        s_sim=[[None, S], [S.T.copy(), None]],
        Xsp_weights=weights,
        spot_section_ids=[np.zeros(n_spots, dtype=np.int64)] * 2,
        group_names=["A", "B"],
    )


def _model(c_mode="ot_unbalanced", seed=1, **kwargs):
    return il.INTERLACE(
        dims=[[8, 4], [8, 4]],
        n_clusters=[3, 4],
        x_dim=6,
        c_mode=c_mode,
        seed=seed,
        lam_cohesion=1.0,
        ot_iters=10,
        **kwargs,
    )


@pytest.mark.parametrize("c_mode", il.model.C_MODES)
@pytest.mark.parametrize("sparse", [False, True])
def test_fit_predict_shapes(c_mode, sparse):
    inputs = _toy_inputs(sparse=sparse)
    model = _model(c_mode).fit(inputs, epochs=5, min_epochs=1, verbose=0)
    assert len(model.history_) == 5
    assert np.all(np.isfinite(model.history_))

    result = model.predict(inputs)
    assert [q.shape for q in result.q] == [(24, 3), (18, 4)]
    assert [l.shape for l in result.labels] == [(24,), (18,)]
    assert result.correspondence[0][1].shape == (3, 4)
    assert result.correspondence[1][0].shape == (4, 3)
    assert result.module_ovr[0].shape == (60, 3)
    assert result.group_names == ["A", "B"]
    np.testing.assert_allclose(result.q[0].sum(axis=1), 1.0, rtol=1e-5)


def test_loss_decreases():
    inputs = _toy_inputs()
    model = _model("ot_unbalanced").fit(inputs, epochs=60, min_epochs=60, verbose=0)
    assert model.history_[-1] < model.history_[0]


def test_same_seed_is_reproducible():
    inputs = _toy_inputs()
    runs = [
        _model(seed=7).fit(inputs, epochs=10, min_epochs=1, verbose=0).history_
        for _ in range(2)
    ]
    assert runs[0] == runs[1]


def test_fit_matches_manual_loop():
    """fit() must reproduce the training loop of the original notebooks."""
    inputs = _toy_inputs()
    fitted = _model("ot_unbalanced", seed=3).fit(
        inputs, epochs=8, min_epochs=1, verbose=0
    )

    manual = _model("ot_unbalanced", seed=3)
    data = inputs.to("cpu")
    optimizer = torch.optim.Adam(manual.parameters(), lr=1e-3, weight_decay=1e-5)
    losses = []
    for _ in range(8):
        manual.train()
        optimizer.zero_grad(set_to_none=True)
        out = manual(
            data.adjs, data.s_sim, data.xs, data.Xsp, data.spot_W,
            Xsp_weights=data.Xsp_weights,
            spot_section_ids=data.spot_section_ids,
            c_mode="ot_unbalanced",
        )
        out[4].backward()
        optimizer.step()
        losses.append(float(out[4].detach()))
    assert losses == fitted.history_


def test_save_load_roundtrip(tmp_path):
    inputs = _toy_inputs()
    model = _model("affinity", protect_layers={1}).fit(
        inputs, epochs=3, min_epochs=1, verbose=0
    )
    expected = model.predict(inputs)

    path = model.save(tmp_path / "model.pt", group_names=["A", "B"])
    loaded = il.INTERLACE.load(path)
    assert loaded.c_mode == "affinity"
    assert loaded.protect_layers == {1}
    assert loaded.metadata_ == {"group_names": ["A", "B"]}
    assert loaded.history_ == model.history_
    got = loaded.predict(inputs)
    for a, b in zip(expected.q, got.q):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)


def test_accepts_inputs_dict():
    inputs = _toy_inputs()
    as_dict = {
        "adjs": inputs.adjs, "xs": inputs.xs, "Xsp": inputs.Xsp,
        "spot_W_tensor": inputs.spot_W, "s_sim": inputs.s_sim,
        "Xsp_weights": inputs.Xsp_weights,
        "spot_section_ids": inputs.spot_section_ids,
        "group_names": inputs.group_names, "feature_list": [None, None],
    }
    result = _model().fit(as_dict, epochs=2, min_epochs=1, verbose=0).predict(as_dict)
    assert len(result.labels) == 2


@pytest.mark.parametrize("c_mode", ["nope", "ot", "ot_evidence"])
def test_invalid_c_mode(c_mode):
    with pytest.raises(ValueError):
        _model(c_mode)


def _two_section_inputs():
    """Toy inputs with two sections whose abundance weights differ in scale."""
    inputs = _toy_inputs(n_spots=60)
    sections = np.repeat([0, 1], 30).astype(np.int64)
    weights = [w.copy() for w in inputs.Xsp_weights]
    weights[0][30:] *= 10.0      # section 1 dominates a pooled quantile
    return il.InterlaceInputs(
        adjs=inputs.adjs, xs=inputs.xs, Xsp=inputs.Xsp, spot_W=inputs.spot_W,
        s_sim=inputs.s_sim, Xsp_weights=weights,
        spot_section_ids=[sections, sections], group_names=inputs.group_names,
    )


def test_abundance_quantile_scope_section():
    inputs = _two_section_inputs()
    kwargs = dict(affinity_mode="high_abundance", abundance_keep_q=0.5)
    pooled = _model(**kwargs, abundance_quantile_scope="pooled")
    section = _model(**kwargs, abundance_quantile_scope="section")
    weight = torch.as_tensor(inputs.Xsp_weights[0])
    ids = torch.as_tensor(inputs.spot_section_ids[0])

    # per-section cutoff keeps the top half of every section
    keep = section._high_abundance_mask(weight, None, section_ids=ids)
    assert int(keep[:30].sum()) == 15 and int(keep[30:].sum()) == 15
    # the pooled cutoff keeps (almost) only the up-weighted section
    keep = pooled._high_abundance_mask(weight, None)
    assert int(keep[:30].sum()) < 5

    model = section.fit(inputs, epochs=3, min_epochs=1, verbose=0)
    assert np.all(np.isfinite(model.history_))
    with pytest.raises(ValueError):
        _model(**kwargs, abundance_quantile_scope="nope")


def test_lam_assign_and_deprecated_alpha(tmp_path):
    inputs = _toy_inputs()
    new = _model(lam_assign=0.5).fit(inputs, epochs=3, min_epochs=1, verbose=0)
    with pytest.warns(DeprecationWarning):
        old = _model(alpha=0.5)
    old.fit(inputs, epochs=3, min_epochs=1, verbose=0)
    assert old.lam_assign == new.lam_assign == 0.5
    assert old.history_ == new.history_
    assert "alpha" not in old._init_kwargs and old._init_kwargs["lam_assign"] == 0.5

    # a checkpoint saved before the rename stores 'alpha' in model_kwargs
    path = new.save(tmp_path / "model.pt")
    ckpt = torch.load(path, weights_only=False)
    ckpt["model_kwargs"]["alpha"] = ckpt["model_kwargs"].pop("lam_assign")
    torch.save(ckpt, path)
    loaded = il.INTERLACE.load(path, weights_only=False)
    assert loaded.lam_assign == 0.5
