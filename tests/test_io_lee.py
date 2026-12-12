import numpy as np
import pandas as pd
import pytest

import interlace as il


def test_lee_local_matches_definition():
    rng = np.random.default_rng(0)
    xy = rng.uniform(size=(200, 2))                      # no distance ties
    x = rng.normal(size=len(xy))
    y = x + rng.normal(size=len(xy))
    table, global_l = il.tl.lee_local(x, y, xy, k=4)
    # dense reference: binary 4-NN (either direction) plus self, rows standardised
    d = ((xy[:, None] - xy[None]) ** 2).sum(-1)
    A = np.zeros_like(d)
    nn = np.argsort(d, axis=1)[:, 1:5]
    A[np.repeat(np.arange(len(xy)), 4), nn.ravel()] = 1
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 1)
    V = A / A.sum(1, keepdims=True)
    zx, zy = (x - x.mean()) / x.std(), (y - y.mean()) / y.std()
    ref = (V @ zx) * (V @ zy)
    assert np.allclose(table["local"], ref)
    assert global_l["all"] == pytest.approx(ref.mean())
    assert np.allclose(table["n_neighbours"], A.sum(1))
    assert set(table["quadrant"]) <= {"HH", "LL", "HL", "LH"}
    assert table["z"].mean() == pytest.approx(0, abs=1e-12)


def test_lee_local_per_section():
    rng = np.random.default_rng(1)
    xy = np.c_[np.repeat(np.arange(8), 8), np.tile(np.arange(8), 8)].astype(float)
    xy = np.r_[xy, xy]                                    # two sections at the same coordinates
    sections = np.repeat(["a", "b"], 64)
    x = rng.normal(size=128)
    y = x + rng.normal(size=128)
    x[64:] += 10                                          # section b has a different level
    table, global_l = il.tl.lee_local(pd.Series(x, index=[f"s{i}" for i in range(128)]), y, xy, sections, k=4)
    assert list(table.index[:2]) == ["s0", "s1"] and set(global_l) == {"a", "b"}
    for s, m in (("a", slice(0, 64)), ("b", slice(64, 128))):
        alone, g = il.tl.lee_local(x[m], y[m], xy[m], k=4)
        assert np.allclose(table["local"].to_numpy()[m], alone["local"])
        assert global_l[s] == pytest.approx(g["all"])
        assert table["n_neighbours"].to_numpy()[m].max() <= 9   # neighbours only within the section


def test_pairs_roundtrip():
    layers = ["A", "B", "C"]
    M = [[None, np.ones((2, 3)), None], [None, None, np.zeros((3, 4))], [None, None, None]]
    store = il.io.pairs_to_dict(M, layers)
    assert set(store) == {"A|B", "B|C"}
    back = il.io.read_pairs(store, layers)
    assert back[1][0].shape == (3, 2) and back[2][1].shape == (4, 3) and back[0][2] is None


def test_write_results_and_load_model(tmp_path):
    import mudata as md
    import anndata as ad
    from types import SimpleNamespace

    layers = ["A", "B"]
    mdata = md.MuData({g: ad.AnnData(np.ones((5, 3), dtype=np.float32)) for g in layers})
    q = [np.full((3, 2), 0.5, dtype=np.float32)] * 2
    result = SimpleNamespace(labels=[np.array([0, 1, 1])] * 2, q=q, embeddings=[np.zeros((3, 4))] * 2,
                             module_ovr=[np.zeros((5, 2))] * 2, cross_affinity=[[None, np.eye(2)], [np.eye(2), None]],
                             correspondence=[[None, np.eye(2)], [np.eye(2), None]], group_names=layers)
    il.io.write_results(mdata, result, loss_history=[1.0, 0.5], run_info={"x": 1}, hh_fdr={"A|B": np.eye(2)})
    store = mdata.uns["interlace"]
    assert set(store["cross_maps"]) == {"A|B", "B|A"} and list(store["cross_affinity"]) == ["A|B"]
    assert store["loss_history"]["total"].tolist() == [1.0, 0.5] and "hh_fdr" in store
    assert mdata["A"].obsm["interlace_ovr"].shape == (5, 2)
    assert il.io.module_usage(result) == {"A": {0: 1, 1: 2}, "B": {0: 1, 1: 2}}

    model = il.INTERLACE(dims=[[4, 2]] * 2, n_clusters=[2, 2], x_dim=3, c_mode="ot_unbalanced", seed=0)
    path = model.save(tmp_path / "m.pt", group_names=layers)
    loaded, ck = il.io.load_model(path)
    assert ck["group_names"] == layers
    import torch
    torch.save({"model_state_dict": model.state_dict()}, tmp_path / "weights.pt")
    with pytest.raises(ValueError):
        il.io.load_model(tmp_path / "weights.pt")
    fresh = il.INTERLACE(dims=[[4, 2]] * 2, n_clusters=[2, 2], x_dim=3, c_mode="ot_unbalanced", seed=1)
    loaded, _ = il.io.load_model(tmp_path / "weights.pt", model=fresh)
    assert all(torch.equal(a, b) for a, b in zip(loaded.state_dict().values(), model.state_dict().values()))


def test_ovr_reads_or_computes():
    import mudata as md
    import anndata as ad

    rng = np.random.default_rng(2)
    n, f, k = 40, 6, 3
    X = rng.gamma(1.0, size=(n, f)).astype(np.float32)
    Q = rng.dirichlet(np.ones(k), size=f).astype(np.float32)
    mod = ad.AnnData(X)
    mod.layers["interlace_xsp"] = X
    mod.varm["interlace_q"] = Q
    mdata = md.MuData({"A": mod})
    mdata.obs["section"] = np.repeat(["s1", "s2"], n // 2)
    computed = il.io.ovr(mdata, "A")
    # reference: score z-scored per section, minus the mean of the other modules, z-scored over all spots
    raw = X.astype(float) @ (Q / Q.sum(0, keepdims=True))
    score = np.vstack([(b - b.mean(0)) / b.std(0) for b in (raw[: n // 2], raw[n // 2:])])
    ref = score - (score.sum(1, keepdims=True) - score) / (k - 1)
    ref = (ref - ref.mean(0)) / ref.std(0)
    assert np.allclose(computed, ref, atol=1e-5)
    mdata["A"].obsm["interlace_ovr"] = np.arange(n * k, dtype=np.float32).reshape(n, k)
    assert np.array_equal(il.io.ovr(mdata, "A", 2), np.arange(n * k).reshape(n, k)[:, 2])


def test_esm_similarity():
    import anndata as ad

    rng = np.random.default_rng(3)
    E = rng.normal(size=(5, 8)).astype(np.float32)
    mod = ad.AnnData(np.zeros((2, 5), dtype=np.float32))
    mod.var_names = [f"c{i}" for i in range(5)]
    mod.varm["esm_mean_vj"] = E
    S = il.pp.esm_similarity(mod)
    assert list(S.index) == list(mod.var_names) and np.allclose(S.to_numpy(), np.corrcoef(E), atol=1e-6)


def test_sequence_similarity():
    import anndata as ad
    import pandas as pd

    var = pd.DataFrame({"v_hit": ["IGHV3-23*01", "IGHV3-23", "IGHV3-74", "IGHV1-69D", "IGHV1-69"],
                        "j_hit": ["IGHJ4", "IGHJ4", "IGHJ4", "IGHJ6", "IGHJ4*02"],
                        "seq": ["CARDYW", "CARDFW", "CTTTTTTW", "CAR<unk>YW", "CARDYW"]},
                       index=[f"c{i}" for i in range(5)])
    mod = ad.AnnData(np.zeros((2, 5), dtype=np.float32), var=var)
    S = il.pp.sequence_similarity(mod)
    assert list(S.index) == list(var.index)
    assert np.allclose(S.to_numpy(), S.to_numpy().T) and np.allclose(np.diag(S), 1.0)
    assert np.isclose(S.loc["c0", "c1"], 0.35 + 0.15 + 0.5 * (1 - 1 / 6))        # same V, J; 1 substitution
    assert np.isclose(S.loc["c0", "c2"], 0.35 * 0.5 + 0.15 + 0.5 * (1 - 6 / 8))  # same V family
    assert np.isclose(S.loc["c3", "c4"], 0.35 + 0.0 + 0.5 * (1 - 1 / 6))        # IGHV1-69D = IGHV1-69; <unk>
    S0 = il.pp.sequence_similarity(mod, v_family=0.0)
    assert np.isclose(S0.loc["c0", "c2"], 0.15 + 0.5 * (1 - 6 / 8))
