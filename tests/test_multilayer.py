"""MuData route: build_adj, build_xsp, build_xs, build_s_sim and InterlaceInputs.from_mudata."""

import numpy as np
import pandas as pd
import pytest

import interlace as il

md = pytest.importorskip("mudata")
ad = pytest.importorskip("anndata")


def _toy_mudata(seed=0, n_side=10, sizes=(24, 18)):
    rng = np.random.default_rng(seed)
    xy = np.array([(i, j) for i in range(n_side) for j in range(n_side)], dtype=float)
    n = len(xy) * 2
    coords = np.vstack([xy, xy + 100])                      # two sections, far apart
    sections = np.repeat(["s1", "s2"], len(xy))
    patterns = np.stack([np.sin(coords[:, 0] / 3), np.cos(coords[:, 1] / 3), coords[:, 0] / 10 % 1], 1)
    obs_names = [f"spot{i}" for i in range(n)]
    mods = {}
    for name, m in zip(["A", "B"], sizes):
        blocks = np.arange(m) % 3
        X = np.clip(patterns[:, blocks] + 0.2 * rng.normal(size=(n, m)), 0, None).astype(np.float32)
        var = pd.DataFrame(index=[f"{name}{i}" for i in range(m)])
        mod = ad.AnnData(X=X, obs=pd.DataFrame(index=obs_names), var=var)
        mod.obs["interlace_weight"] = rng.random(n).astype(np.float32) + 0.1
        S = np.corrcoef(X.T).astype(np.float32)
        mod.varp["association"] = S
        mods[name] = mod
    mdata = md.MuData(mods)
    mdata.obs["section"] = sections
    mdata.obs["depth"] = rng.random(n)
    mdata.obsm["spatial"] = coords
    return mdata


def _build(mdata):
    il.pp.build_adj(mdata, k=5)
    il.pp.build_xsp(mdata, correction={"A": "regress", "B": "zscore"}, covariates={"A": ["depth"], "B": None})
    il.pp.build_xs(mdata, n_components=6, random_state=0)
    il.pp.build_s_sim(mdata, keep_q=0.3, k=4, max_dist_factor=1.5)
    return mdata


def test_builders_store_their_results():
    mdata = _build(_toy_mudata())
    for layer, m in (("A", 24), ("B", 18)):
        mod = mdata[layer]
        A = mod.varp["interlace_adj"].toarray()
        assert A.shape == (m, m) and np.allclose(A, A.T) and (A.diagonal() == 0).all()
        assert ((A > 0).sum(1) >= 1).all()                            # isolates repaired
        assert mod.layers["interlace_xsp"].shape == (200, m)
        assert mod.varm["interlace_xs"].shape == (m, 6)
    S = mdata.uns["interlace"]["s_sim"]["A|B"]
    assert S.shape == (24, 18) and np.all(np.abs(S) <= 1 + 1e-5)
    W = mdata.obsp["interlace_spot_W"].tocoo()
    sec = mdata.obs["section"].to_numpy()
    assert (sec[W.row] == sec[W.col]).all()


def test_regress_removes_covariate_per_section():
    mdata = _build(_toy_mudata())
    X = mdata["A"].layers["interlace_xsp"]
    for s in ("s1", "s2"):
        rows = mdata.obs["section"].to_numpy() == s
        d = mdata.obs["depth"].to_numpy()[rows]
        r = [np.corrcoef(X[rows, j], d)[0, 1] for j in range(X.shape[1])]
        assert np.nanmax(np.abs(r)) < 1e-4


def test_from_mudata_fits_and_roundtrips(tmp_path):
    mdata = _build(_toy_mudata())
    path = tmp_path / "toy.h5mu"
    mdata.write(path)
    inputs = il.InterlaceInputs.from_mudata(md.read_h5mu(path))
    assert inputs.group_names == ["A", "B"] and inputs.x_dim == 6
    assert inputs.s_sim[0][1].shape == (24, 18) and inputs.s_sim[1][0].shape == (18, 24)
    model = il.INTERLACE(dims=[[8, 4], [8, 4]], n_clusters=[3, 3], x_dim=inputs.x_dim, seed=0,
                         affinity_mode="high_abundance", abundance_keep_q=0.3, abundance_quantile_scope="section")
    result = model.fit(inputs, epochs=3, min_epochs=1, verbose=0).predict(inputs)
    assert [len(l) for l in result.labels] == [24, 18]


def test_section_scope_ignores_section_offsets():
    """A per-section shift of one layer changes the pooled similarity but not the section-wise one."""
    mdata = _toy_mudata()
    il.pp.build_xsp(mdata)
    before = {scope: il.pp.build_s_sim(mdata, scope=scope, keep_q=0.4)[("A", "B")] for scope in ("section", "pooled")}
    rows = mdata.obs["section"].to_numpy() == "s2"
    mdata["A"].layers["interlace_xsp"][rows] += 5.0
    after = {scope: il.pp.build_s_sim(mdata, scope=scope, keep_q=0.4)[("A", "B")] for scope in ("section", "pooled")}
    np.testing.assert_allclose(before["section"], after["section"], atol=1e-5)
    assert np.abs(before["pooled"] - after["pooled"]).max() > 0.05


def test_add_association_aligns_and_drops():
    mdata = _toy_mudata()
    names = list(mdata["A"].var_names)
    frame = pd.DataFrame(np.eye(len(names) - 2), index=names[2:][::-1], columns=names[2:][::-1])
    with pytest.raises(KeyError):
        il.pp.add_association(mdata, "A", frame)
    il.pp.add_association(mdata, "A", frame, drop_missing=True)
    assert list(mdata["A"].var_names) == names[2:]
    np.testing.assert_allclose(mdata["A"].varp["association"], np.eye(len(names) - 2))


def test_layers_must_share_spots():
    mdata = _toy_mudata()
    il.pp.build_xsp(mdata)
    mdata.mod["B"] = mdata["B"][::-1].copy()
    with pytest.raises(ValueError):
        il.pp.build_s_sim(mdata)


def test_coexpression_drops_constant_genes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))
    X[:, 2] = 1.0
    C = il.pp.coexpression(X, ["a", "b", "c", "d"])
    assert list(C.index) == ["a", "b", "d"]
    np.testing.assert_allclose(np.diag(C), 1.0, rtol=1e-6)


def test_module_affinity_test_matches_model_affinity():
    mdata = _build(_toy_mudata())
    inputs = il.InterlaceInputs.from_mudata(mdata)
    model = il.INTERLACE(dims=[[8, 4], [8, 4]], n_clusters=[3, 3], x_dim=inputs.x_dim, seed=0,
                         affinity_mode="high_abundance", abundance_keep_q=0.3, abundance_quantile_scope="section")
    result = model.fit(inputs, epochs=3, min_epochs=1, verbose=0).predict(inputs)
    table, fdr = il.tl.module_affinity_test(inputs, result, keep_q=0.3, n_surrogates=49, seed=1)
    assert len(table) == 9 and fdr[(0, 1)].shape == (3, 3)
    sym = 0.5 * (result.cross_affinity[0][1] + result.cross_affinity[1][0].T)
    np.testing.assert_allclose(table["affinity"].to_numpy().reshape(3, 3), sym, atol=1e-4)
    assert table["p"].between(2 / 50, 1).all()
    with pytest.raises(ValueError):          # settings that do not match the model are caught
        il.tl.module_affinity_test(inputs, result, keep_q=0.9, n_surrogates=5)


def test_module_cohesion_is_comparable_across_layers():
    """True modules: AUC > 0.5 and lift > 1; random labels: AUC ~ 0.5 and lift ~ 1 whatever K is."""
    import types
    mdata = _build(_toy_mudata())
    inputs = il.InterlaceInputs.from_mudata(mdata)
    truth = [np.arange(24) % 3, np.arange(18) % 3]          # the blocks the toy data were made from
    q = [np.eye(3)[t] for t in truth]
    result = types.SimpleNamespace(labels=truth, q=q, group_names=["A", "B"])
    table = il.tl.module_cohesion(inputs, result, mdata, n_perm=99, seed=0)
    assert len(table) == 6
    assert (table["auc"] > 0.7).all() and (table["lift"] > 1.5).all() and (table["lift_p"] <= 0.02).all()
    assert table["morans_i"].between(-1, 1).all()

    rng = np.random.default_rng(1)
    for k in (2, 6):                                         # different numbers of modules
        labels = [rng.integers(0, k, 24), rng.integers(0, k, 18)]
        rand = types.SimpleNamespace(labels=labels, q=[np.eye(k)[l] for l in labels], group_names=["A", "B"])
        t = il.tl.module_cohesion(inputs, rand, mdata, n_perm=0)
        assert abs(t["auc"].mean() - 0.5) < 0.15 and abs(t["lift"].mean() - 1) < 0.5


def test_reliable_modules_applies_one_threshold_to_all_layers():
    table = pd.DataFrame({"layer": ["A", "A", "B", "B"], "module": [0, 1, 0, 3], "n_features": [10, 10, 2, 8],
                          "auc": [0.8, 0.55, 0.9, 0.7], "lift": [3, 2, 4, 5], "lift_z": [5, 3, 6, 7],
                          "lift_p": [0.001, 0.001, 0.001, 0.2], "morans_i": [0.6, 0.7, 0.8, 0.9]})
    selected, flagged = il.tl.reliable_modules(table)
    assert selected == {"A": [0], "B": []}                     # m1: low auc; B m0: too small; B m3: lift_p
    assert flagged["reliable"].tolist() == [True, False, False, False]
    selected, _ = il.tl.reliable_modules(table, min_auc=None, max_lift_p=None, min_size=1)
    assert selected == {"A": [0, 1], "B": [0, 3]}
