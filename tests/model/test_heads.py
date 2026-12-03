import pytest
import torch
from natto import act, get_extraction_operators
from natto.intrinsic_symmetry import impose_symmetry
from natto.ops import selection

from carnet.model.backbone import Backbone, BackboneCollinear, BackboneMagnetic
from carnet.model.heads import AtomicTensor, TensorMap
from tests.helpers import cluster, random_ict, rotate, rotation, scramble

pytestmark = pytest.mark.usefixtures("float64_default")


SPACES = [(2, None), (2, "ij=ji"), (3, None), (3, "ijk=ikj"), (4, "ijkl=jikl=klij")]
TYPES = torch.tensor([0, 1, 2, 0, 1])


def moments(mode):
    """Atomic moments of a magnetic mode: 3D or signed scalar; None without any."""
    if mode == "none":
        return None
    g = torch.Generator().manual_seed(5)
    shape = (5, 3) if mode == "time_reversal" else (5,)
    magmom = 2 * torch.rand(shape, generator=g, dtype=torch.float64) + 0.5
    if mode == "collinear":
        magmom = magmom * torch.tensor([1.0, -1.0, 1.0, -1.0, -1.0], dtype=magmom.dtype)
    return magmom


def gather(X: torch.Tensor, l: int) -> torch.Tensor:
    """Compact components of a block of weight-l ICTs, (..., 3^l) -> (..., 2l + 1)."""
    return X @ torch.tensor(selection(l)).T


@pytest.mark.parametrize("n, symmetry", SPACES)
@pytest.mark.parametrize("basis", ["dual", "orthonormal"])
def test_tensor_map(n, symmetry, basis):
    tm = TensorMap(n, symmetry, basis)
    T = torch.randn((6,) + (3,) * n)
    if symmetry is not None:
        T = torch.stack(
            [torch.as_tensor(impose_symmetry(t.numpy(), symmetry)) for t in T]
        )
    q = tm.extract(T)
    torch.testing.assert_close(tm.embed(q), T)
    # Frobenius product from compact coordinates
    S = torch.randn_like(T)
    if symmetry is not None:
        S = torch.stack(
            [torch.as_tensor(impose_symmetry(t.numpy(), symmetry)) for t in S]
        )
    torch.testing.assert_close(tm.inner(q, tm.extract(S)), (T * S).flatten(1).sum(-1))
    # each channel is the gather of natto's full extraction
    full = get_extraction_operators(n, symmetry=symmetry, basis=basis)
    for (l, p), op in full.items():
        X = torch.as_tensor(act(op, T.numpy())).reshape(len(T), -1)
        torch.testing.assert_close(q[l][:, p - 1], gather(X, l))


def test_tensor_map_signature():
    assert TensorMap(4, "ijkl=jikl=klij").signature == {0: 2, 2: 2, 4: 1}
    assert TensorMap(2, "ij=ji").signature == {0: 1, 2: 1}


def test_atomic_tensor_full():
    from carnet.model.readout import AtomicTensor as FullAtomicTensor

    # the full-array head always reads sector 0, the even target here
    signature = {0: 2, 1: 1, 2: 2, 3: 1}
    a = FullAtomicTensor(2, 4, 2, signature, num_atom_types=3)
    b = AtomicTensor(
        2,
        4,
        signature,
        z2_sym_mode="parity",
        inversion="even",
        time_reversal="even",
        hidden_features=2,
        element_bias=True,
        num_atom_types=3,
        normalization="cartesian_component",
    )
    scramble(a)
    state = {
        k if k.startswith("kernel.0.") else k.replace(".layers.", "."): v
        for k, v in a.state_dict().items()
    }
    b.load_state_dict(state, strict=True)
    feats = [random_ict((5, 2, 4), 3, seed=s) for s in (1, 2)]
    types = torch.tensor([0, 1, 2, 0, 1])
    out_a = a([x for _, x in feats], types)
    out_b = b([q for q, _ in feats], types)
    for l in signature:
        torch.testing.assert_close(out_b[l], gather(out_a[l], l))


def complete_head(mode, tm, seed=0, polar_only=False):
    """A backbone and the head of a physical tensor, with features up to the max weight."""
    L = max(tm.signature)
    extra = {}
    if mode == "time_reversal":
        extra = dict(
            m_cut=torch.tensor(5.0),
            m_radial_basis_degree=4,
            magmom_scale=torch.tensor(1.5),
        )
    elif mode == "collinear":
        extra = dict(
            m_cut=torch.tensor(4.0),
            magmom_scale=torch.tensor(1.5),
            magnetic_basis_weight_mode="species_scale",
        )
    backbone_cls = {
        "none": Backbone,
        "parity": Backbone,
        "collinear": BackboneCollinear,
        "time_reversal": BackboneMagnetic,
    }[mode]
    backbone = backbone_cls(
        F=3,
        feature_max_L=max(L, 1),
        polyadics_max_L=max(L, 1),
        num_atom_types=3,
        r_cut=torch.tensor(4.0),
        num_layers=2,
        num_average_neigh=5.0,
        max_degree=2,
        tp_path_mode="full",
        tp_path_polar_only=polar_only,
        z2_sym_mode=mode,
        **extra,
    )
    head = AtomicTensor(
        2,
        3,
        tm.signature,
        z2_sym_mode=mode,
        inversion=tm.inversion,
        time_reversal=tm.time_reversal,
        polar_only=polar_only,
    )
    # Keep odd/axial signals appreciable with bias-free spatial radial networks.
    scramble(backbone, scale=0.7, seed=seed + 1)
    scramble(head, scale=0.4, seed=seed + 2)
    pos, idx = cluster(5, seed=seed)

    def predict(positions, magmom=None):
        vec = positions[idx[1]] - positions[idx[0]]
        kwargs = {} if magmom is None else dict(magmom=magmom)
        feats = backbone(vec, idx, TYPES, return_all=True, **kwargs)

        return tm.embed(head(feats))

    return predict, pos


#: Polar and axial targets, with the sign they take under inversion
TARGETS = [
    (dict(n=1), -1),
    (dict(n=1, axial=True), 1),
    (dict(n=2), 1),
    (dict(n=2, symmetry="ij=ji"), 1),
    (dict(n=2, axial=True), -1),
    (dict(n=3), -1),
    (dict(n=4, symmetry="ijkl=jikl=klij"), 1),
]


@pytest.mark.parametrize("target, sign", TARGETS)
def test_complete_head_parity(target, sign):
    tm = TensorMap(**target)
    predict, pos = complete_head("parity", tm)
    T = predict(pos)
    assert T.shape == (5,) + (3,) * tm.n
    assert T.abs().max() > 1e-3
    torch.testing.assert_close(predict(-pos), sign * T)
    R = rotation(2)
    torch.testing.assert_close(predict(pos @ R.T), rotate(T, R, tm.n))


@pytest.mark.parametrize("n, symmetry", [(2, "ij=ji"), (4, "ijkl=jikl=klij")])
def test_complete_head_symmetry(n, symmetry):
    tm = TensorMap(n, symmetry)
    predict, pos = complete_head("parity", tm)
    T = predict(pos)
    torch.testing.assert_close(T, T.transpose(1, 2))
    if n == 4:
        torch.testing.assert_close(T, T.permute(0, 3, 4, 1, 2))


@pytest.mark.parametrize("mode", ["none", "time_reversal", "collinear"])
def test_complete_head_polar_only(mode):
    # polar paths carry inversion without sectors; the magnetic moment is axial
    tm = TensorMap(1)
    predict, pos = complete_head(mode, tm, polar_only=True)
    magmom = moments(mode)
    T = predict(pos, magmom)
    assert T.abs().max() > 1e-3
    torch.testing.assert_close(predict(-pos, magmom), -T)


@pytest.mark.parametrize("mode", ["time_reversal", "collinear"])
@pytest.mark.parametrize("character, sign", [("even", 1), ("odd", -1)])
def test_complete_head_time_reversal(mode, character, sign):
    tm = TensorMap(2, "ij=ji", time_reversal=character)
    predict, pos = complete_head(mode, tm)
    magmom = moments(mode)
    T = predict(pos, magmom)
    assert T.abs().max() > 1e-3
    torch.testing.assert_close(predict(pos, -magmom), sign * T)
    R = rotation(3)
    m = magmom @ R.T if mode == "time_reversal" else magmom
    torch.testing.assert_close(predict(pos @ R.T, m), rotate(T, R, 2))


@pytest.mark.parametrize(
    "mode, target, inversion, flip",
    [
        # time_reversal: inversion character (-1)^(l + t), so magnetization is allowed
        ("time_reversal", dict(n=1, axial=True, time_reversal="odd"), 1, -1),
        ("time_reversal", dict(n=1), -1, 1),
        ("time_reversal", dict(n=2, symmetry="ij=ji"), 1, 1),
        (
            "time_reversal",
            dict(n=2, symmetry="ij=ji", axial=True, time_reversal="odd"),
            -1,
            -1,
        ),
        # collinear: rank-0 carriers, so inversion character (-1)^l in either sector
        ("collinear", dict(n=1, time_reversal="odd"), -1, -1),
        ("collinear", dict(n=1), -1, 1),
        ("collinear", dict(n=2, symmetry="ij=ji", time_reversal="odd"), 1, -1),
    ],
)
def test_complete_head_magnetic_polar_only(mode, target, inversion, flip):
    tm = TensorMap(**target)
    predict, pos = complete_head(mode, tm, seed=1, polar_only=True)
    magmom = moments(mode)
    T = predict(pos, magmom)
    assert T.abs().max() > 1e-3
    torch.testing.assert_close(predict(-pos, magmom), inversion * T)
    torch.testing.assert_close(predict(pos, -magmom), flip * T)
    R = rotation(3)
    m = magmom @ R.T if mode == "time_reversal" else magmom
    torch.testing.assert_close(predict(pos @ R.T, m), rotate(T, R, tm.n))


@pytest.mark.parametrize(
    "mode, target",
    [
        ("time_reversal", dict(n=1, time_reversal="odd")),
        ("time_reversal", dict(n=1, axial=True)),
        ("collinear", dict(n=1, axial=True)),
        ("collinear", dict(n=1, axial=True, time_reversal="odd")),
    ],
)
def test_magnetic_polar_only_unrepresentable(mode, target):
    tm = TensorMap(**target)
    with pytest.raises(ValueError):
        AtomicTensor(
            2,
            3,
            tm.signature,
            z2_sym_mode=mode,
            inversion=tm.inversion,
            time_reversal=tm.time_reversal,
            polar_only=True,
        )


def test_odd_scalar_changes_sign():
    # a pseudoscalar stays odd, so it has no MLP and no bias
    head = AtomicTensor(
        2, 3, {0: 1}, z2_sym_mode="parity", inversion="odd", time_reversal="even"
    )
    scramble(head)
    q = [random_ict((5, 2, 3), 1, seed=s)[0] for s in (1, 2)]
    flipped = [torch.stack([x[:, 0], -x[:, 1]], dim=1) for x in q]
    torch.testing.assert_close(head(flipped)[0], -head(q)[0])


@pytest.mark.parametrize(
    "signature, kwargs",
    [
        # a time-odd target has nothing to read from without magnetic moments
        ({1: 1}, dict(z2_sym_mode="parity", inversion="odd", time_reversal="odd")),
        ({1: 1}, dict(z2_sym_mode="none", inversion="odd", time_reversal="odd")),
        # polar paths give weight l the character (-1)^l
        (
            {1: 1},
            dict(
                z2_sym_mode="parity",
                inversion="even",
                time_reversal="even",
                polar_only=True,
            ),
        ),
        (
            {0: 1, 1: 1},
            dict(
                z2_sym_mode="none",
                inversion="even",
                time_reversal="even",
                polar_only=True,
            ),
        ),
    ],
)
def test_unrepresentable_target(signature, kwargs):
    with pytest.raises(ValueError):
        AtomicTensor(2, 3, signature, **kwargs)


def later_layers_head(tm):
    """Only the last layer holds the top weight of the target."""
    backbone = Backbone(
        F=3,
        feature_max_L=2,
        polyadics_max_L=4,
        atomic_moment_max_L=4,
        final_output_max_L=4,
        num_atom_types=3,
        r_cut=torch.tensor(4.0),
        num_layers=2,
        num_average_neigh=5.0,
        max_degree=2,
        tp_path_mode="full",
        z2_sym_mode="parity",
    )
    head = AtomicTensor(
        2,
        3,
        tm.signature,
        z2_sym_mode="parity",
        inversion=tm.inversion,
        time_reversal=tm.time_reversal,
        layer_max_L=backbone.layer_max_L,
    )
    scramble(backbone, scale=0.4, seed=1)
    scramble(head, scale=0.4, seed=2)
    pos, idx = cluster(5)

    def features(positions):
        vec = positions[idx[1]] - positions[idx[0]]

        return backbone(vec, idx, TYPES, return_all=True)

    return head, features, pos


@pytest.mark.parametrize(
    "target, sign",
    [(dict(n=4, symmetry="ijkl=jikl=klij"), 1), (dict(n=4), 1), (dict(n=3), -1)],
)
def test_head_weight_only_in_later_layers(target, sign):
    tm = TensorMap(**target)
    head, features, pos = later_layers_head(tm)
    feats = features(pos)
    assert [x.shape[-1] for x in feats] == [9, 25]
    q = head(feats)
    T = tm.embed(q)
    assert T.abs().max() > 1e-3
    R = rotation(2)
    torch.testing.assert_close(tm.embed(head(features(pos @ R.T))), rotate(T, R, tm.n))
    torch.testing.assert_close(tm.embed(head(features(-pos))), sign * T)


def test_top_weight_reads_only_the_last_layer():
    tm = TensorMap(4, "ijkl=jikl=klij")
    head, features, pos = later_layers_head(tm)
    feats = features(pos)
    q = head(feats)
    changed = head([feats[0] + 1.0, feats[1]])
    torch.testing.assert_close(changed[4], q[4])
    assert (changed[2] - q[2]).abs().max() > 1e-3
    # a rank-4 ICT is covariant by itself, with no lower weight to hide an error
    R = rotation(2)
    torch.testing.assert_close(
        tm.embed({4: head(features(pos @ R.T))[4]}), rotate(tm.embed({4: q[4]}), R, 4)
    )
    # every parameter of the head is reached, so none idles in training
    sum(x.sum() for x in q.values()).backward()
    assert all(p.grad is not None for p in head.parameters())


def test_head_needs_layer_weights():
    kwargs = dict(z2_sym_mode="parity", inversion="even", time_reversal="even")
    # no layer holds the weight
    with pytest.raises(ValueError):
        AtomicTensor(2, 3, {4: 1}, layer_max_L=[2, 2], **kwargs)
    # a backbone with uneven layers, without saying so
    tm = TensorMap(4, "ijkl=jikl=klij")
    _, features, pos = later_layers_head(tm)
    head = AtomicTensor(2, 3, tm.signature, **kwargs)
    with pytest.raises(ValueError):
        head(features(pos))
