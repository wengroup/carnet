import pytest
import torch
from natto.ops import lift

from carnet.data.dataset_phys_tensor import TensorConverter
from carnet.model.backbone import Backbone, BackboneCollinear, BackboneMagnetic
from carnet.model.readout_phys_tensor import AtomicTensor
from tests.helpers import cluster, random_ict, rotate, rotation, scramble

pytestmark = pytest.mark.usefixtures("float64_default")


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


def test_atomic_tensor_cartesian_reference():
    """Check even-sector readout against explicit Cartesian operations."""
    signature = {0: 2, 1: 1, 2: 2, 3: 1}
    head = AtomicTensor(
        [3, 3],
        4,
        {f"{rank}e": n for rank, n in signature.items()},
        z2_sym_mode="parity",
        time_reversal="even",
        hidden_features=2,
        element_bias=True,
        num_atom_types=3,
        normalization="cartesian_component",
    )
    scramble(head)
    features = [random_ict((5, 2, 4), 3, seed=s) for s in (1, 2)]
    output = head([q for q, _ in features], TYPES)
    first, last = [x[:, 0].split([1, 3, 9, 27], dim=-1) for _, x in features]
    norm = head.layer_norm
    for rank in signature:
        x = last[rank]
        if rank == 0:
            x = x - x.mean(dim=1, keepdim=True)
        rms = (x.square().mean(dim=(1, 2), keepdim=True) + norm.eps).sqrt()
        x = x / rms * norm.a[:, rank, None]
        kernel = head.kernel[str(rank)]
        if rank == 0:
            expected = kernel.layers[0](first[0].squeeze(-1))
            expected += kernel.layers[1]((x + norm.b).squeeze(-1))
            expected = (expected + kernel.element_bias[TYPES, None]).unsqueeze(-1)
        else:
            expected = kernel["0"].weight @ first[rank] + kernel["1"].weight @ x

        actual = output[rank] @ x.new_tensor(lift(rank)).T
        torch.testing.assert_close(actual, expected)


def labelled_signature(tm):
    suffix = tm.inversion[0]

    return {f"{rank}{suffix}": count for rank, count in tm.signature.items()}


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
        backbone.layer_max_L,
        3,
        tm.signature if mode == "none" else labelled_signature(tm),
        z2_sym_mode=mode,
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

        return tm.to_cartesian_tensor(head(feats))

    return predict, pos


#: Polar and axial targets, with the sign they take under inversion
TARGETS = [
    (dict(symmetry="i"), -1),
    (dict(symmetry="i", axial=True), 1),
    (dict(symmetry="ij"), 1),
    (dict(symmetry="ij=ji"), 1),
    (dict(symmetry="ij", axial=True), -1),
    (dict(symmetry="ijk"), -1),
    (dict(symmetry="ijkl=jikl=klij"), 1),
]


@pytest.mark.parametrize("target, sign", TARGETS)
def test_complete_head_parity(target, sign):
    tm = TensorConverter(**target)
    predict, pos = complete_head("parity", tm)
    T = predict(pos)
    assert T.shape == (5,) + (3,) * tm.rank
    assert T.abs().max() > 1e-3
    torch.testing.assert_close(predict(-pos), sign * T)
    R = rotation(2)
    torch.testing.assert_close(predict(pos @ R.T), rotate(T, R, tm.rank))


@pytest.mark.parametrize("n, symmetry", [(2, "ij=ji"), (4, "ijkl=jikl=klij")])
def test_complete_head_symmetry(n, symmetry):
    tm = TensorConverter(symmetry)
    predict, pos = complete_head("parity", tm)
    T = predict(pos)
    torch.testing.assert_close(T, T.transpose(1, 2))
    if n == 4:
        torch.testing.assert_close(T, T.permute(0, 3, 4, 1, 2))


@pytest.mark.parametrize("mode", ["none", "time_reversal", "collinear"])
def test_complete_head_polar_only(mode):
    # polar paths carry inversion without sectors; the magnetic moment is axial
    tm = TensorConverter("i")
    predict, pos = complete_head(mode, tm, polar_only=True)
    magmom = moments(mode)
    T = predict(pos, magmom)
    assert T.abs().max() > 1e-3
    torch.testing.assert_close(predict(-pos, magmom), -T)


@pytest.mark.parametrize("mode", ["time_reversal", "collinear"])
@pytest.mark.parametrize("character, sign", [("even", 1), ("odd", -1)])
def test_complete_head_time_reversal(mode, character, sign):
    tm = TensorConverter("ij=ji", time_reversal=character)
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
        ("time_reversal", dict(symmetry="i", axial=True, time_reversal="odd"), 1, -1),
        ("time_reversal", dict(symmetry="i"), -1, 1),
        ("time_reversal", dict(symmetry="ij=ji"), 1, 1),
        (
            "time_reversal",
            dict(symmetry="ij=ji", axial=True, time_reversal="odd"),
            -1,
            -1,
        ),
        # collinear: rank-0 carriers, so inversion character (-1)^l in either sector
        ("collinear", dict(symmetry="i", time_reversal="odd"), -1, -1),
        ("collinear", dict(symmetry="i"), -1, 1),
        ("collinear", dict(symmetry="ij=ji", time_reversal="odd"), 1, -1),
    ],
)
def test_complete_head_magnetic_polar_only(mode, target, inversion, flip):
    tm = TensorConverter(**target)
    predict, pos = complete_head(mode, tm, seed=1, polar_only=True)
    magmom = moments(mode)
    T = predict(pos, magmom)
    assert T.abs().max() > 1e-3
    torch.testing.assert_close(predict(-pos, magmom), inversion * T)
    torch.testing.assert_close(predict(pos, -magmom), flip * T)
    R = rotation(3)
    m = magmom @ R.T if mode == "time_reversal" else magmom
    torch.testing.assert_close(predict(pos @ R.T, m), rotate(T, R, tm.rank))


@pytest.mark.parametrize(
    "mode, target",
    [
        ("time_reversal", dict(symmetry="i", time_reversal="odd")),
        ("time_reversal", dict(symmetry="i", axial=True)),
        ("collinear", dict(symmetry="i", axial=True)),
        ("collinear", dict(symmetry="i", axial=True, time_reversal="odd")),
    ],
)
def test_magnetic_polar_only_unrepresentable(mode, target):
    tm = TensorConverter(**target)
    with pytest.raises(ValueError):
        AtomicTensor(
            [max(tm.signature)] * 2,
            3,
            labelled_signature(tm),
            z2_sym_mode=mode,
            time_reversal=tm.time_reversal,
            polar_only=True,
        )


def test_odd_scalar_changes_sign():
    # a pseudoscalar stays odd, so it has no MLP and no bias
    head = AtomicTensor([0, 0], 3, {"0o": 1}, z2_sym_mode="parity")
    scramble(head)
    q = [random_ict((5, 2, 3), 1, seed=s)[0] for s in (1, 2)]
    flipped = [torch.stack([x[:, 0], -x[:, 1]], dim=1) for x in q]
    torch.testing.assert_close(head(flipped)[0], -head(q)[0])


@pytest.mark.parametrize(
    "signature, kwargs",
    [
        ({"1o": 1}, dict(z2_sym_mode="parity", time_reversal="odd")),
        ({1: 1}, dict(z2_sym_mode="none", time_reversal="odd")),
        ({"1e": 1}, dict(z2_sym_mode="parity", polar_only=True)),
        ({"0e": 1, "1e": 1}, dict(z2_sym_mode="parity", polar_only=True)),
        ({"1e": 1, "1o": 1}, dict(z2_sym_mode="parity")),
        ({"1e": 1, "1o": 1}, dict(z2_sym_mode="none")),
        ({1: 1}, dict(z2_sym_mode="parity")),
    ],
)
def test_unrepresentable_target(signature, kwargs):
    with pytest.raises(ValueError):
        AtomicTensor([1, 1], 3, signature, **kwargs)


def test_mixed_rank_parity():
    head = AtomicTensor([2], 3, {"0e": 1, "1o": 2, "2e": 1}, z2_sym_mode="parity")
    x = random_ict((5, 2, 3), 2, seed=2)[0]
    values = head([x])
    inverted = head([torch.stack([x[:, 0], -x[:, 1]], dim=1)])
    for rank, sign in [(0, 1), (1, -1), (2, 1)]:
        assert values[rank].abs().max() > 0
        torch.testing.assert_close(inverted[rank], sign * values[rank])


def test_no_parity_ignores_suffix():
    with pytest.warns(UserWarning):
        labelled = AtomicTensor([1], 3, {"1o": 1})
    plain = AtomicTensor([1], 3, {1: 1})
    plain.load_state_dict(labelled.state_dict())
    x = random_ict((5, 1, 3), 1, seed=1)[0]
    torch.testing.assert_close(labelled([x]), plain([x]))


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
        backbone.layer_max_L,
        3,
        labelled_signature(tm),
        z2_sym_mode="parity",
        time_reversal=tm.time_reversal,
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
    [
        (dict(symmetry="ijkl=jikl=klij"), 1),
        (dict(symmetry="ijkl"), 1),
        (dict(symmetry="ijk"), -1),
    ],
)
def test_head_weight_only_in_later_layers(target, sign):
    tm = TensorConverter(**target)
    head, features, pos = later_layers_head(tm)
    feats = features(pos)
    assert [x.shape[-1] for x in feats] == [9, 25]
    q = head(feats)
    T = tm.to_cartesian_tensor(q)
    assert T.abs().max() > 1e-3
    R = rotation(2)
    torch.testing.assert_close(
        tm.to_cartesian_tensor(head(features(pos @ R.T))), rotate(T, R, tm.rank)
    )
    torch.testing.assert_close(tm.to_cartesian_tensor(head(features(-pos))), sign * T)


def test_top_weight_reads_only_the_last_layer():
    tm = TensorConverter("ijkl=jikl=klij")
    head, features, pos = later_layers_head(tm)
    feats = features(pos)
    q = head(feats)
    changed = head([feats[0] + 1.0, feats[1]])
    torch.testing.assert_close(changed[4], q[4])
    assert (changed[2] - q[2]).abs().max() > 1e-3
    # a rank-4 ICT is covariant by itself, with no lower weight to hide an error
    R = rotation(2)
    torch.testing.assert_close(
        tm.to_cartesian_tensor({4: head(features(pos @ R.T))[4]}),
        rotate(tm.to_cartesian_tensor({4: q[4]}), R, 4),
    )
    # every parameter of the head is reached, so none idles in training
    sum(x.sum() for x in q.values()).backward()
    assert all(p.grad is not None for p in head.parameters())


def test_head_needs_layer_weights():
    kwargs = dict(z2_sym_mode="parity", time_reversal="even")
    # no layer holds the weight
    with pytest.raises(ValueError):
        AtomicTensor([2, 2], 3, {"4e": 1}, **kwargs)
    # a backbone with uneven layers, without saying so
    tm = TensorConverter("ijkl=jikl=klij")
    _, features, pos = later_layers_head(tm)
    head = AtomicTensor([4, 4], 3, labelled_signature(tm), **kwargs)
    with pytest.raises(ValueError):
        head(features(pos))
