from __future__ import annotations

from openquads.topology import synth


def test_every_category_produces_a_quad_mesh():
    assets = synth.corpus(seed=1, per_category=1)
    assert len(assets) == len(synth.CATEGORIES)
    for asset in assets:
        assert asset.mesh.faces, asset.name
        assert all(len(face) == 4 for face in asset.mesh.faces), asset.name


def test_corpus_is_deterministic():
    first = synth.corpus(seed=7, per_category=2)
    second = synth.corpus(seed=7, per_category=2)
    assert [(a.name, a.mesh.vertices) for a in first] == [(b.name, b.mesh.vertices) for b in second]


def test_thin_shell_is_two_separate_sheets_a_centimetre_apart():
    mesh = synth.thin_shell(gap=0.01)
    from openquads.metrics import measure

    counts = measure(mesh)["counts"]
    assert counts["shells"] == 2
    zs = {round(z, 3) for _, _, z in mesh.vertices}
    assert zs == {0.0, 0.01}


def test_close_parts_are_two_boxes_with_a_gap():
    mesh = synth.close_parts(gap=0.02)
    from openquads.metrics import measure

    counts = measure(mesh)["counts"]
    assert counts["shells"] == 2
    xs = [x for x, _, _ in mesh.vertices]
    assert min(xs) < 0 < max(xs)


def test_rod_is_anisotropic():
    mesh = synth.rod(length=4.0, width=0.1)
    xs = [x for x, _, _ in mesh.vertices]
    ys = [y for _, y, _ in mesh.vertices]
    assert (max(xs) - min(xs)) / (max(ys) - min(ys)) > 30
