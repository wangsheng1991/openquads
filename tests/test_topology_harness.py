from __future__ import annotations

from openquads.topology import dataset, harness, synth
from openquads.topology.anchors import extract


def test_examples_carry_four_positives_per_quad():
    asset = synth.SyntheticAsset("flat", "flat", synth.grid_plane(2, 2))
    anchors = extract(asset.mesh)
    examples = dataset.examples_for(anchors, width=12)
    assert len(examples) == 4
    assert all(example.positive_count == 4 for example in examples)


def test_dataset_build_covers_every_centroid():
    assets = synth.corpus(seed=0, per_category=1)
    examples = dataset.build(assets, width=10)
    total_faces = sum(len(a.mesh.faces) for a in assets)
    assert len(examples) == total_faces


def test_harness_reports_per_category():
    assets = synth.corpus(seed=0, per_category=1)
    result = harness.evaluate(assets, harness.nearest_linker, with_score=False)
    assert set(result["by_category"]) == set(synth.CATEGORIES)
    assert result["overall"]["assets"] == len(assets)
    assert 0.0 <= result["overall"]["face_recall"] <= 1.0


def test_markdown_has_the_headline_numbers():
    assets = synth.corpus(seed=0, per_category=1)
    result = harness.evaluate(assets, harness.nearest_linker, with_score=False)
    text = harness.to_markdown(result)
    assert "# G2 link probe" in text
    assert "| category |" in text
    assert "**all**" in text


def test_with_mesh_hands_back_what_the_linker_built():
    asset = synth.SyntheticAsset("flat", "flat", synth.grid_plane(2, 2))
    result = harness.evaluate_asset(
        asset, harness.nearest_linker, with_score=False, with_mesh=True
    )
    assert result.mesh is not None
    assert len(result.mesh.faces) == result.built_faces

    lean = harness.evaluate_asset(asset, harness.nearest_linker, with_score=False)
    assert lean.mesh is None
