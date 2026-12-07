from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from wm.demo import (
    DEMO_ATTACKS,
    apply_attack,
    bits_to_text,
    compare,
    decode,
    embed,
    load_model,
    repeat,
    text_to_bits,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/final/warm0/runs"


@pytest.fixture(scope="module")
def models():
    return {
        "FGAS": load_model(RUNS / "hard_fgas_warm0_s42/best.pt"),
        "Uniform": load_model(RUNS / "hard_uniform_warm0_s42/best.pt"),
    }


def _textured_image():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (180, 240, 3), dtype=np.uint8))


@pytest.mark.parametrize(
    "text, expected",
    [
        ("CMPE", "CMPE"),
        ("AI", "AI  "),
        ("", "    "),
        ("CMPE258", "CMPE"),
    ],
)
def test_message_round_trip(text, expected):
    bits = text_to_bits(text)

    assert len(bits) == 32
    assert set(bits) <= {0, 1}
    assert bits_to_text(bits) == expected


@pytest.mark.parametrize("bits", [[0] * 31, [0] * 33, [2] * 32])
def test_invalid_bits_are_rejected(bits):
    with pytest.raises(ValueError):
        bits_to_text(bits)


def test_checkpoint_embed_resize_decode():
    checkpoint = ROOT / "results/final/warm0/runs/hard_fgas_warm0_s42/best.pt"
    model = load_model(checkpoint)
    assert not model.training

    expected = text_to_bits("CMPE")

    # Use a synthetic image to exercise cropping and resizing.
    image = Image.new("RGB", (240, 180), (128, 128, 128))
    cover, watermarked, psnr = embed(model, image, "CMPE")

    assert cover.shape == (1, 3, 128, 128)
    assert watermarked.shape == cover.shape
    assert torch.isfinite(watermarked).all()
    assert watermarked.min().item() >= 0
    assert watermarked.max().item() <= 1
    assert np.isfinite(psnr)

    attacked = apply_attack(watermarked, "resize", 0.5)
    assert attacked.shape == watermarked.shape

    bits, text, errors = decode(model, attacked, expected)
    assert bits == expected
    assert text == "CMPE"
    assert errors == 0


def test_unsupported_attack_is_rejected():
    image = torch.zeros(1, 3, 128, 128)

    with pytest.raises(ValueError, match="Unsupported demo attack"):
        apply_attack(image, "unknown", 0.5)


@pytest.mark.parametrize("name", sorted(DEMO_ATTACKS))
def test_every_demo_attack_keeps_shape_and_range(name):
    image = torch.rand(1, 3, 128, 128)
    spec = DEMO_ATTACKS[name]

    for strength in (spec["minimum"], spec["value"], spec["maximum"]):
        attacked = apply_attack(image, name, strength, seed=0)
        assert attacked.shape == image.shape
        assert attacked.min().item() >= 0
        assert attacked.max().item() <= 1


@pytest.mark.parametrize("name", ["crop", "occlusion", "noise"])
def test_seed_makes_random_attacks_reproducible(name):
    image = torch.rand(1, 3, 128, 128)
    strength = DEMO_ATTACKS[name]["value"]

    first = apply_attack(image, name, strength, seed=7)
    second = apply_attack(image, name, strength, seed=7)
    other = apply_attack(image, name, strength, seed=8)

    assert torch.equal(first, second)
    assert not torch.equal(first, other)


def test_compare_runs_both_models(models):
    results = compare(models, _textured_image(), "CMPE", "crop", 0.65, seed=0)

    assert set(results) == {"FGAS", "Uniform"}
    for result in results.values():
        assert result["attacked"].shape == (1, 3, 128, 128)
        assert 0 <= result["errors"] <= 32
        assert len(result["decoded"]) == 4
        assert np.isfinite(result["psnr"])


def test_repeat_counts_whole_messages(models):
    summary = repeat(models, _textured_image(), "CMPE", "crop", 0.65, n=3, seed=0)

    assert set(summary) == {"FGAS", "Uniform"}
    for stats in summary.values():
        assert stats["n"] == 3
        assert 0 <= stats["correct"] <= 3
        assert 0.0 <= stats["bit_accuracy"] <= 1.0
