import numpy as np
from PIL import Image, ImageOps
import torch
from wm.attacks import build_attack
from wm.models import build_model


def _blur_params(sigma):
    kernel_size = 2 * max(1, round(2 * sigma)) + 1  # odd, about 4 sigma + 1 wide
    return {"type": "blur", "kernel_size": kernel_size, "sigma": sigma}


# Attacks offered in the demo. Each slider sets one fixed, deterministic strength;
# "trained" is the strength used during training, shown next to the slider.
DEMO_ATTACKS = {
    "clean": {"label": "No attack", "minimum": 0.0, "maximum": 1.0, "value": 1.0, "step": 1.0,
              "trained": "-", "params": lambda s: {"type": "clean"}},
    "crop": {"label": "Area kept", "minimum": 0.2, "maximum": 1.0, "value": 0.65, "step": 0.05,
             "trained": "0.5-0.8", "params": lambda s: {"type": "crop", "keep": s}},
    "resize": {"label": "Resize scale", "minimum": 0.1, "maximum": 1.0, "value": 0.5, "step": 0.05,
               "trained": "0.25", "params": lambda s: {"type": "resize", "scale": s}},
    "jpeg": {"label": "JPEG quality (real JPEG)", "minimum": 5, "maximum": 95, "value": 50, "step": 5,
             "trained": "50-90 (differentiable JPEG)",
             "params": lambda s: {"type": "jpeg_real", "quality": int(round(s))}},
    "noise": {"label": "Noise std", "minimum": 0.0, "maximum": 0.3, "value": 0.1, "step": 0.01,
              "trained": "0.1", "params": lambda s: {"type": "noise", "std": s}},
    "blur": {"label": "Blur sigma", "minimum": 0.5, "maximum": 5.0, "value": 2.0, "step": 0.25,
             "trained": "2 (9x9 kernel)", "params": _blur_params},
    "brightness": {"label": "Brightness factor", "minimum": 0.1, "maximum": 2.0, "value": 0.5, "step": 0.05,
                   "trained": "0.3-1.7",
                   "params": lambda s: {"type": "brightness", "min_factor": s, "max_factor": s}},
    "occlusion": {"label": "Area covered", "minimum": 0.05, "maximum": 0.6, "value": 0.25, "step": 0.05,
                  "trained": "0.1-0.25",
                  "params": lambda s: {"type": "occlusion", "area": s, "fill": 0.5}},
}


def text_to_bits(text: str) -> list[int]:
    """Encode up to four ASCII characters as 32 bits, padding with spaces."""
    message = text[:4].encode("ascii", errors="replace").ljust(4, b" ")
    return [(byte >> shift) & 1 for byte in message for shift in range(7, -1, -1)]


def bits_to_text(bits: list[int]) -> str:
    """Decode 32 bits into four characters."""
    if len(bits) != 32 or any(bit not in (0, 1) for bit in bits):
        raise ValueError("Expected exactly 32 binary bits.")

    message = bytes(
        sum(bits[start + offset] << (7 - offset) for offset in range(8))
        for start in range(0, 32, 8)
    )
    return message.decode("ascii", errors="replace")


def load_model(checkpoint):
    """Load the team's trained watermark model for CPU inference."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_model(saved["cfg"])
    model.load_state_dict(saved["model"])
    return model.eval()


@torch.inference_mode()
def apply_attack(image, name, strength, seed=None):
    """Apply the selected distortion to a watermarked image.

    With `seed`, the random parts (crop window, occluded rectangle, noise) are
    reproducible, so two models can be attacked in exactly the same way.
    """
    if name not in DEMO_ATTACKS:
        raise ValueError(f"Unsupported demo attack: {name}")
    params = DEMO_ATTACKS[name]["params"](float(strength))
    attack = build_attack(f"demo_{name}", params)
    if seed is None:
        return attack(image)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return attack(image)


@torch.inference_mode()
def decode(model, image, expected_bits):
    """Recover the message and count incorrect bits for one image."""
    bits = (model.decoder(image)[0] > 0).int().tolist()
    errors = sum(actual != expected for actual, expected in zip(bits, expected_bits))
    return bits, bits_to_text(bits), errors


@torch.inference_mode()
def embed(model, image, text):
    """Return the prepared cover, watermarked tensor, and PSNR in dB."""
    prepared = ImageOps.fit(
        image.convert("RGB"), (128, 128), method=Image.Resampling.BILINEAR
    )
    pixels = np.array(prepared, dtype=np.float32) / 255.0
    cover = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
    message = torch.tensor([text_to_bits(text)], dtype=torch.float32)

    watermarked = model.encoder(cover, message)
    mse = (watermarked - cover).square().mean().item()
    psnr = float("inf") if mse == 0 else -10 * np.log10(mse)
    return cover, watermarked, float(psnr)


def compare(models, image, text, attack, strength, seed=0):
    """Embed, attack (same seed for every model) and decode with each model.

    `models` maps a display name to a loaded model; returns {name: result dict}.
    """
    expected = text_to_bits(text)
    results = {}
    for name, model in models.items():
        cover, watermarked, psnr = embed(model, image, text)
        attacked = apply_attack(watermarked, attack, strength, seed=seed)
        _, decoded, errors = decode(model, attacked, expected)
        results[name] = {"cover": cover, "watermarked": watermarked, "attacked": attacked,
                         "decoded": decoded, "errors": errors, "psnr": psnr}
    return results


def repeat(models, image, text, attack, strength, n=20, seed=0):
    """Run `compare` with seeds seed..seed+n-1 and summarise each model.

    Returns {name: {"correct": whole messages decoded, "n": n, "bit_accuracy": mean}}.
    """
    expected = text_to_bits(text)
    summary = {name: {"correct": 0, "n": n, "bit_accuracy": 0.0} for name in models}
    # Watermark once per model; only the attack changes between repeats.
    watermarked = {name: embed(model, image, text)[1] for name, model in models.items()}
    for offset in range(n):
        for name, model in models.items():
            attacked = apply_attack(watermarked[name], attack, strength, seed=seed + offset)
            _, _, errors = decode(model, attacked, expected)
            summary[name]["correct"] += int(errors == 0)
            summary[name]["bit_accuracy"] += (32 - errors) / 32 / n
    return summary
