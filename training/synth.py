"""Synthetic coin renderer used to build CashCatch training data.

Labelled photographs of specific die varieties are not available in this
project, so the training set is rendered: a coin-like planchet with rim, central
device, legend ticks, mint mark and year, followed by a per-class mutation that
matches the visual signature of one error type.

Every render is deterministic for a given seed, and the splits use disjoint seed
ranges, so validation and test coins were never seen (or augmented) during
training.
"""

from __future__ import annotations

import io
import math
import random

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

CLASSES = (
    "No Error Detected",
    "Doubled Die",
    "Die Crack / Cud",
    "Off-Center Strike",
    "Clipped Planchet",
)

RENDER_SIZE = 256

_METALS = (
    (188, 128, 78),  # copper
    (176, 178, 182),  # silver
    (150, 152, 155),  # nickel
    (205, 168, 82),  # gold-toned
)

_BACKGROUNDS = (
    (24, 24, 28),
    (32, 30, 26),
    (18, 20, 24),
    (210, 208, 200),
    (232, 230, 224),
    (128, 126, 120),
    (58, 52, 44),
)


def _metal(rng: random.Random):
    base = rng.choice(_METALS)
    return tuple(int(max(0, min(255, channel + rng.randint(-14, 14)))) for channel in base)


def _shade(color, factor: float):
    return tuple(int(max(0, min(255, channel * factor))) for channel in color)


def _background(rng: random.Random):
    base = rng.choice(_BACKGROUNDS)
    return tuple(int(max(0, min(255, channel + rng.randint(-10, 10)))) for channel in base)


def _geometry(rng: random.Random):
    """Design primitives in units of the coin radius, centred on (0, 0)."""
    primitives = [
        ("ring", 0.94, max(0.02, rng.uniform(0.02, 0.05)), rng.uniform(0.7, 0.9)),
        ("ring", 0.86, 0.015, rng.uniform(0.8, 0.95)),
    ]
    # Keep the nuisance design simple: high design variance let the model memorise
    # individual coins instead of learning the class mutation.
    for _ in range(rng.randint(3, 5)):
        primitives.append(
            (
                "ellipse",
                rng.uniform(-0.24, 0.24),
                rng.uniform(-0.26, 0.22),
                rng.uniform(0.12, 0.24),
                rng.uniform(0.12, 0.26),
                rng.uniform(0.7, 1.15),
            )
        )
    count = 20
    start = rng.uniform(0, 2 * math.pi)
    for index in range(count):
        angle = start + index * (2 * math.pi / count)
        radius = 0.77
        primitives.append(
            (
                "tick",
                math.cos(angle) * radius,
                math.sin(angle) * radius,
                angle,
                rng.uniform(0.05, 0.09),
                rng.uniform(0.015, 0.025),
                rng.uniform(0.62, 1.1),
            )
        )
    primitives.append(
        (
            "blob",
            rng.uniform(-0.55, 0.55),
            rng.uniform(0.6, 0.72),
            rng.uniform(0.03, 0.05),
            rng.uniform(0.8, 1.2),
        )
    )
    for index in range(rng.randint(3, 5)):
        primitives.append(
            (
                "blob",
                -0.28 + index * 0.14,
                rng.uniform(0.42, 0.5),
                rng.uniform(0.02, 0.035),
                rng.uniform(0.7, 1.1),
            )
        )
    return primitives


def _draw_geometry(paint, primitives, cx, cy, radius, color, brightness=1.0):
    for primitive in primitives:
        kind = primitive[0]
        if kind == "ring":
            _, edge, thickness, tone = primitive
            extent = edge * radius
            paint.ellipse(
                [cx - extent, cy - extent, cx + extent, cy + extent],
                outline=_shade(color, tone * brightness),
                width=max(1, int(thickness * radius)),
            )
        elif kind == "ellipse":
            _, ox, oy, ew, eh, tone = primitive
            x = cx + ox * radius
            y = cy + oy * radius
            paint.ellipse(
                [x - ew * radius / 2, y - eh * radius / 2, x + ew * radius / 2, y + eh * radius / 2],
                outline=_shade(color, tone * brightness),
                width=max(1, int(0.012 * radius)),
            )
        elif kind == "tick":
            _, tx, ty, angle, length, thickness, tone = primitive
            x0, y0 = cx + tx * radius, cy + ty * radius
            x1 = x0 + math.cos(angle) * length * radius
            y1 = y0 + math.sin(angle) * length * radius
            paint.line(
                [x0, y0, x1, y1],
                fill=_shade(color, tone * brightness),
                width=max(1, int(thickness * radius)),
            )
        elif kind == "blob":
            _, bx, by, size, tone = primitive
            x, y = cx + bx * radius, cy + by * radius
            extent = size * radius
            paint.ellipse(
                [x - extent, y - extent, x + extent, y + extent],
                fill=_shade(color, tone * brightness),
            )


def _draw_crack(paint, rng, cx, cy, radius, color):
    tone = _shade(color, rng.uniform(1.5, 1.9))
    angle = rng.uniform(0, 2 * math.pi)
    x = cx + math.cos(angle) * radius * rng.uniform(0.85, 0.98)
    y = cy + math.sin(angle) * radius * rng.uniform(0.85, 0.98)
    heading = angle + math.pi + rng.uniform(-0.4, 0.4)
    width = max(3, int(radius * rng.uniform(0.014, 0.024)))
    for _ in range(rng.randint(8, 14)):
        heading += rng.uniform(-0.5, 0.5)
        length = radius * rng.uniform(0.12, 0.22)
        next_x = x + math.cos(heading) * length
        next_y = y + math.sin(heading) * length
        paint.line([x, y, next_x, next_y], fill=tone, width=width)
        x, y = next_x, next_y
        if rng.random() < 0.3:
            branch = heading + rng.choice((-1, 1)) * rng.uniform(0.5, 1.1)
            branch_length = radius * rng.uniform(0.05, 0.1)
            paint.line(
                [x, y, x + math.cos(branch) * branch_length, y + math.sin(branch) * branch_length],
                fill=tone,
                width=max(1, width - 1),
            )
    if True:  # cud: raised metal blob at the rim, always present with a crack
        blob_angle = rng.uniform(0, 2 * math.pi)
        bx = cx + math.cos(blob_angle) * radius * rng.uniform(0.8, 0.92)
        by = cy + math.sin(blob_angle) * radius * rng.uniform(0.8, 0.92)
        size = radius * rng.uniform(0.15, 0.25)
        points = []
        for index in range(9):
            spoke = 2 * math.pi * index / 9
            spoke_radius = size * rng.uniform(0.6, 1.0)
            points.append((bx + math.cos(spoke) * spoke_radius, by + math.sin(spoke) * spoke_radius))
        paint.polygon(points, fill=_shade(color, 1.35))


def _draw_clip(paint, rng, cx, cy, radius, background, color):
    """Remove a chord-shaped segment, leaving a straight cut with bright metal."""
    angle = rng.uniform(0, 2 * math.pi)
    distance = radius * rng.uniform(0.25, 0.5)
    normal_x, normal_y = math.cos(angle), math.sin(angle)
    tangent_x, tangent_y = -normal_y, normal_x
    px, py = cx + normal_x * distance, cy + normal_y * distance
    far = RENDER_SIZE * 3
    # Only the half-plane beyond the chord is removed, so the coin keeps its body.
    corners = [
        (px - tangent_x * far, py - tangent_y * far),
        (px + tangent_x * far, py + tangent_y * far),
        (px + tangent_x * far + normal_x * far, py + tangent_y * far + normal_y * far),
        (px - tangent_x * far + normal_x * far, py - tangent_y * far + normal_y * far),
    ]
    paint.polygon(corners, fill=background)
    paint.line(
        [px + tangent_x * radius, py + tangent_y * radius, px - tangent_x * radius, py - tangent_y * radius],
        fill=_shade(color, 1.3),
        width=max(1, int(radius * 0.02)),
    )


def render(seed: int, error_type: str) -> Image.Image:
    """Render one synthetic coin photo for ``error_type``."""
    if error_type not in CLASSES:
        raise ValueError(f"unknown class {error_type!r}")

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed % (2**32))

    background = _background(rng)
    image = Image.new("RGB", (RENDER_SIZE, RENDER_SIZE), background)
    paint = ImageDraw.Draw(image)

    radius = rng.randint(94, 112)
    cx = RENDER_SIZE // 2 + rng.randint(-7, 7)
    cy = RENDER_SIZE // 2 + rng.randint(-7, 7)
    color = _metal(rng)
    paint.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=color)

    design_cx, design_cy, design_radius = cx, cy, radius
    if error_type == "Off-Center Strike":
        angle = rng.uniform(0, 2 * math.pi)
        shift = rng.uniform(0.3, 0.45) * radius
        design_cx = cx + math.cos(angle) * shift
        design_cy = cy + math.sin(angle) * shift
        design_radius = radius * rng.uniform(0.97, 1.0)

    primitives = _geometry(random.Random((seed * 7919 + 13) % (2**31)))

    layer = Image.new("RGBA", (RENDER_SIZE, RENDER_SIZE), (0, 0, 0, 0))
    _draw_geometry(ImageDraw.Draw(layer), primitives, design_cx, design_cy, design_radius, color)

    if error_type == "Doubled Die":
        # Offsets are sized so the doubling survives the model's input resize:
        # at 0.06-0.10 r the ghost edge lands 4-8 px away at 128 px input.
        offset_x = rng.choice((-1, 1)) * rng.uniform(0.06, 0.1) * radius
        offset_y = rng.choice((-1, 1)) * rng.uniform(0.05, 0.09) * radius
        ghost = Image.new("RGBA", (RENDER_SIZE, RENDER_SIZE), (0, 0, 0, 0))
        _draw_geometry(
            ImageDraw.Draw(ghost),
            primitives,
            design_cx + offset_x,
            design_cy + offset_y,
            design_radius,
            color,
            brightness=0.85,
        )
        layer = Image.alpha_composite(layer, ghost)

    planchet = Image.new("L", (RENDER_SIZE, RENDER_SIZE), 0)
    ImageDraw.Draw(planchet).ellipse(
        [cx - radius, cy - radius, cx + radius, cy + radius], fill=255
    )
    layer.putalpha(ImageChops.multiply(layer.getchannel("A"), planchet))
    image.paste(layer, (0, 0), layer)

    if error_type == "Die Crack / Cud":
        _draw_crack(paint, rng, cx, cy, radius, color)
    elif error_type == "Clipped Planchet":
        _draw_clip(paint, rng, cx, cy, radius, background, color)

    array = np.asarray(image, dtype=np.float32)
    ys, xs = np.mgrid[0:RENDER_SIZE, 0:RENDER_SIZE].astype(np.float32)
    light_angle = rng.uniform(0, 2 * math.pi)
    ramp = xs * math.cos(light_angle) + ys * math.sin(light_angle)
    ramp = (ramp - ramp.min()) / max(float(ramp.max() - ramp.min()), 1e-6)
    array *= (0.84 + 0.3 * ramp)[..., None]
    array = (array - 128.0) * rng.uniform(0.88, 1.14) + 128.0 + rng.uniform(-12, 12)
    array += np_rng.normal(0.0, rng.uniform(1.5, 5.0), array.shape)
    image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), "RGB")

    if rng.random() < 0.55:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.1)))
    if rng.random() < 0.45:
        # Rotate with expansion, then center-crop, so no empty corners are added.
        rotated = image.rotate(rng.uniform(-30, 30), resample=Image.BILINEAR, expand=True)
        offset = ((rotated.width - RENDER_SIZE) // 2, (rotated.height - RENDER_SIZE) // 2)
        image = rotated.crop(
            (offset[0], offset[1], offset[0] + RENDER_SIZE, offset[1] + RENDER_SIZE)
        )
    if rng.random() < 0.5:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=rng.randint(55, 95))
        buffer.seek(0)
        image = Image.open(buffer).convert("RGB")
    return image


def render_array(seed: int, error_type: str, size: int) -> np.ndarray:
    """Render at ``size`` and return a uint8 array ready for training."""
    image = render(seed, error_type).resize((size, size), Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8)
