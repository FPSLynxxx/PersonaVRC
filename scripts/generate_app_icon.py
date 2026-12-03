#!/usr/bin/env python3
"""
Generate a visionOS 3-layer 1024x1024 AppIcon.solidimagestack:
  - Back.png   : Opaque 24-bit RGB deep obsidian-indigo radial gradient
  - Middle.png : 32-bit RGBA translucent neural iris / sensor rings
  - Front.png  : 32-bit RGBA crisp cyan-emerald gaze reticle + pulse ring

Zero external dependencies (pure Python zlib + struct PNG writer) so it runs
reliably on both Windows and GitHub Actions macOS runners.
"""

import json
import math
import os
import struct
import zlib

SIZE = 1024
OUT_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "visionos-app",
    "Resources",
    "Assets.xcassets",
)


def write_png(path: str, width: int, height: int, rgba_or_rgb: bytes, has_alpha: bool) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    color_type = 6 if has_alpha else 2
    stride = width * (4 if has_alpha else 3)

    raw = bytearray()
    for y in range(height):
        raw.append(0)  # Filter type 0 (None)
        row_start = y * stride
        raw.extend(rgba_or_rgb[row_start : row_start + stride])

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def clamp_byte(v: float) -> int:
    if v <= 0.0:
        return 0
    if v >= 255.0:
        return 255
    return int(v + 0.5)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def generate_layers() -> tuple[bytes, bytes, bytes]:
    back = bytearray(SIZE * SIZE * 3)
    middle = bytearray(SIZE * SIZE * 4)
    front = bytearray(SIZE * SIZE * 4)

    cx = SIZE * 0.5
    cy = SIZE * 0.5
    inv_r = 1.0 / (SIZE * 0.5)

    for y in range(SIZE):
        dy = (y - cy) * inv_r
        row_b = y * SIZE * 3
        row_m = y * SIZE * 4
        for x in range(SIZE):
            dx = (x - cx) * inv_r
            r = math.hypot(dx, dy)
            ang = math.atan2(dy, dx)

            # --- Back Layer (Opaque 24-bit RGB): deep Tokyo Night obsidian -> indigo glow ---
            glow = math.exp(-r * r * 2.4)
            br = 11.0 + 18.0 * glow + 6.0 * (1.0 - min(1.0, r))
            bg = 16.0 + 34.0 * glow + 12.0 * max(0.0, -dy)
            bb = 30.0 + 68.0 * glow + 18.0 * max(0.0, dx)
            bi = row_b + x * 3
            back[bi] = clamp_byte(br)
            back[bi + 1] = clamp_byte(bg)
            back[bi + 2] = clamp_byte(bb)

            # --- Middle Layer (RGBA): concentric orbital sensor rings + iris aperture ---
            ring_outer = math.exp(-((r - 0.62) ** 2) / 0.0012)
            ring_mid = math.exp(-((r - 0.44) ** 2) / 0.0009)
            ticks = 0.5 + 0.5 * math.cos(ang * 24.0)
            tick_ring = math.exp(-((r - 0.53) ** 2) / 0.00045) * (0.25 + 0.75 * (ticks ** 4))

            # Subtle almond eye contour (y^2 / b^2 + x^2 / a^2 with pinched corners)
            eye_y = 0.28 * math.cos(min(math.pi * 0.5, abs(dx) * 2.35))
            eye_dist = abs(abs(dy) - eye_y) if abs(dx) < 0.66 else 1.0
            eye_contour = math.exp(-(eye_dist ** 2) / 0.00055) * smoothstep(0.68, 0.56, abs(dx))

            ma = min(1.0, 0.55 * ring_outer + 0.75 * ring_mid + 0.60 * tick_ring + 0.85 * eye_contour)
            if ma > 0.004:
                mr = 64.0 * ring_outer + 90.0 * ring_mid + 125.0 * eye_contour
                mg = 160.0 * ring_outer + 215.0 * ring_mid + 245.0 * eye_contour
                mb = 255.0
                mi = row_m + x * 4
                middle[mi] = clamp_byte(mr / max(0.35, ma))
                middle[mi + 1] = clamp_byte(mg / max(0.35, ma))
                middle[mi + 2] = clamp_byte(mb)
                middle[mi + 3] = clamp_byte(ma * 255.0)

            # --- Front Layer (RGBA): crisp gaze iris core + specular highlight + 90Hz reticle ---
            iris_body = smoothstep(0.24, 0.21, r) * (0.45 + 0.55 * smoothstep(0.08, 0.19, r))
            iris_rim = math.exp(-((r - 0.22) ** 2) / 0.00035)
            pupil = smoothstep(0.11, 0.085, r)
            spec = math.exp(-(((dx + 0.07) ** 2 + (dy + 0.07) ** 2)) / 0.0016)
            cross = (
                (math.exp(-(dx * dx) / 0.00009) + math.exp(-(dy * dy) / 0.00009))
                * smoothstep(0.26, 0.29, r)
                * smoothstep(0.41, 0.37, r)
            )

            fa = min(1.0, 0.92 * iris_body + 0.95 * iris_rim + 0.95 * spec + 0.85 * cross)
            if fa > 0.004:
                fr = 45.0 * iris_body + 120.0 * iris_rim + 255.0 * spec + 115.0 * cross
                fg = 225.0 * iris_body + 245.0 * iris_rim + 255.0 * spec + 255.0 * cross
                fb = 205.0 * iris_body + 255.0 * iris_rim + 255.0 * spec + 215.0 * cross
                # Darken pupil center
                dark = 1.0 - 0.82 * pupil * (1.0 - spec)
                fi = row_m + x * 4
                front[fi] = clamp_byte(fr * dark)
                front[fi + 1] = clamp_byte(fg * dark)
                front[fi + 2] = clamp_byte(fb * dark)
                front[fi + 3] = clamp_byte(fa * 255.0)

    return bytes(back), bytes(middle), bytes(front)


def write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def main() -> None:
    back, middle, front = generate_layers()
    stack = os.path.join(OUT_ROOT, "AppIcon.solidimagestack")

    write_json(os.path.join(OUT_ROOT, "Contents.json"), {"info": {"author": "xcode", "version": 1}})
    write_json(
        os.path.join(stack, "Contents.json"),
        {
            "info": {"author": "xcode", "version": 1},
            "layers": [
                {"filename": "Front.imagestacklayer"},
                {"filename": "Middle.imagestacklayer"},
                {"filename": "Back.imagestacklayer"},
            ],
        },
    )

    layers = [
        ("Back", back, False),
        ("Middle", middle, True),
        ("Front", front, True),
    ]
    for name, pixels, has_alpha in layers:
        layer_dir = os.path.join(stack, f"{name}.imagestacklayer")
        imageset_dir = os.path.join(layer_dir, "Content.imageset")
        write_json(os.path.join(layer_dir, "Contents.json"), {"info": {"author": "xcode", "version": 1}})
        write_json(
            os.path.join(imageset_dir, "Contents.json"),
            {
                "images": [{"filename": f"{name}.png", "idiom": "vision", "scale": "2x"}],
                "info": {"author": "xcode", "version": 1},
            },
        )
        write_png(os.path.join(imageset_dir, f"{name}.png"), SIZE, SIZE, pixels, has_alpha)

    print(f"Generated 3-layer visionOS AppIcon.solidimagestack at {stack}")


if __name__ == "__main__":
    main()
