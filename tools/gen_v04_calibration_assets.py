#!/usr/bin/env python3
"""Deterministic generator for Vectis V0.4 M20 Linear HDR & Exposure Calibration Assets.

Uses Python standard library only (zero external dependencies).
Generates under artifacts/v04/assets/calibration/:
  - 6 crisp RGBA8 PNG textures (gray18, 12-step grayscale, 7-step HDR highlight ladder,
    12 saturated + ColorChecker swatches, board header & gray18 labels)
  - 9 glTF 2.0 assets (+ external .bin buffers):
      * 7 strict M2-compatible assets (OPAQUE, baseColorTexture/Factor, TEXCOORD_0, no extensions)
      * 2 HDR emissive assets using KHR_materials_emissive_strength
  - Vectis KDL world (world/world.vworld + world/layers/base_calibration.vlayer)
  - reference_values.json (exact IEC 61966-2-1 linear RGB, ACES exposure ground truth, SHA-256s)
  - README.md (technical specification, layout table, exposure math, regeneration command)
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "artifacts" / "v04" / "assets" / "calibration"

GENERATOR_NAME = "vectis-v04-calibration-gen/1.0"
EXPOSURE_LEVELS = (0.5, 1.0, 2.0)

# Matte dark backing linear reflectance (0.02 -> sRGB u8 = 38 -> linear 0.0193823610)
BACKING_LINEAR = 0.02
BACKING_SRGB_U8 = (38, 38, 38)
LABEL_TEXT_SRGB_U8 = (218, 218, 218)
LABEL_ACCENT_SRGB_U8 = (242, 200, 92)

# World mounting parameters for world/world.vworld (chunk (0, 0), single chunk, grounded y=0)
WORLD_POSITION = (16.0, 0.0, 16.0)
WORLD_HALF_EXTENTS = (1.0, 1.0, 1.0)
WORLD_TINT = (1.0, 1.0, 1.0)
WORLD_SUN_AZIMUTH_DEG = 90.0
WORLD_SUN_ELEVATION_DEG = 30.0

# 12-step monotonic grayscale ramp target linear reflectances
GRAYSCALE_TARGETS: list[tuple[str, float, str]] = [
    ("gray_step_00", 0.0005, ".0005"),
    ("gray_step_01", 0.002, ".002"),
    ("gray_step_02", 0.01, ".01"),
    ("gray_step_03", 0.03, ".03"),
    ("gray_step_04", 0.06, ".06"),
    ("gray_step_05", 0.10, ".10"),
    ("gray_step_06", 0.18, ".18"),
    ("gray_step_07", 0.30, ".30"),
    ("gray_step_08", 0.45, ".45"),
    ("gray_step_09", 0.62, ".62"),
    ("gray_step_10", 0.80, ".80"),
    ("gray_step_11", 0.95, ".95"),
]

# 7-step HDR highlight ladder luminances
HIGHLIGHT_STEPS: list[tuple[str, float, str]] = [
    ("highlight_step_0", 0.25, "0.25"),
    ("highlight_step_1", 0.5, "0.5"),
    ("highlight_step_2", 1.0, "1.0"),
    ("highlight_step_3", 2.0, "2.0"),
    ("highlight_step_4", 4.0, "4.0"),
    ("highlight_step_5", 8.0, "8.0"),
    ("highlight_step_6", 16.0, "16.0"),
]

# 12 saturated primary/secondary + ColorChecker-style reference swatches (6 cols x 2 rows)
COLOR_SWATCHES: list[dict[str, Any]] = [
    # Row 0: Pure sRGB primaries & secondaries
    {"id": "swatch_pure_red", "label": "RED", "row": 0, "col": 0, "srgb_u8": (255, 0, 0), "category": "saturated_primary"},
    {"id": "swatch_pure_green", "label": "GRN", "row": 0, "col": 1, "srgb_u8": (0, 255, 0), "category": "saturated_primary"},
    {"id": "swatch_pure_blue", "label": "BLU", "row": 0, "col": 2, "srgb_u8": (0, 0, 255), "category": "saturated_primary"},
    {"id": "swatch_pure_cyan", "label": "CYN", "row": 0, "col": 3, "srgb_u8": (0, 255, 255), "category": "saturated_secondary"},
    {"id": "swatch_pure_magenta", "label": "MAG", "row": 0, "col": 4, "srgb_u8": (255, 0, 255), "category": "saturated_secondary"},
    {"id": "swatch_pure_yellow", "label": "YEL", "row": 0, "col": 5, "srgb_u8": (255, 255, 0), "category": "saturated_secondary"},
    # Row 1: ColorChecker-style natural/architectural/neutral references
    {"id": "swatch_light_skin", "label": "SKIN", "row": 1, "col": 0, "srgb_u8": (194, 150, 130), "category": "colorchecker_natural"},
    {"id": "swatch_foliage", "label": "FOL", "row": 1, "col": 1, "srgb_u8": (87, 108, 67), "category": "colorchecker_natural"},
    {"id": "swatch_blue_sky", "label": "SKY", "row": 1, "col": 2, "srgb_u8": (98, 122, 157), "category": "colorchecker_natural"},
    {"id": "swatch_brick", "label": "BRK", "row": 1, "col": 3, "srgb_u8": (193, 90, 99), "category": "colorchecker_architectural"},
    {"id": "swatch_ref_white", "label": "WHT", "row": 1, "col": 4, "srgb_u8": (243, 243, 242), "category": "colorchecker_neutral"},
    {"id": "swatch_near_black", "label": "BLK", "row": 1, "col": 5, "srgb_u8": (16, 16, 16), "category": "colorchecker_neutral"},
]


# -----------------------------------------------------------------------------
# Exact IEC 61966-2-1 sRGB <-> Linear & Vectis ACES Filmic Tonemap Math
# -----------------------------------------------------------------------------

def srgb_u8_to_linear_ch(u8: int) -> float:
    """Exact IEC 61966-2-1 electro-optical transfer function (sRGB u8 -> linear float)."""
    c = u8 / 255.0
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb_float_ch(lin: float) -> float:
    """Exact IEC 61966-2-1 opto-electronic transfer function (linear float -> sRGB float).

    Matches shaders/city.hlsl::toSrgb verbatim.
    """
    c = max(0.0, min(1.0, lin))
    if c <= 0.0031308:
        return 12.92 * c
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def linear_to_srgb_u8_ch(lin: float) -> int:
    """Quantize linear [0, 1] channel to nearest 8-bit IEC 61966-2-1 sRGB integer."""
    s = linear_to_srgb_float_ch(lin)
    return max(0, min(255, int(math.floor(s * 255.0 + 0.5))))


def srgb_rgb_to_linear(rgb: tuple[int, int, int]) -> list[float]:
    return [round(srgb_u8_to_linear_ch(c), 10) for c in rgb]


def aces_narkowicz_ch(x: float) -> float:
    """Krzysztof Narkowicz ACES filmic approximation matching shaders/city.hlsl::tone."""
    c = max(0.0, x)
    val = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)
    return max(0.0, min(1.0, val))


def evaluate_exposure_reference(pre_hdr_rgb: list[float]) -> dict[str, Any]:
    """Compute exact CPU ground truth across 0.5x / 1.0x / 2.0x exposure."""
    exposed: dict[str, list[float]] = {}
    aces_lin: dict[str, list[float]] = {}
    aces_srgb_f: dict[str, list[float]] = {}
    aces_srgb_u8: dict[str, list[int]] = {}
    for exp in EXPOSURE_LEVELS:
        key = f"{exp:.1f}"
        e_rgb = [max(0.0, c * exp) for c in pre_hdr_rgb]
        tm_rgb = [aces_narkowicz_ch(c) for c in e_rgb]
        sf_rgb = [linear_to_srgb_float_ch(c) for c in tm_rgb]
        su_rgb = [max(0, min(255, int(math.floor(s * 255.0 + 0.5)))) for s in sf_rgb]
        exposed[key] = [round(c, 10) for c in e_rgb]
        aces_lin[key] = [round(c, 10) for c in tm_rgb]
        aces_srgb_f[key] = [round(c, 10) for c in sf_rgb]
        aces_srgb_u8[key] = su_rgb
    return {
        "pre_tonemap_hdr": [round(c, 10) for c in pre_hdr_rgb],
        "exposed_hdr": exposed,
        "aces_tonemapped_linear": aces_lin,
        "aces_display_srgb_float": aces_srgb_f,
        "aces_display_srgb_u8": aces_srgb_u8,
    }


def sun_direction_from_angles(az_deg: float, el_deg: float) -> list[float]:
    """Matches crates/vectis-rhi-dx12/src/box_mrt.rs::sun_direction_from_angles."""
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    return [
        round(math.cos(el) * math.cos(az), 10),
        round(math.sin(el), 10),
        round(math.cos(el) * math.sin(az), 10),
    ]


# -----------------------------------------------------------------------------
# Pure-Python Deterministic RGBA8 PNG Writer & 5x7 Bitmap Font
# -----------------------------------------------------------------------------

FONT_5X7: dict[str, list[str]] = {
    " ": [".....", ".....", ".....", ".....", ".....", ".....", "....."],
    ".": [".....", ".....", ".....", ".....", ".....", "..##.", "..##."],
    "%": ["##..#", "##.#.", "..#..", ".#...", "#..##", "...##", "....."],
    "&": [".##..", "#..#.", ".##..", "#.#.#", "#..#.", ".##.#", "....."],
    "-": [".....", ".....", ".....", "#####", ".....", ".....", "....."],
    "/": ["....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."],
    ":": [".....", "..#..", "..#..", ".....", "..#..", "..#..", "....."],
    "(": ["...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."],
    ")": [".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."],
    "0": [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "2": [".###.", "#...#", "....#", "..##.", ".#...", "#....", "#####"],
    "3": [".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###."],
    "4": ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    "5": ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    "6": [".###.", "#....", "####.", "#...#", "#...#", "#...#", ".###."],
    "7": ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    "8": [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    "9": [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
    "A": [".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "B": ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
    "C": [".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."],
    "D": ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
    "F": ["#####", "#....", "#....", "####.", "#....", "#....", "#...."],
    "G": [".###.", "#...#", "#....", "#..##", "#...#", "#...#", ".###."],
    "H": ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "I": [".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "J": ["..###", "...#.", "...#.", "...#.", "#..#.", "#..#.", ".##.."],
    "K": ["#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"],
    "L": ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    "M": ["#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"],
    "N": ["#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "P": ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
    "Q": [".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"],
    "R": ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
    "S": [".####", "#....", "#....", ".###.", "....#", "....#", "####."],
    "T": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
    "U": ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "V": ["#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."],
    "W": ["#...#", "#...#", "#...#", "#...#", "#.#.#", "##.##", "#...#"],
    "X": ["#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"],
    "Y": ["#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."],
    "Z": ["#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"],
}


class RgbaCanvas:
    """Simple RGBA8 pixel buffer with deterministic PNG encoding."""

    def __init__(self, width: int, height: int, fill: tuple[int, int, int] = BACKING_SRGB_U8) -> None:
        self.width = width
        self.height = height
        r, g, b = fill
        self.pixels = bytearray([r, g, b, 255] * (width * height))

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, rgb: tuple[int, int, int]) -> None:
        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(self.width, x1)
        y1 = min(self.height, y1)
        if x0 >= x1 or y0 >= y1:
            return
        r, g, b = rgb
        row_bytes = bytes([r, g, b, 255]) * (x1 - x0)
        stride = self.width * 4
        for y in range(y0, y1):
            start = y * stride + x0 * 4
            self.pixels[start : start + len(row_bytes)] = row_bytes

    def get_rgb(self, x: int, y: int) -> tuple[int, int, int]:
        idx = (y * self.width + x) * 4
        return (self.pixels[idx], self.pixels[idx + 1], self.pixels[idx + 2])

    def draw_text_centered(
        self,
        text: str,
        cx: int,
        cy: int,
        scale: int = 2,
        rgb: tuple[int, int, int] = LABEL_TEXT_SRGB_U8,
    ) -> None:
        text_u = text.upper()
        glyph_w = 5 * scale
        glyph_h = 7 * scale
        step_x = 6 * scale
        total_w = len(text_u) * step_x - scale if text_u else 0
        start_x = cx - total_w // 2
        start_y = cy - glyph_h // 2
        for ci, ch in enumerate(text_u):
            glyph = FONT_5X7.get(ch, FONT_5X7[" "])
            gx = start_x + ci * step_x
            for gy_idx, row in enumerate(glyph):
                for gx_idx, bit in enumerate(row):
                    if bit == "#":
                        self.fill_rect(
                            gx + gx_idx * scale,
                            start_y + gy_idx * scale,
                            gx + (gx_idx + 1) * scale,
                            start_y + (gy_idx + 1) * scale,
                            rgb,
                        )

    def encode_png(self) -> bytes:
        def chunk(ctype: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 6, 0, 0, 0)
        stride = self.width * 4
        raw = bytearray()
        for y in range(self.height):
            raw.append(0)  # PNG filter type 0 (None)
            row_start = y * stride
            raw.extend(self.pixels[row_start : row_start + stride])
        idat = zlib.compress(bytes(raw), level=9)
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", idat)
            + chunk(b"IEND", b"")
        )


# -----------------------------------------------------------------------------
# Pure-Python glTF 2.0 + External .bin Builder (Strict Vectis M2 + HDR Spec)
# -----------------------------------------------------------------------------

def canon_f32(val: float) -> float:
    v = struct.unpack("<f", struct.pack("<f", float(val)))[0]
    return 0.0 if v == 0.0 else v


class MeshPrimitiveData:
    """Interleaved POSITION (3f) + NORMAL (3f) + TEXCOORD_0 (2f) triangle primitive."""

    def __init__(self, material_index: int, name: str = "") -> None:
        self.material_index = material_index
        self.name = name
        self.vertices: list[tuple[float, float, float, float, float, float, float, float]] = []
        self.indices: list[int] = []

    def add_quad(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        p3: tuple[float, float, float],
        normal: tuple[float, float, float],
        uv0: tuple[float, float],
        uv1: tuple[float, float],
        uv2: tuple[float, float],
        uv3: tuple[float, float],
    ) -> None:
        """Append CCW quad (p0, p1, p2) + (p0, p2, p3) and verify normal orientation."""
        base = len(self.vertices)
        nx, ny, nz = normal
        nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
        assert abs(nlen - 1.0) < 1e-6, f"Non-unit normal {normal}"
        e1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        e2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
        cx = e1[1] * e2[2] - e1[2] * e2[1]
        cy = e1[2] * e2[0] - e1[0] * e2[2]
        cz = e1[0] * e2[1] - e1[1] * e2[0]
        assert cx * nx + cy * ny + cz * nz > 0.0, f"Winding mismatch for normal {normal}"

        for p, uv in ((p0, uv0), (p1, uv1), (p2, uv2), (p3, uv3)):
            self.vertices.append((
                canon_f32(p[0]),
                canon_f32(p[1]),
                canon_f32(p[2]),
                canon_f32(nx),
                canon_f32(ny),
                canon_f32(nz),
                canon_f32(uv[0]),
                canon_f32(uv[1]),
            ))
        self.indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    def add_front_quad(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        z: float,
        u0: float = 0.0,
        v0: float = 0.0,
        u1: float = 1.0,
        v1: float = 1.0,
    ) -> None:
        """Append a +Z front-facing quad where v=v0 is top (y1) and v=v1 is bottom (y0)."""
        self.add_quad(
            (x0, y0, z),
            (x1, y0, z),
            (x1, y1, z),
            (x0, y1, z),
            (0.0, 0.0, 1.0),
            (u0, v1),
            (u1, v1),
            (u1, v0),
            (u0, v0),
        )

    def add_box(
        self,
        x0: float,
        y0: float,
        z0: float,
        x1: float,
        y1: float,
        z1: float,
        include_front: bool = True,
        include_back: bool = True,
        front_uv: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    ) -> None:
        """Append CCW axis-aligned box faces with outward normals."""
        u0, v0, u1, v1 = front_uv
        if include_front:
            self.add_front_quad(x0, y0, x1, y1, z1, u0, v0, u1, v1)
        if include_back:
            # -Z face
            self.add_quad(
                (x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0),
                (0.0, 0.0, -1.0),
                (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0),
            )
        # +X face
        self.add_quad(
            (x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1),
            (1.0, 0.0, 0.0),
            (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0),
        )
        # -X face
        self.add_quad(
            (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0),
        )
        # +Y face
        self.add_quad(
            (x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0),
            (0.0, 1.0, 0.0),
            (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0),
        )
        # -Y face
        self.add_quad(
            (x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1),
            (0.0, -1.0, 0.0),
            (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0),
        )

    def add_side_skirts(
        self, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float
    ) -> None:
        """Append only the 4 thin perimeter sides (+X, -X, +Y, -Y) of a raised tile."""
        self.add_box(x0, y0, z0, x1, y1, z1, include_front=False, include_back=False)


class GltfAssetBuilder:
    """Builds a validated glTF 2.0 document + 4-byte aligned external .bin payload."""

    def __init__(self, mesh_name: str, bin_uri: str, extensions_used: list[str] | None = None) -> None:
        self.mesh_name = mesh_name
        self.bin_uri = bin_uri
        self.extensions_used = list(extensions_used) if extensions_used else []
        self.images: list[dict[str, Any]] = []
        self.samplers: list[dict[str, Any]] = []
        self.textures: list[dict[str, Any]] = []
        self.materials: list[dict[str, Any]] = []
        self.primitives: list[MeshPrimitiveData] = []
        self._texture_map: dict[tuple[str, int], int] = {}

    def add_nearest_clamp_sampler(self) -> int:
        if not self.samplers:
            self.samplers.append({
                "magFilter": 9728,  # NEAREST
                "minFilter": 9728,  # NEAREST
                "wrapS": 33071,     # CLAMP_TO_EDGE
                "wrapT": 33071,     # CLAMP_TO_EDGE
            })
        return 0

    def add_texture(self, png_uri: str) -> int:
        sampler_idx = self.add_nearest_clamp_sampler()
        key = (png_uri, sampler_idx)
        if key in self._texture_map:
            return self._texture_map[key]
        img_idx = len(self.images)
        self.images.append({"mimeType": "image/png", "uri": png_uri})
        tex_idx = len(self.textures)
        self.textures.append({"sampler": sampler_idx, "source": img_idx})
        self._texture_map[key] = tex_idx
        return tex_idx

    def add_diffuse_material(
        self,
        name: str,
        base_color_factor: list[float],
        base_color_png: str | None = None,
    ) -> int:
        pbr: dict[str, Any] = {
            "baseColorFactor": [round(float(c), 10) for c in base_color_factor],
            "metallicFactor": 0.0,
            "roughnessFactor": 1.0,
        }
        if base_color_png is not None:
            tex_idx = self.add_texture(base_color_png)
            pbr["baseColorTexture"] = {"index": tex_idx, "texCoord": 0}
        mat: dict[str, Any] = {
            "alphaMode": "OPAQUE",
            "doubleSided": False,
            "name": name,
            "pbrMetallicRoughness": pbr,
        }
        idx = len(self.materials)
        self.materials.append(mat)
        return idx

    def add_hdr_emissive_material(
        self,
        name: str,
        emissive_strength: float,
        emissive_png: str,
    ) -> int:
        if "KHR_materials_emissive_strength" not in self.extensions_used:
            self.extensions_used.append("KHR_materials_emissive_strength")
        tex_idx = self.add_texture(emissive_png)
        mat: dict[str, Any] = {
            "alphaMode": "OPAQUE",
            "doubleSided": False,
            "emissiveFactor": [1.0, 1.0, 1.0],
            "emissiveTexture": {"index": tex_idx, "texCoord": 0},
            "extensions": {
                "KHR_materials_emissive_strength": {
                    "emissiveStrength": round(float(emissive_strength), 10),
                }
            },
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.0, 0.0, 0.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
        }
        idx = len(self.materials)
        self.materials.append(mat)
        return idx

    def add_primitive(self, prim: MeshPrimitiveData) -> int:
        assert prim.vertices and prim.indices and len(prim.indices) % 3 == 0
        idx = len(self.primitives)
        self.primitives.append(prim)
        return idx

    def build(self) -> tuple[dict[str, Any], bytes, dict[str, Any]]:
        bin_buf = bytearray()
        buffer_views: list[dict[str, Any]] = []
        accessors: list[dict[str, Any]] = []
        raw_primitives: list[dict[str, Any]] = []

        global_min = [math.inf, math.inf, math.inf]
        global_max = [-math.inf, -math.inf, -math.inf]
        total_vertices = 0
        total_indices = 0

        for prim in self.primitives:
            vcount = len(prim.vertices)
            icount = len(prim.indices)
            assert vcount <= 65535, "Primitive exceeds u16 index limit"
            total_vertices += vcount
            total_indices += icount

            # Vertex bufferView (32-byte interleaved stride, 4-byte aligned)
            assert len(bin_buf) % 4 == 0
            vb_offset = len(bin_buf)
            p_min = [math.inf, math.inf, math.inf]
            p_max = [-math.inf, -math.inf, -math.inf]
            n_min = [math.inf, math.inf, math.inf]
            n_max = [-math.inf, -math.inf, -math.inf]
            u_min = [math.inf, math.inf]
            u_max = [-math.inf, -math.inf]

            for v in prim.vertices:
                px, py, pz, nx, ny, nz, u, tv = v
                bin_buf.extend(struct.pack("<8f", px, py, pz, nx, ny, nz, u, tv))
                for k, c in enumerate((px, py, pz)):
                    p_min[k] = min(p_min[k], c)
                    p_max[k] = max(p_max[k], c)
                    global_min[k] = min(global_min[k], c)
                    global_max[k] = max(global_max[k], c)
                for k, c in enumerate((nx, ny, nz)):
                    n_min[k] = min(n_min[k], c)
                    n_max[k] = max(n_max[k], c)
                for k, c in enumerate((u, tv)):
                    u_min[k] = min(u_min[k], c)
                    u_max[k] = max(u_max[k], c)

            vb_len = len(bin_buf) - vb_offset
            assert vb_len == vcount * 32 and vb_len % 4 == 0
            vb_bv_idx = len(buffer_views)
            buffer_views.append({
                "buffer": 0,
                "byteLength": vb_len,
                "byteOffset": vb_offset,
                "byteStride": 32,
                "target": 34962,
            })

            pos_acc = len(accessors)
            accessors.append({
                "bufferView": vb_bv_idx,
                "byteOffset": 0,
                "componentType": 5126,
                "count": vcount,
                "max": [round(c, 7) for c in p_max],
                "min": [round(c, 7) for c in p_min],
                "type": "VEC3",
            })
            norm_acc = len(accessors)
            accessors.append({
                "bufferView": vb_bv_idx,
                "byteOffset": 12,
                "componentType": 5126,
                "count": vcount,
                "max": [round(c, 7) for c in n_max],
                "min": [round(c, 7) for c in n_min],
                "type": "VEC3",
            })
            uv_acc = len(accessors)
            accessors.append({
                "bufferView": vb_bv_idx,
                "byteOffset": 24,
                "componentType": 5126,
                "count": vcount,
                "max": [round(c, 7) for c in u_max],
                "min": [round(c, 7) for c in u_min],
                "type": "VEC2",
            })

            # Index bufferView (uint16, 4-byte aligned, no byteStride)
            assert len(bin_buf) % 4 == 0
            ib_offset = len(bin_buf)
            for idx_val in prim.indices:
                assert 0 <= idx_val < vcount
                bin_buf.extend(struct.pack("<H", idx_val))
            ib_raw_len = icount * 2
            while len(bin_buf) % 4 != 0:
                bin_buf.append(0)
            ib_bv_len = len(bin_buf) - ib_offset
            assert ib_bv_len % 4 == 0 and ib_bv_len >= ib_raw_len

            ib_bv_idx = len(buffer_views)
            buffer_views.append({
                "buffer": 0,
                "byteLength": ib_bv_len,
                "byteOffset": ib_offset,
                "target": 34963,
            })
            idx_acc = len(accessors)
            accessors.append({
                "bufferView": ib_bv_idx,
                "byteOffset": 0,
                "componentType": 5123,
                "count": icount,
                "max": [max(prim.indices)],
                "min": [min(prim.indices)],
                "type": "SCALAR",
            })

            raw_primitives.append({
                "attributes": {
                    "NORMAL": norm_acc,
                    "POSITION": pos_acc,
                    "TEXCOORD_0": uv_acc,
                },
                "indices": idx_acc,
                "material": prim.material_index,
                "mode": 4,
            })

        doc: dict[str, Any] = {
            "accessors": accessors,
            "asset": {
                "generator": GENERATOR_NAME,
                "version": "2.0",
            },
            "bufferViews": buffer_views,
            "buffers": [
                {
                    "byteLength": len(bin_buf),
                    "uri": self.bin_uri,
                }
            ],
            "materials": self.materials,
            "meshes": [
                {
                    "name": self.mesh_name,
                    "primitives": raw_primitives,
                }
            ],
            "nodes": [
                {
                    "mesh": 0,
                    "name": self.mesh_name,
                }
            ],
            "scene": 0,
            "scenes": [
                {
                    "name": f"{self.mesh_name}_scene",
                    "nodes": [0],
                }
            ],
        }
        if self.images:
            doc["images"] = self.images
        if self.samplers:
            doc["samplers"] = self.samplers
        if self.textures:
            doc["textures"] = self.textures
        if self.extensions_used:
            doc["extensionsUsed"] = sorted(self.extensions_used)

        meta = {
            "vertex_count": total_vertices,
            "index_count": total_indices,
            "triangle_count": total_indices // 3,
            "primitive_count": len(raw_primitives),
            "material_count": len(self.materials),
            "extensions_used": sorted(self.extensions_used),
            "m2_gltf_import_compatible": len(self.extensions_used) == 0,
            "local_bounds": {
                "min": [round(c, 7) for c in global_min],
                "max": [round(c, 7) for c in global_max],
            },
            "textures_referenced": [img["uri"] for img in self.images],
            "buffer_uri": self.bin_uri,
        }
        return doc, bytes(bin_buf), meta


# -----------------------------------------------------------------------------
# Texture Generators (with Exact Probe Metadata)
# -----------------------------------------------------------------------------

def generate_textures(out_dir: Path) -> dict[str, Any]:
    """Generate all 6 PNG textures and return exact pixel/UV layout descriptors."""
    tex_info: dict[str, Any] = {}

    # 1. gray18_srgb.png (256x256 uniform [118, 118, 118])
    c_gray18 = RgbaCanvas(256, 256, fill=(118, 118, 118))
    (out_dir / "gray18_srgb.png").write_bytes(c_gray18.encode_png())
    tex_info["gray18_srgb.png"] = {
        "width": 256,
        "height": 256,
        "canvas": c_gray18,
    }

    # 2. grayscale_ramp_srgb.png (1536x256: 12 cols x 128px, header [0..48), patch [52..252))
    gs_w, gs_h = 1536, 256
    c_gs = RgbaCanvas(gs_w, gs_h, fill=BACKING_SRGB_U8)
    gs_cells: list[dict[str, Any]] = []
    for i, (step_id, target_lin, label) in enumerate(GRAYSCALE_TARGETS):
        u8 = linear_to_srgb_u8_ch(target_lin)
        rgb = (u8, u8, u8)
        col_x0 = i * 128
        col_x1 = col_x0 + 128
        px0, px1 = col_x0 + 4, col_x1 - 4
        py0, py1 = 52, 252
        c_gs.fill_rect(px0, py0, px1, py1, rgb)
        lbl_col = LABEL_ACCENT_SRGB_U8 if abs(target_lin - 0.18) < 1e-6 else LABEL_TEXT_SRGB_U8
        c_gs.draw_text_centered(label, col_x0 + 64, 24, scale=2, rgb=lbl_col)
        if abs(target_lin - 0.18) < 1e-6:
            c_gs.fill_rect(col_x0 + 28, 40, col_x1 - 28, 44, LABEL_ACCENT_SRGB_U8)
        gs_cells.append({
            "step_index": i,
            "step_id": step_id,
            "label": label,
            "target_linear": target_lin,
            "srgb_u8": [u8, u8, u8],
            "decoded_linear_rgb": srgb_rgb_to_linear(rgb),
            "px_bounds": [px0, py0, px1, py1],
            "probe_pixel": [col_x0 + 64, (py0 + py1) // 2],
            "probe_safe_margin_px": [(px1 - px0) // 2 - 1, (py1 - py0) // 2 - 1],
            "uv_bounds": [round(px0 / gs_w, 10), round(py0 / gs_h, 10), round(px1 / gs_w, 10), round(py1 / gs_h, 10)],
            "uv_center": [round((px0 + px1) / (2.0 * gs_w), 10), round((py0 + py1) / (2.0 * gs_h), 10)],
        })
    (out_dir / "grayscale_ramp_srgb.png").write_bytes(c_gs.encode_png())
    tex_info["grayscale_ramp_srgb.png"] = {
        "width": gs_w,
        "height": gs_h,
        "header_height_px": 48,
        "cells": gs_cells,
        "canvas": c_gs,
    }

    # 3. highlight_ramp_srgb.png (1344x216: 7 cols x 192px, header [0..56), pure white patch [60..212))
    hl_w, hl_h = 1344, 216
    c_hl = RgbaCanvas(hl_w, hl_h, fill=BACKING_SRGB_U8)
    hl_cells: list[dict[str, Any]] = []
    for i, (step_id, strength, label) in enumerate(HIGHLIGHT_STEPS):
        col_x0 = i * 192
        col_x1 = col_x0 + 192
        # Label + small ACES@1x tonemap indicator in header (non-emissive strip)
        c_hl.draw_text_centered(label, col_x0 + 96, 18, scale=2, rgb=LABEL_TEXT_SRGB_U8)
        tm_u8 = linear_to_srgb_u8_ch(aces_narkowicz_ch(strength))
        c_hl.fill_rect(col_x0 + 16, 36, col_x1 - 16, 50, (tm_u8, tm_u8, tm_u8))
        # Uniform pure white [255, 255, 255] calibrated HDR patch interior
        px0, px1 = col_x0 + 4, col_x1 - 4
        py0, py1 = 60, 212
        c_hl.fill_rect(px0, py0, px1, py1, (255, 255, 255))
        hl_cells.append({
            "step_index": i,
            "step_id": step_id,
            "label": label,
            "emissive_strength": strength,
            "srgb_u8": [255, 255, 255],
            "decoded_linear_rgb": [1.0, 1.0, 1.0],
            "px_bounds": [px0, py0, px1, py1],
            "probe_pixel": [col_x0 + 96, (py0 + py1) // 2],
            "probe_safe_margin_px": [(px1 - px0) // 2 - 1, (py1 - py0) // 2 - 1],
            "uv_bounds": [round(px0 / hl_w, 10), round(py0 / hl_h, 10), round(px1 / hl_w, 10), round(py1 / hl_h, 10)],
            "uv_inset_bounds": [
                round((px0 + 2) / hl_w, 10),
                round((py0 + 2) / hl_h, 10),
                round((px1 - 2) / hl_w, 10),
                round((py1 - 2) / hl_h, 10),
            ],
            "uv_center": [round((px0 + px1) / (2.0 * hl_w), 10), round((py0 + py1) / (2.0 * hl_h), 10)],
        })
    (out_dir / "highlight_ramp_srgb.png").write_bytes(c_hl.encode_png())
    tex_info["highlight_ramp_srgb.png"] = {
        "width": hl_w,
        "height": hl_h,
        "header_height_px": 56,
        "cells": hl_cells,
        "canvas": c_hl,
    }

    # 4. color_swatches_srgb.png (768x384: 6 cols x 128px, 2 rows x 192px)
    sw_w, sw_h = 768, 384
    c_sw = RgbaCanvas(sw_w, sw_h, fill=BACKING_SRGB_U8)
    sw_cells: list[dict[str, Any]] = []
    for sw in COLOR_SWATCHES:
        r_idx, c_idx = sw["row"], sw["col"]
        cell_x0 = c_idx * 128
        cell_y0 = r_idx * 192
        px0, px1 = cell_x0 + 4, cell_x0 + 124
        py0, py1 = cell_y0 + 40, cell_y0 + 188
        rgb = sw["srgb_u8"]
        c_sw.fill_rect(px0, py0, px1, py1, rgb)
        c_sw.draw_text_centered(sw["label"], cell_x0 + 64, cell_y0 + 20, scale=2, rgb=LABEL_TEXT_SRGB_U8)
        sw_cells.append({
            "swatch_id": sw["id"],
            "label": sw["label"],
            "category": sw["category"],
            "row": r_idx,
            "col": c_idx,
            "srgb_u8": list(rgb),
            "decoded_linear_rgb": srgb_rgb_to_linear(rgb),
            "px_bounds": [px0, py0, px1, py1],
            "probe_pixel": [cell_x0 + 64, (py0 + py1) // 2],
            "probe_safe_margin_px": [(px1 - px0) // 2 - 1, (py1 - py0) // 2 - 1],
            "uv_bounds": [round(px0 / sw_w, 10), round(py0 / sw_h, 10), round(px1 / sw_w, 10), round(py1 / sw_h, 10)],
            "uv_center": [round((px0 + px1) / (2.0 * sw_w), 10), round((py0 + py1) / (2.0 * sw_h), 10)],
        })
    (out_dir / "color_swatches_srgb.png").write_bytes(c_sw.encode_png())
    tex_info["color_swatches_srgb.png"] = {
        "width": sw_w,
        "height": sw_h,
        "cells": sw_cells,
        "canvas": c_sw,
    }

    # 5. board_header_srgb.png (1500x45: exact 3.00m x 0.09m banner)
    c_hdr = RgbaCanvas(1500, 45, fill=BACKING_SRGB_U8)
    c_hdr.fill_rect(0, 42, 1500, 45, (84, 84, 84))
    c_hdr.draw_text_centered(
        "VECTIS V0.4 M20 LINEAR HDR & EXPOSURE CALIBRATION CHART",
        750,
        21,
        scale=3,
        rgb=LABEL_TEXT_SRGB_U8,
    )
    (out_dir / "board_header_srgb.png").write_bytes(c_hdr.encode_png())
    tex_info["board_header_srgb.png"] = {"width": 1500, "height": 45, "canvas": c_hdr}

    # 6. board_gray18_labels_srgb.png (680x30: exact 1.36m x 0.06m caption strip above dual 18% cards)
    c_g18_lbl = RgbaCanvas(680, 30, fill=BACKING_SRGB_U8)
    c_g18_lbl.draw_text_centered("18% GRAY SRGB 118", 165, 15, scale=2, rgb=LABEL_ACCENT_SRGB_U8)
    c_g18_lbl.draw_text_centered("18% GRAY LIN 0.18", 515, 15, scale=2, rgb=LABEL_ACCENT_SRGB_U8)
    (out_dir / "board_gray18_labels_srgb.png").write_bytes(c_g18_lbl.encode_png())
    tex_info["board_gray18_labels_srgb.png"] = {"width": 680, "height": 30, "canvas": c_g18_lbl}

    return tex_info


# -----------------------------------------------------------------------------
# Coordinate Mapping & Ground-Truth Record Builders
# -----------------------------------------------------------------------------

def uv_rect_to_local_bounds(
    quad_x0: float,
    quad_y0: float,
    quad_x1: float,
    quad_y1: float,
    z: float,
    uv_bounds: list[float],
) -> tuple[dict[str, list[float]], list[float]]:
    """Map PNG UV rectangle [u0, v0, u1, v1] (v=0 top -> y1, v=1 bottom -> y0) to local bounds/center."""
    u0, v0, u1, v1 = uv_bounds
    lx0 = quad_x0 + (quad_x1 - quad_x0) * u0
    lx1 = quad_x0 + (quad_x1 - quad_x0) * u1
    ly0 = quad_y1 - (quad_y1 - quad_y0) * v1
    ly1 = quad_y1 - (quad_y1 - quad_y0) * v0
    bounds = {
        "min": [round(lx0, 6), round(ly0, 6), round(z, 6)],
        "max": [round(lx1, 6), round(ly1, 6), round(z, 6)],
    }
    center = [round((lx0 + lx1) * 0.5, 6), round((ly0 + ly1) * 0.5, 6), round(z, 6)]
    return bounds, center


def local_to_world(pt: list[float], pos: tuple[float, float, float], ext: tuple[float, float, float]) -> list[float]:
    return [
        round(pos[0] + pt[0] * ext[0], 6),
        round(pos[1] + pt[1] * ext[1], 6),
        round(pos[2] + pt[2] * ext[2], 6),
    ]


def make_patch_record(
    *,
    patch_id: str,
    asset: str,
    section: str,
    submesh_index: int,
    material_name: str,
    local_bounds: dict[str, list[float]],
    local_center: list[float],
    world_mount: tuple[tuple[float, float, float], tuple[float, float, float]] | None,
    texture: str | None,
    uv_bounds: list[float] | None,
    uv_center: list[float] | None,
    probe_pixel: list[int] | None,
    probe_safe_margin_px: list[int] | None,
    srgb_u8: list[int] | None,
    iec61966_linear_rgb: list[float],
    target_linear_rgb: list[float],
    base_color_factor: list[float],
    emissive_factor: list[float] | None = None,
    emissive_strength: float | None = None,
    hdr_irradiance_multiplier: float | None = None,
) -> dict[str, Any]:
    if world_mount is not None:
        w_pos, w_ext = world_mount
        w_bounds = {
            "min": local_to_world(local_bounds["min"], w_pos, w_ext),
            "max": local_to_world(local_bounds["max"], w_pos, w_ext),
        }
        w_center = local_to_world(local_center, w_pos, w_ext)
    else:
        w_bounds = local_bounds
        w_center = local_center

    # Compute effective diffuse linear reflectance & emissive linear radiance
    if texture is not None and srgb_u8 is not None and emissive_strength is None:
        eff_diffuse = [base_color_factor[c] * iec61966_linear_rgb[c] for c in range(3)]
    else:
        eff_diffuse = [base_color_factor[c] for c in range(3)]

    if emissive_factor is not None and emissive_strength is not None:
        eff_emissive = [emissive_factor[c] * emissive_strength for c in range(3)]
    else:
        eff_emissive = [0.0, 0.0, 0.0]

    # Model A: Normalized unit N.L=1 diffuse lighting (incident irradiance E = pi -> L_diff = albedo) + emissive
    pre_hdr_unit_nl1 = [eff_diffuse[c] + eff_emissive[c] for c in range(3)]
    # Model B: Unit irradiance (incident irradiance E = 1.0 -> L_diff = albedo / pi) + emissive
    pre_hdr_unit_irr = [eff_diffuse[c] / math.pi + eff_emissive[c] for c in range(3)]

    rec: dict[str, Any] = {
        "patch_id": patch_id,
        "asset": asset,
        "section": section,
        "submesh_index": submesh_index,
        "material_name": material_name,
        "normal": [0.0, 0.0, 1.0],
        "local_bounds": local_bounds,
        "local_center": local_center,
        "world_bounds": w_bounds,
        "world_center": w_center,
        "texture": texture,
        "uv_bounds": uv_bounds,
        "uv_center": uv_center,
        "probe_pixel": probe_pixel,
        "probe_safe_margin_px": probe_safe_margin_px,
        "srgb_u8": srgb_u8,
        "iec61966_linear_rgb": [round(c, 10) for c in iec61966_linear_rgb],
        "target_linear_rgb": [round(c, 10) for c in target_linear_rgb],
        "material_params": {
            "alpha_mode": "OPAQUE",
            "base_color_factor": [round(c, 10) for c in base_color_factor],
            "metallic_factor": 0.0,
            "roughness_factor": 1.0,
            "emissive_factor": [round(c, 10) for c in emissive_factor] if emissive_factor is not None else [0.0, 0.0, 0.0],
            "emissive_strength": round(emissive_strength, 10) if emissive_strength is not None else 0.0,
        },
        "expected_lighting_unit_nl1": evaluate_exposure_reference(pre_hdr_unit_nl1),
        "expected_lighting_unit_irradiance": evaluate_exposure_reference(pre_hdr_unit_irr),
    }
    if hdr_irradiance_multiplier is not None:
        scaled_hdr = [eff_diffuse[c] * hdr_irradiance_multiplier for c in range(3)]
        rec["hdr_irradiance_multiplier"] = hdr_irradiance_multiplier
        rec["expected_lighting_with_irradiance_multiplier"] = evaluate_exposure_reference(scaled_hdr)
    return rec


# -----------------------------------------------------------------------------
# glTF Asset Builders (a) through (e)
# -----------------------------------------------------------------------------

def write_gltf_asset(
    out_dir: Path,
    stem: str,
    builder: GltfAssetBuilder,
    assets_meta: dict[str, Any],
) -> None:
    doc, bin_bytes, meta = builder.build()
    gltf_name = f"{stem}.gltf"
    bin_name = f"{stem}.bin"
    assert builder.bin_uri == bin_name
    (out_dir / bin_name).write_bytes(bin_bytes)
    gltf_text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    (out_dir / gltf_name).write_bytes(gltf_text.encode("utf-8"))
    assets_meta[gltf_name] = meta


def build_all_gltf_assets(
    out_dir: Path,
    tex_info: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    assets_meta: dict[str, Any] = {}
    patches: list[dict[str, Any]] = []

    gray18_lin = srgb_rgb_to_linear((118, 118, 118))

    # -------------------------------------------------------------------------
    # (a1) gray18_card.gltf (1.0m x 1.0m x 0.02m, sRGB texture [118,118,118])
    # -------------------------------------------------------------------------
    b = GltfAssetBuilder("gray18_card", "gray18_card.bin")
    m = b.add_diffuse_material("gray18_srgb_matte", [1.0, 1.0, 1.0, 1.0], "gray18_srgb.png")
    p = MeshPrimitiveData(m, "gray18_card_body")
    p.add_box(-0.5, 0.0, -0.02, 0.5, 1.0, 0.0)
    b.add_primitive(p)
    write_gltf_asset(out_dir, "gray18_card", b, assets_meta)
    patches.append(make_patch_record(
        patch_id="gray18_card_srgb",
        asset="gray18_card.gltf",
        section="gray18",
        submesh_index=0,
        material_name="gray18_srgb_matte",
        local_bounds={"min": [-0.5, 0.0, 0.0], "max": [0.5, 1.0, 0.0]},
        local_center=[0.0, 0.5, 0.0],
        world_mount=None,
        texture="gray18_srgb.png",
        uv_bounds=[0.0, 0.0, 1.0, 1.0],
        uv_center=[0.5, 0.5],
        probe_pixel=[128, 128],
        probe_safe_margin_px=[127, 127],
        srgb_u8=[118, 118, 118],
        iec61966_linear_rgb=gray18_lin,
        target_linear_rgb=[0.18, 0.18, 0.18],
        base_color_factor=[1.0, 1.0, 1.0, 1.0],
    ))

    # -------------------------------------------------------------------------
    # (a2) gray18_factor.gltf (1.0m x 1.0m x 0.02m, exact linear factor 0.18)
    # -------------------------------------------------------------------------
    b = GltfAssetBuilder("gray18_factor", "gray18_factor.bin")
    m = b.add_diffuse_material("gray18_linear_factor", [0.18, 0.18, 0.18, 1.0], None)
    p = MeshPrimitiveData(m, "gray18_factor_body")
    p.add_box(-0.5, 0.0, -0.02, 0.5, 1.0, 0.0)
    b.add_primitive(p)
    write_gltf_asset(out_dir, "gray18_factor", b, assets_meta)
    patches.append(make_patch_record(
        patch_id="gray18_card_factor",
        asset="gray18_factor.gltf",
        section="gray18",
        submesh_index=0,
        material_name="gray18_linear_factor",
        local_bounds={"min": [-0.5, 0.0, 0.0], "max": [0.5, 1.0, 0.0]},
        local_center=[0.0, 0.5, 0.0],
        world_mount=None,
        texture=None,
        uv_bounds=[0.0, 0.0, 1.0, 1.0],
        uv_center=[0.5, 0.5],
        probe_pixel=None,
        probe_safe_margin_px=None,
        srgb_u8=None,
        iec61966_linear_rgb=[0.18, 0.18, 0.18],
        target_linear_rgb=[0.18, 0.18, 0.18],
        base_color_factor=[0.18, 0.18, 0.18, 1.0],
    ))

    # -------------------------------------------------------------------------
    # (b1) grayscale_ramp.gltf (2.40m x 0.40m x 0.02m, textured 12-step sRGB)
    # -------------------------------------------------------------------------
    gs_w_m, gs_h_m = 2.40, 0.40
    gs_x0, gs_x1, gs_y0, gs_y1 = -1.20, 1.20, 0.0, 0.40
    b = GltfAssetBuilder("grayscale_ramp", "grayscale_ramp.bin")
    m_back = b.add_diffuse_material("matte_dark_backing", [BACKING_LINEAR, BACKING_LINEAR, BACKING_LINEAR, 1.0], None)
    m_face = b.add_diffuse_material("grayscale_ramp_srgb_mat", [1.0, 1.0, 1.0, 1.0], "grayscale_ramp_srgb.png")
    p_back = MeshPrimitiveData(m_back, "backing")
    p_back.add_box(gs_x0, gs_y0, -0.02, gs_x1, gs_y1, 0.0, include_front=False)
    b.add_primitive(p_back)
    p_face = MeshPrimitiveData(m_face, "grayscale_ramp_front")
    p_face.add_front_quad(gs_x0, gs_y0, gs_x1, gs_y1, 0.0)
    b.add_primitive(p_face)
    write_gltf_asset(out_dir, "grayscale_ramp", b, assets_meta)

    for cell in tex_info["grayscale_ramp_srgb.png"]["cells"]:
        lb, lc = uv_rect_to_local_bounds(gs_x0, gs_y0, gs_x1, gs_y1, 0.0, cell["uv_bounds"])
        t_lin = cell["target_linear"]
        patches.append(make_patch_record(
            patch_id=f"grayscale_srgb_{cell['step_id']}",
            asset="grayscale_ramp.gltf",
            section="grayscale_ramp",
            submesh_index=1,
            material_name="grayscale_ramp_srgb_mat",
            local_bounds=lb,
            local_center=lc,
            world_mount=None,
            texture="grayscale_ramp_srgb.png",
            uv_bounds=cell["uv_bounds"],
            uv_center=cell["uv_center"],
            probe_pixel=cell["probe_pixel"],
            probe_safe_margin_px=cell["probe_safe_margin_px"],
            srgb_u8=cell["srgb_u8"],
            iec61966_linear_rgb=cell["decoded_linear_rgb"],
            target_linear_rgb=[t_lin, t_lin, t_lin],
            base_color_factor=[1.0, 1.0, 1.0, 1.0],
        ))

    # -------------------------------------------------------------------------
    # (b2) grayscale_ramp_factor.gltf (2.40m x 0.40m x 0.02m, 12 factor submeshes)
    # -------------------------------------------------------------------------
    b = GltfAssetBuilder("grayscale_ramp_factor", "grayscale_ramp_factor.bin")
    m_back = b.add_diffuse_material("matte_dark_backing", [BACKING_LINEAR, BACKING_LINEAR, BACKING_LINEAR, 1.0], None)
    m_hdr = b.add_diffuse_material("grayscale_ramp_header", [1.0, 1.0, 1.0, 1.0], "grayscale_ramp_srgb.png")
    p_back = MeshPrimitiveData(m_back, "backing")
    p_back.add_box(gs_x0, gs_y0, -0.02, gs_x1, gs_y1, -0.004)
    hdr_v_end = tex_info["grayscale_ramp_srgb.png"]["header_height_px"] / tex_info["grayscale_ramp_srgb.png"]["height"]
    hdr_y0 = gs_y1 - gs_h_m * hdr_v_end
    p_back.add_side_skirts(gs_x0, hdr_y0, -0.004, gs_x1, gs_y1, 0.0)

    p_hdr = MeshPrimitiveData(m_hdr, "header_strip")
    p_hdr.add_front_quad(gs_x0, hdr_y0, gs_x1, gs_y1, 0.0, 0.0, 0.0, 1.0, hdr_v_end)

    step_prims: list[tuple[MeshPrimitiveData, dict[str, Any], dict[str, list[float]], list[float], str]] = []
    for cell in tex_info["grayscale_ramp_srgb.png"]["cells"]:
        lb, lc = uv_rect_to_local_bounds(gs_x0, gs_y0, gs_x1, gs_y1, 0.0, cell["uv_bounds"])
        t_lin = cell["target_linear"]
        mat_name = f"gray_factor_{cell['step_id']}"
        m_step = b.add_diffuse_material(mat_name, [t_lin, t_lin, t_lin, 1.0], None)
        p_back.add_side_skirts(lb["min"][0], lb["min"][1], -0.004, lb["max"][0], lb["max"][1], 0.0)
        p_step = MeshPrimitiveData(m_step, mat_name)
        p_step.add_front_quad(lb["min"][0], lb["min"][1], lb["max"][0], lb["max"][1], 0.0)
        step_prims.append((p_step, cell, lb, lc, mat_name))

    b.add_primitive(p_back)
    b.add_primitive(p_hdr)
    for p_step, cell, lb, lc, mat_name in step_prims:
        sub_idx = b.add_primitive(p_step)
        t_lin = cell["target_linear"]
        patches.append(make_patch_record(
            patch_id=f"grayscale_factor_{cell['step_id']}",
            asset="grayscale_ramp_factor.gltf",
            section="grayscale_ramp_factor",
            submesh_index=sub_idx,
            material_name=mat_name,
            local_bounds=lb,
            local_center=lc,
            world_mount=None,
            texture=None,
            uv_bounds=[0.0, 0.0, 1.0, 1.0],
            uv_center=[0.5, 0.5],
            probe_pixel=None,
            probe_safe_margin_px=None,
            srgb_u8=None,
            iec61966_linear_rgb=[t_lin, t_lin, t_lin],
            target_linear_rgb=[t_lin, t_lin, t_lin],
            base_color_factor=[t_lin, t_lin, t_lin, 1.0],
        ))
    write_gltf_asset(out_dir, "grayscale_ramp_factor", b, assets_meta)

    # -------------------------------------------------------------------------
    # (c1) highlight_ramp_emissive_strength.gltf & (c2) highlight_ramp_compat.gltf
    # (2.80m x 0.45m x 0.02m, exact 56:9 matching 1344x216 highlight_ramp_srgb.png)
    # -------------------------------------------------------------------------
    hl_x0, hl_x1, hl_y0, hl_y1 = -1.40, 1.40, 0.0, 0.45
    hl_hdr_v = tex_info["highlight_ramp_srgb.png"]["header_height_px"] / tex_info["highlight_ramp_srgb.png"]["height"]
    hl_hdr_y0 = hl_y1 - (hl_y1 - hl_y0) * hl_hdr_v

    for compat in (False, True):
        stem = "highlight_ramp_compat" if compat else "highlight_ramp_emissive_strength"
        b = GltfAssetBuilder(
            stem,
            f"{stem}.bin",
            extensions_used=None if compat else ["KHR_materials_emissive_strength"],
        )
        m_back = b.add_diffuse_material("matte_dark_backing", [BACKING_LINEAR, BACKING_LINEAR, BACKING_LINEAR, 1.0], None)
        m_hdr = b.add_diffuse_material("highlight_header_strip", [1.0, 1.0, 1.0, 1.0], "highlight_ramp_srgb.png")
        p_back = MeshPrimitiveData(m_back, "backing")
        p_back.add_box(hl_x0, hl_y0, -0.02, hl_x1, hl_y1, -0.004)
        p_back.add_side_skirts(hl_x0, hl_hdr_y0, -0.004, hl_x1, hl_y1, 0.0)

        p_hdr = MeshPrimitiveData(m_hdr, "header_strip")
        p_hdr.add_front_quad(hl_x0, hl_hdr_y0, hl_x1, hl_y1, 0.0, 0.0, 0.0, 1.0, hl_hdr_v)

        hl_prims: list[tuple[MeshPrimitiveData, dict[str, Any], dict[str, list[float]], list[float], str]] = []
        for cell in tex_info["highlight_ramp_srgb.png"]["cells"]:
            lb, lc = uv_rect_to_local_bounds(hl_x0, hl_y0, hl_x1, hl_y1, 0.0, cell["uv_bounds"])
            strength = cell["emissive_strength"]
            u0, v0, u1, v1 = cell["uv_inset_bounds"]
            if compat:
                mat_name = f"highlight_compat_step_{cell['step_index']}"
                m_step = b.add_diffuse_material(mat_name, [1.0, 1.0, 1.0, 1.0], "highlight_ramp_srgb.png")
            else:
                mat_name = f"highlight_emissive_step_{cell['step_index']}"
                m_step = b.add_hdr_emissive_material(mat_name, strength, "highlight_ramp_srgb.png")
            p_back.add_side_skirts(lb["min"][0], lb["min"][1], -0.004, lb["max"][0], lb["max"][1], 0.0)
            p_step = MeshPrimitiveData(m_step, mat_name)
            p_step.add_front_quad(lb["min"][0], lb["min"][1], lb["max"][0], lb["max"][1], 0.0, u0, v0, u1, v1)
            hl_prims.append((p_step, cell, lb, lc, mat_name))

        b.add_primitive(p_back)
        b.add_primitive(p_hdr)
        for p_step, cell, lb, lc, mat_name in hl_prims:
            sub_idx = b.add_primitive(p_step)
            strength = cell["emissive_strength"]
            patches.append(make_patch_record(
                patch_id=f"{'highlight_compat' if compat else 'highlight_emissive'}_{cell['step_id']}",
                asset=f"{stem}.gltf",
                section="highlight_ramp_compat" if compat else "highlight_ramp_emissive_strength",
                submesh_index=sub_idx,
                material_name=mat_name,
                local_bounds=lb,
                local_center=lc,
                world_mount=None,
                texture="highlight_ramp_srgb.png",
                uv_bounds=cell["uv_inset_bounds"],
                uv_center=cell["uv_center"],
                probe_pixel=cell["probe_pixel"],
                probe_safe_margin_px=cell["probe_safe_margin_px"],
                srgb_u8=[255, 255, 255],
                iec61966_linear_rgb=[1.0, 1.0, 1.0],
                target_linear_rgb=[strength, strength, strength],
                base_color_factor=[1.0, 1.0, 1.0, 1.0] if compat else [0.0, 0.0, 0.0, 1.0],
                emissive_factor=None if compat else [1.0, 1.0, 1.0],
                emissive_strength=None if compat else strength,
                hdr_irradiance_multiplier=strength if compat else None,
            ))
        write_gltf_asset(out_dir, stem, b, assets_meta)

    # -------------------------------------------------------------------------
    # (d) color_swatches.gltf (1.80m x 0.90m x 0.02m, exact 2:1 matching 768x384)
    # -------------------------------------------------------------------------
    sw_x0, sw_x1, sw_y0, sw_y1 = -0.90, 0.90, 0.0, 0.90
    b = GltfAssetBuilder("color_swatches", "color_swatches.bin")
    m_back = b.add_diffuse_material("matte_dark_backing", [BACKING_LINEAR, BACKING_LINEAR, BACKING_LINEAR, 1.0], None)
    m_face = b.add_diffuse_material("color_swatches_srgb_mat", [1.0, 1.0, 1.0, 1.0], "color_swatches_srgb.png")
    p_back = MeshPrimitiveData(m_back, "backing")
    p_back.add_box(sw_x0, sw_y0, -0.02, sw_x1, sw_y1, 0.0, include_front=False)
    b.add_primitive(p_back)
    p_face = MeshPrimitiveData(m_face, "color_swatches_front")
    p_face.add_front_quad(sw_x0, sw_y0, sw_x1, sw_y1, 0.0)
    b.add_primitive(p_face)
    write_gltf_asset(out_dir, "color_swatches", b, assets_meta)

    for cell in tex_info["color_swatches_srgb.png"]["cells"]:
        lb, lc = uv_rect_to_local_bounds(sw_x0, sw_y0, sw_x1, sw_y1, 0.0, cell["uv_bounds"])
        patches.append(make_patch_record(
            patch_id=f"standalone_{cell['swatch_id']}",
            asset="color_swatches.gltf",
            section="color_swatches",
            submesh_index=1,
            material_name="color_swatches_srgb_mat",
            local_bounds=lb,
            local_center=lc,
            world_mount=None,
            texture="color_swatches_srgb.png",
            uv_bounds=cell["uv_bounds"],
            uv_center=cell["uv_center"],
            probe_pixel=cell["probe_pixel"],
            probe_safe_margin_px=cell["probe_safe_margin_px"],
            srgb_u8=cell["srgb_u8"],
            iec61966_linear_rgb=cell["decoded_linear_rgb"],
            target_linear_rgb=cell["decoded_linear_rgb"],
            base_color_factor=[1.0, 1.0, 1.0, 1.0],
        ))

    # -------------------------------------------------------------------------
    # (e) Unified Composite Calibration Board (3.20m x 2.00m x 0.04m, y=0, +Z)
    #     Both calibration_board.gltf (HDR emissive) & calibration_board_compat.gltf (M2 strict)
    # -------------------------------------------------------------------------
    # Layout coordinates (exact meters, zero overlap):
    #   Outer backing:       x in [-1.60, +1.60], y in [0.00, 2.00], z in [-0.04, -0.004]
    #   Top header banner:   x in [-1.50, +1.50], y in [1.88, 1.97], z in [-0.004, 0.00]
    #   Row A (y 1.07..1.85):
    #     Gray18 label bar:  x in [-1.50, -0.14], y in [1.79, 1.85], z in [-0.004, 0.00]
    #     Gray18 sRGB card:  x in [-1.50, -0.84], y in [1.07, 1.78], z in [-0.004, 0.00]
    #     Gray18 Factor:     x in [-0.80, -0.14], y in [1.07, 1.78], z in [-0.004, 0.00]
    #     Color Swatches:    x in [-0.06, +1.50], y in [1.07, 1.85], z in [-0.004, 0.00] (1.56x0.78, exact 2:1)
    #   Row B (y 0.53..1.03):
    #     12-Step Grayscale: x in [-1.50, +1.50], y in [0.53, 1.03], z in [-0.004, 0.00] (3.00x0.50, exact 6:1)
    #   Row C (y 0.04..0.49):
    #     7-Step Highlight:  x in [-1.40, +1.40], y in [0.04, 0.49], z in [-0.004, 0.00] (2.80x0.45, exact 56:9)
    world_mount = (WORLD_POSITION, WORLD_HALF_EXTENTS)

    for compat in (False, True):
        stem = "calibration_board_compat" if compat else "calibration_board"
        prefix = "board_compat" if compat else "board"
        b = GltfAssetBuilder(
            stem,
            f"{stem}.bin",
            extensions_used=None if compat else ["KHR_materials_emissive_strength"],
        )
        m_back = b.add_diffuse_material("matte_dark_backing", [BACKING_LINEAR, BACKING_LINEAR, BACKING_LINEAR, 1.0], None)
        m_hdr = b.add_diffuse_material("board_header_mat", [1.0, 1.0, 1.0, 1.0], "board_header_srgb.png")
        m_g18_lbl = b.add_diffuse_material("board_gray18_labels_mat", [1.0, 1.0, 1.0, 1.0], "board_gray18_labels_srgb.png")
        m_g18_srgb = b.add_diffuse_material("gray18_srgb_matte", [1.0, 1.0, 1.0, 1.0], "gray18_srgb.png")
        m_g18_fac = b.add_diffuse_material("gray18_linear_factor", [0.18, 0.18, 0.18, 1.0], None)
        m_sw = b.add_diffuse_material("color_swatches_srgb_mat", [1.0, 1.0, 1.0, 1.0], "color_swatches_srgb.png")
        m_gs = b.add_diffuse_material("grayscale_ramp_srgb_mat", [1.0, 1.0, 1.0, 1.0], "grayscale_ramp_srgb.png")
        m_hl_hdr = b.add_diffuse_material("highlight_header_strip", [1.0, 1.0, 1.0, 1.0], "highlight_ramp_srgb.png")

        # Submesh 0: Backing slab + all 4mm tile side skirts
        p_back = MeshPrimitiveData(m_back, "matte_dark_backing")
        p_back.add_box(-1.60, 0.00, -0.04, 1.60, 2.00, -0.004)
        for rx0, ry0, rx1, ry1 in (
            (-1.50, 1.88, 1.50, 1.97),   # Header banner
            (-1.50, 1.79, -0.14, 1.85),  # Gray18 label bar
            (-1.50, 1.07, -0.84, 1.78),  # Gray18 sRGB card
            (-0.80, 1.07, -0.14, 1.78),  # Gray18 Factor card
            (-0.06, 1.07, 1.50, 1.85),   # Color swatches
            (-1.50, 0.53, 1.50, 1.03),   # Grayscale ramp
        ):
            p_back.add_side_skirts(rx0, ry0, -0.004, rx1, ry1, 0.0)

        # Row C highlight header strip + 7 step tiles
        bc_x0, bc_x1, bc_y0, bc_y1 = -1.40, 1.40, 0.04, 0.49
        bc_hdr_y0 = bc_y1 - (bc_y1 - bc_y0) * hl_hdr_v
        p_back.add_side_skirts(bc_x0, bc_hdr_y0, -0.004, bc_x1, bc_y1, 0.0)

        hl_step_prims: list[tuple[MeshPrimitiveData, dict[str, Any], dict[str, list[float]], list[float], str]] = []
        for cell in tex_info["highlight_ramp_srgb.png"]["cells"]:
            lb, lc = uv_rect_to_local_bounds(bc_x0, bc_y0, bc_x1, bc_y1, 0.0, cell["uv_bounds"])
            strength = cell["emissive_strength"]
            u0, v0, u1, v1 = cell["uv_inset_bounds"]
            if compat:
                mat_name = f"highlight_compat_step_{cell['step_index']}"
                m_step = b.add_diffuse_material(mat_name, [1.0, 1.0, 1.0, 1.0], "highlight_ramp_srgb.png")
            else:
                mat_name = f"highlight_emissive_step_{cell['step_index']}"
                m_step = b.add_hdr_emissive_material(mat_name, strength, "highlight_ramp_srgb.png")
            p_back.add_side_skirts(lb["min"][0], lb["min"][1], -0.004, lb["max"][0], lb["max"][1], 0.0)
            p_step = MeshPrimitiveData(m_step, mat_name)
            p_step.add_front_quad(lb["min"][0], lb["min"][1], lb["max"][0], lb["max"][1], 0.0, u0, v0, u1, v1)
            hl_step_prims.append((p_step, cell, lb, lc, mat_name))

        idx_back = b.add_primitive(p_back)

        p_hdr = MeshPrimitiveData(m_hdr, "board_header")
        p_hdr.add_front_quad(-1.50, 1.88, 1.50, 1.97, 0.0)
        b.add_primitive(p_hdr)

        p_g18_lbl = MeshPrimitiveData(m_g18_lbl, "board_gray18_labels")
        p_g18_lbl.add_front_quad(-1.50, 1.79, -0.14, 1.85, 0.0)
        b.add_primitive(p_g18_lbl)

        p_g18_srgb = MeshPrimitiveData(m_g18_srgb, "board_gray18_srgb")
        p_g18_srgb.add_front_quad(-1.50, 1.07, -0.84, 1.78, 0.0)
        idx_g18_srgb = b.add_primitive(p_g18_srgb)

        p_g18_fac = MeshPrimitiveData(m_g18_fac, "board_gray18_factor")
        p_g18_fac.add_front_quad(-0.80, 1.07, -0.14, 1.78, 0.0)
        idx_g18_fac = b.add_primitive(p_g18_fac)

        p_sw = MeshPrimitiveData(m_sw, "board_color_swatches")
        p_sw.add_front_quad(-0.06, 1.07, 1.50, 1.85, 0.0)
        idx_sw = b.add_primitive(p_sw)

        p_gs = MeshPrimitiveData(m_gs, "board_grayscale_ramp")
        p_gs.add_front_quad(-1.50, 0.53, 1.50, 1.03, 0.0)
        idx_gs = b.add_primitive(p_gs)

        p_hl_hdr = MeshPrimitiveData(m_hl_hdr, "board_highlight_header")
        p_hl_hdr.add_front_quad(bc_x0, bc_hdr_y0, bc_x1, bc_y1, 0.0, 0.0, 0.0, 1.0, hl_hdr_v)
        b.add_primitive(p_hl_hdr)

        hl_submesh_indices: list[int] = []
        for p_step, *_ in hl_step_prims:
            hl_submesh_indices.append(b.add_primitive(p_step))

        write_gltf_asset(out_dir, stem, b, assets_meta)

        # Record all ground-truth patches for this board variant
        # Backing probe (exposed matte dark frame margin at x=-1.55, y=1.00, z=-0.004)
        patches.append(make_patch_record(
            patch_id=f"{prefix}_backing",
            asset=f"{stem}.gltf",
            section="backing",
            submesh_index=idx_back,
            material_name="matte_dark_backing",
            local_bounds={"min": [-1.60, 0.00, -0.004], "max": [-1.50, 2.00, -0.004]},
            local_center=[-1.55, 1.00, -0.004],
            world_mount=world_mount,
            texture=None,
            uv_bounds=None,
            uv_center=None,
            probe_pixel=None,
            probe_safe_margin_px=None,
            srgb_u8=None,
            iec61966_linear_rgb=[BACKING_LINEAR, BACKING_LINEAR, BACKING_LINEAR],
            target_linear_rgb=[BACKING_LINEAR, BACKING_LINEAR, BACKING_LINEAR],
            base_color_factor=[BACKING_LINEAR, BACKING_LINEAR, BACKING_LINEAR, 1.0],
        ))
        # Dual 18% gray cards
        patches.append(make_patch_record(
            patch_id=f"{prefix}_gray18_srgb",
            asset=f"{stem}.gltf",
            section="gray18",
            submesh_index=idx_g18_srgb,
            material_name="gray18_srgb_matte",
            local_bounds={"min": [-1.50, 1.07, 0.0], "max": [-0.84, 1.78, 0.0]},
            local_center=[-1.17, 1.425, 0.0],
            world_mount=world_mount,
            texture="gray18_srgb.png",
            uv_bounds=[0.0, 0.0, 1.0, 1.0],
            uv_center=[0.5, 0.5],
            probe_pixel=[128, 128],
            probe_safe_margin_px=[127, 127],
            srgb_u8=[118, 118, 118],
            iec61966_linear_rgb=gray18_lin,
            target_linear_rgb=[0.18, 0.18, 0.18],
            base_color_factor=[1.0, 1.0, 1.0, 1.0],
        ))
        patches.append(make_patch_record(
            patch_id=f"{prefix}_gray18_factor",
            asset=f"{stem}.gltf",
            section="gray18",
            submesh_index=idx_g18_fac,
            material_name="gray18_linear_factor",
            local_bounds={"min": [-0.80, 1.07, 0.0], "max": [-0.14, 1.78, 0.0]},
            local_center=[-0.47, 1.425, 0.0],
            world_mount=world_mount,
            texture=None,
            uv_bounds=[0.0, 0.0, 1.0, 1.0],
            uv_center=[0.5, 0.5],
            probe_pixel=None,
            probe_safe_margin_px=None,
            srgb_u8=None,
            iec61966_linear_rgb=[0.18, 0.18, 0.18],
            target_linear_rgb=[0.18, 0.18, 0.18],
            base_color_factor=[0.18, 0.18, 0.18, 1.0],
        ))
        # 12 Color Swatches on board
        for cell in tex_info["color_swatches_srgb.png"]["cells"]:
            lb, lc = uv_rect_to_local_bounds(-0.06, 1.07, 1.50, 1.85, 0.0, cell["uv_bounds"])
            patches.append(make_patch_record(
                patch_id=f"{prefix}_{cell['swatch_id']}",
                asset=f"{stem}.gltf",
                section="color_swatches",
                submesh_index=idx_sw,
                material_name="color_swatches_srgb_mat",
                local_bounds=lb,
                local_center=lc,
                world_mount=world_mount,
                texture="color_swatches_srgb.png",
                uv_bounds=cell["uv_bounds"],
                uv_center=cell["uv_center"],
                probe_pixel=cell["probe_pixel"],
                probe_safe_margin_px=cell["probe_safe_margin_px"],
                srgb_u8=cell["srgb_u8"],
                iec61966_linear_rgb=cell["decoded_linear_rgb"],
                target_linear_rgb=cell["decoded_linear_rgb"],
                base_color_factor=[1.0, 1.0, 1.0, 1.0],
            ))
        # 12 Grayscale Ramp steps on board
        for cell in tex_info["grayscale_ramp_srgb.png"]["cells"]:
            lb, lc = uv_rect_to_local_bounds(-1.50, 0.53, 1.50, 1.03, 0.0, cell["uv_bounds"])
            t_lin = cell["target_linear"]
            patches.append(make_patch_record(
                patch_id=f"{prefix}_{cell['step_id']}",
                asset=f"{stem}.gltf",
                section="grayscale_ramp",
                submesh_index=idx_gs,
                material_name="grayscale_ramp_srgb_mat",
                local_bounds=lb,
                local_center=lc,
                world_mount=world_mount,
                texture="grayscale_ramp_srgb.png",
                uv_bounds=cell["uv_bounds"],
                uv_center=cell["uv_center"],
                probe_pixel=cell["probe_pixel"],
                probe_safe_margin_px=cell["probe_safe_margin_px"],
                srgb_u8=cell["srgb_u8"],
                iec61966_linear_rgb=cell["decoded_linear_rgb"],
                target_linear_rgb=[t_lin, t_lin, t_lin],
                base_color_factor=[1.0, 1.0, 1.0, 1.0],
            ))
        # 7 Highlight Ladder steps on board
        for sub_idx, (_, cell, lb, lc, mat_name) in zip(hl_submesh_indices, hl_step_prims):
            strength = cell["emissive_strength"]
            patches.append(make_patch_record(
                patch_id=f"{prefix}_{cell['step_id']}",
                asset=f"{stem}.gltf",
                section="highlight_ramp_compat" if compat else "highlight_ramp_emissive_strength",
                submesh_index=sub_idx,
                material_name=mat_name,
                local_bounds=lb,
                local_center=lc,
                world_mount=world_mount,
                texture="highlight_ramp_srgb.png",
                uv_bounds=cell["uv_inset_bounds"],
                uv_center=cell["uv_center"],
                probe_pixel=cell["probe_pixel"],
                probe_safe_margin_px=cell["probe_safe_margin_px"],
                srgb_u8=[255, 255, 255],
                iec61966_linear_rgb=[1.0, 1.0, 1.0],
                target_linear_rgb=[strength, strength, strength],
                base_color_factor=[1.0, 1.0, 1.0, 1.0] if compat else [0.0, 0.0, 0.0, 1.0],
                emissive_factor=None if compat else [1.0, 1.0, 1.0],
                emissive_strength=None if compat else strength,
                hdr_irradiance_multiplier=strength if compat else None,
            ))

    return assets_meta, patches


# -----------------------------------------------------------------------------
# Vectis KDL World & Documentation Generators
# -----------------------------------------------------------------------------

def write_kdl_world(out_dir: Path) -> None:
    world_dir = out_dir / "world"
    layers_dir = world_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)

    vworld = (
        "// Vectis V0.4 M20 Linear HDR & Exposure Calibration World\n"
        "// Mounts calibration_board_compat.gltf (3.20m x 2.00m x 0.04m, grounded at y=0, facing +Z).\n"
        "// Sun azimuth=90.0 deg points along +Z; elevation=30.0 deg illuminates the +Z face cleanly (N.L = cos(30 deg) = 0.8660254).\n"
        "schema_version 1\n"
        "chunk_size 256.0\n"
        "units \"meters\"\n"
        "\n"
        "lighting {\n"
        f"    sun_angle azimuth={WORLD_SUN_AZIMUTH_DEG:.1f} elevation={WORLD_SUN_ELEVATION_DEG:.1f}\n"
        "}\n"
        "\n"
        "layers {\n"
        "    layer \"base_calibration\" path=\"layers/base_calibration.vlayer\"\n"
        "}\n"
    )
    (world_dir / "world.vworld").write_bytes(vworld.encode("utf-8"))

    px, py, pz = WORLD_POSITION
    ex, ey, ez = WORLD_HALF_EXTENTS
    vlayer = (
        "// Base calibration layer mounting the unified M20 chart in chunk (0, 0).\n"
        "// Vectis transform: v_world = position + v_local * half_extents\n"
        "// Local bounds: x in [-1.60, +1.60], y in [0.00, 2.00], z in [-0.04, 0.00]\n"
        f"// World bounds: x in [{px - 1.60:.2f}, {px + 1.60:.2f}], y in [{py:.2f}, {py + 2.00:.2f}], z in [{pz - 0.04:.2f}, {pz:.2f}]\n"
        f"// Front calibration plane: z = {pz:.3f}, normal = (0, 0, +1).\n"
        "// Explicit color (1, 1, 1) prevents KDL default 0.75 tint multiplication.\n"
        "schema_version 1\n"
        "\n"
        "entity \"calibration_board_main\" {\n"
        "    asset \"../calibration_board_compat.gltf\"\n"
        f"    position x={px:.1f} y={py:.1f} z={pz:.1f}\n"
        f"    half_extents x={ex:.1f} y={ey:.1f} z={ez:.1f}\n"
        "    color r=1.0 g=1.0 b=1.0\n"
        "}\n"
    )
    (layers_dir / "base_calibration.vlayer").write_bytes(vlayer.encode("utf-8"))


def write_readme(out_dir: Path, tex_info: dict[str, Any]) -> None:
    gs_rows = []
    for c in tex_info["grayscale_ramp_srgb.png"]["cells"]:
        u8 = c["srgb_u8"][0]
        dec = c["decoded_linear_rgb"][0]
        gs_rows.append(
            f"| `{c['step_id']}` | `{c['target_linear']:.4f}` | `[{u8}, {u8}, {u8}]` | `{dec:.10f}` | `({c['uv_center'][0]:.6f}, {c['uv_center'][1]:.6f})` |"
        )
    sw_rows = []
    for c in tex_info["color_swatches_srgb.png"]["cells"]:
        r, g, b = c["srgb_u8"]
        lr, lg, lb = c["decoded_linear_rgb"]
        sw_rows.append(
            f"| `{c['swatch_id']}` | `{c['label']}` | `[{r}, {g}, {b}]` | `[{lr:.6f}, {lg:.6f}, {lb:.6f}]` | `({c['uv_center'][0]:.6f}, {c['uv_center'][1]:.6f})` |"
        )
    hl_rows = []
    for c in tex_info["highlight_ramp_srgb.png"]["cells"]:
        s = c["emissive_strength"]
        ev = evaluate_exposure_reference([s, s, s])
        hl_rows.append(
            f"| `{c['step_id']}` | `{s:.2f}` | `{ev['exposed_hdr']['0.5'][0]:.3f}` / `{ev['aces_display_srgb_u8']['0.5'][0]}` "
            f"| `{ev['exposed_hdr']['1.0'][0]:.3f}` / `{ev['aces_display_srgb_u8']['1.0'][0]}` "
            f"| `{ev['exposed_hdr']['2.0'][0]:.3f}` / `{ev['aces_display_srgb_u8']['2.0'][0]}` |"
        )

    readme = rf"""# Vectis V0.4 · M20 线性 HDR 与曝光基准校准套件

本目录包含面向 `artifacts/v04/V0.4开发计划.md`（M20 与 M23）的确定性数值校准资产与独立 CPU 基准真值集。所有贴图、glTF 2.0 网格、二进制缓冲与 KDL 世界文件均由纯 Python 标准库脚本 [`tools/gen_v04_calibration_assets.py`](../../../../tools/gen_v04_calibration_assets.py) 确定性生成。

## 1. 资产清单与 M2 导入器兼容性

所有 glTF 2.0 资产遵循 Vectis 规范：本地 `.gltf`（`asset.version == "2.0"`）+ 外部相对路径 `.bin`（4 字节对齐 `bufferViews`，含准确 `min`/`max`）+ 外部相对路径 RGBA8 `.png`，右手系 Y 向上、单位米、正面朝 `+Z` 且 CCW 绕序，采样器使用 `NEAREST + CLAMP_TO_EDGE` 防止色块边界渗色。

| 资产文件 | 尺寸 (`W × H × D`, m) | 用途 | 当前 M2 `gltf_import.rs` 兼容 | 扩展依赖 |
| --- | --- | --- | --- | --- |
| `gray18_card.gltf` | `1.00 × 1.00 × 0.02` | 18% 灰卡（sRGB `[118,118,118]` -> 线性 `0.1811642442`） | 是 | 无 |
| `gray18_factor.gltf` | `1.00 × 1.00 × 0.02` | 18% 灰卡（无贴图纯线性 `baseColorFactor: 0.18`） | 是 | 无 |
| `grayscale_ramp.gltf` | `2.40 × 0.40 × 0.02` | 12 级单调灰阶（sRGB 贴图解码） | 是 | 无 |
| `grayscale_ramp_factor.gltf` | `2.40 × 0.40 × 0.02` | 12 级单调灰阶（逐 submesh 精确线性 `baseColorFactor`） | 是 | 无 |
| `highlight_ramp_compat.gltf` | `2.80 × 0.45 × 0.02` | 7 级高亮阶梯（核心 glTF 单位反照率面板 + 辐照度倍率表） | 是 | 无 |
| `highlight_ramp_emissive_strength.gltf` | `2.80 × 0.45 × 0.02` | 7 级 HDR 高亮阶梯（`0.25..16.0`，亮度 > 1 自发光） | 否（待 M21） | `KHR_materials_emissive_strength` |
| `color_swatches.gltf` | `1.80 × 0.90 × 0.02` | 12 饱和原色 + ColorChecker 参考色块 | 是 | 无 |
| `calibration_board_compat.gltf` | `3.20 × 2.00 × 0.04` | 一体化综合校准板（M2 立即可烘焙渲染） | 是 | 无 |
| `calibration_board.gltf` | `3.20 × 2.00 × 0.04` | 一体化综合校准板（含 HDR `KHR_materials_emissive_strength`） | 否（待 M21） | `KHR_materials_emissive_strength` |

> 注：M20/M21 接入 `KHR_materials_emissive_strength` 后，可同步对照 Khronos 官方 `glTF-Sample-Assets` 的 `EmissiveStrengthTest` 模型做跨实现复验。

## 2. 一体化校准板布局（`3.20m × 2.00m`，`y = 0` 贴地，正面 `z = 0` 朝 `+Z`）

底板为线性反射率 `0.02` 的哑光深色背板（`x ∈ [-1.60, +1.60]`, `y ∈ [0.00, 2.00]`, `z ∈ [-0.04, -0.004]`），所有校准色块以 `4mm` 凸台（`z ∈ [-0.004, 0.00]`）无重叠安装，确保零 Z-fighting 且正面统一位于局部 `z = 0.000`。

```text
y = 2.00 +--------------------------------------------------------------------+
         |   [ Header Banner: x in [-1.50, +1.50], y in [1.88, 1.97] ]        |
y = 1.85 | +---------------+ +---------------+  +---------------------------+ |
         | | 18% GRAY sRGB | | 18% GRAY LIN  |  |  RED GRN BLU CYN MAG YEL  | |
         | |  u8=[118]^3   | | factor=0.18   |  |  SKIN FOL SKY BRK WHT BLK | |
         | |[-1.50,-0.84]  | |[-0.80,-0.14]  |  |  x in [-0.06, +1.50]      | |
y = 1.07 | +---------------+ +---------------+  +---------------------------+ |
y = 1.03 | +----------------------------------------------------------------+ |
         | | 12-Step Grayscale Ramp (.0005 .. .95), x in [-1.50, +1.50]     | |
y = 0.53 | +----------------------------------------------------------------+ |
y = 0.49 |   +------------------------------------------------------------+   |
         |   | 7-Step HDR Highlight Ladder (0.25 .. 16.0), [-1.40, +1.40] |   |
y = 0.04 |   +------------------------------------------------------------+   |
y = 0.00 +--------------------------------------------------------------------+
       x=-1.60                            x=0.00                            x=+1.60
```

## 3. 数值参考表

### 3.1 12 级单调灰阶（`grayscale_ramp_srgb.png`）

| Step ID | 目标线性值 | 贴图 sRGB u8 | IEC 61966-2-1 解码线性值 | 探针中心 UV `(u, v)` |
| --- | --- | --- | --- | --- |
{chr(10).join(gs_rows)}

### 3.2 7 级 HDR 高亮阶梯（`highlight_ramp_srgb.png` / `emissiveStrength` 或辐照度倍率）

| Step ID | 曝光前 HDR 亮度 | 0.5x 曝光 HDR / ACES u8 | 1.0x 曝光 HDR / ACES u8 | 2.0x 曝光 HDR / ACES u8 |
| --- | --- | --- | --- | --- |
{chr(10).join(hl_rows)}

### 3.3 12 饱和与参考色块（`color_swatches_srgb.png`）

| Swatch ID | 标签 | 贴图 sRGB u8 | IEC 61966-2-1 解码线性 RGB | 探针中心 UV `(u, v)` |
| --- | --- | --- | --- | --- |
{chr(10).join(sw_rows)}

## 4. 色彩空间、曝光与色调映射公式（对齐 `shaders/city.hlsl`）

1. **IEC 61966-2-1 sRGB -> 线性（解码）**：令 $c_s = u_8 / 255$，
   - $c_s \le 0.04045 \Rightarrow c_{{\text{{lin}}}} = c_s / 12.92$
   - $c_s > 0.04045 \Rightarrow c_{{\text{{lin}}}} = ((c_s + 0.055) / 1.055)^{{2.4}}$
2. **曝光前线性 HDR（不随曝光倍率变化）**：
   - 归一化单位漫反射模型（$E_{{\text{{inc}}}} = \pi$, $N \cdot L = 1$）：$L_{{\text{{hdr}}}} = \rho + L_e$
   - 单位辐照度朗伯模型（$E_{{\text{{inc}}}} = 1$, $N \cdot L = 1$）：$L_{{\text{{hdr}}}} = \rho / \pi + L_e$
   - 曝光缩放：$L_{{\text{{exp}}}} = \max(L_{{\text{{hdr}}}} \cdot E,\ 0)$，$E \in \{{0.5, 1.0, 2.0\}}$
3. **Narkowicz ACES 色调映射与 sRGB 编码（与 `shaders/city.hlsl` `tone()` / `toSrgb()` 完全一致）**：
   - $c_{{\text{{tm}}}} = \mathrm{{clamp}}\left(\frac{{L_{{\text{{exp}}}}(2.51 L_{{\text{{exp}}}} + 0.03)}}{{L_{{\text{{exp}}}}(2.43 L_{{\text{{exp}}}} + 0.59) + 0.14}},\ 0,\ 1\right)$
   - $c_{{\text{{srgb}}}} = 12.92 c_{{\text{{tm}}}}$（$c_{{\text{{tm}}}} \le 0.0031308$）否则 $1.055 c_{{\text{{tm}}}}^{{1/2.4}} - 0.055$
   - $u_8 = \lfloor 255 \cdot c_{{\text{{srgb}}}} + 0.5 \rfloor$
4. **M20 验收门槛**：曝光前 HDR 相对误差 $\le 0.5\%$（近黑绝对误差 $\le 0.0001$）；最终 8 位显示 RGB 每通道与独立 CPU 公式偏差 $\le 1$ 个色阶；亮度 $> 1$ 样本可读且灰阶严格单调无 NaN/Inf。

## 5. KDL 世界挂载与坐标换算

- 入口文件：`world/world.vworld`、`world/layers/base_calibration.vlayer`
- 挂载实体：`calibration_board_main` -> `../calibration_board_compat.gltf`
- 变换公式：`v_world = position + v_local * half_extents`
  - `position = (16.0, 0.0, 16.0)`，`half_extents = (1.0, 1.0, 1.0)`，`color = (1.0, 1.0, 1.0)`（显式置 1 避免 KDL 默认 `0.75` 乘染）
  - 世界包围盒：`x ∈ [14.40, 17.60]`，`y ∈ [0.00, 2.00]`，`z ∈ [15.96, 16.00]`，完全位于单块 `chunk (0, 0)` 内，正面 `z = 16.000` 朝 `+Z`
  - 推荐正射/透视复拍相机：`eye = (16.0, 1.0, 20.0)`，`target = (16.0, 1.0, 16.0)`，直射太阳 `azimuth = 90.0°, elevation = 30.0°`（$N \cdot L = \cos 30^\circ = 0.8660254$）

## 6. 确定性复现与校验命令

```powershell
python -B tools/gen_v04_calibration_assets.py
```

重复执行上述命令两次，所有输出文件的 SHA-256（记录于 `reference_values.json`）应逐字节完全一致。
"""
    (out_dir / "README.md").write_bytes(readme.encode("utf-8"))


# -----------------------------------------------------------------------------
# Built-in Self-Verification & Manifest Hashing
# -----------------------------------------------------------------------------

def sha256_file(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def self_verify(out_dir: Path, tex_info: dict[str, Any], patches: list[dict[str, Any]]) -> None:
    """Verify probe pixels, monotonic grayscale, and exact glTF/bin integrity."""
    # 1. Verify every textured patch's probe pixel and safety neighborhood match srgb_u8 exactly
    for p in patches:
        tex = p["texture"]
        px = p["probe_pixel"]
        srgb = p["srgb_u8"]
        if tex is None or px is None or srgb is None:
            continue
        canvas: RgbaCanvas = tex_info[tex]["canvas"]
        cx, cy = px
        expected = tuple(srgb)
        for dy in range(-10, 11):
            for dx in range(-10, 11):
                got = canvas.get_rgb(cx + dx, cy + dy)
                assert got == expected, (
                    f"Probe pixel mismatch for {p['patch_id']} in {tex} at ({cx+dx},{cy+dy}): "
                    f"got {got}, expected {expected}"
                )

    # 2. Verify 12-step grayscale strict monotonicity (both sRGB u8 and decoded linear)
    gs_cells = tex_info["grayscale_ramp_srgb.png"]["cells"]
    for a, b in zip(gs_cells, gs_cells[1:]):
        assert a["srgb_u8"][0] < b["srgb_u8"][0], "Grayscale sRGB u8 not strictly monotonic"
        assert a["decoded_linear_rgb"][0] < b["decoded_linear_rgb"][0], "Grayscale linear not strictly monotonic"

    # 3. Verify every generated .gltf against its .bin and .png references
    for gltf_path in sorted(out_dir.glob("*.gltf")):
        doc = json.loads(gltf_path.read_text(encoding="utf-8"))
        assert doc["asset"]["version"] == "2.0"
        for buf in doc["buffers"]:
            bin_path = out_dir / buf["uri"]
            assert bin_path.is_file(), f"Missing {bin_path}"
            bin_data = bin_path.read_bytes()
            assert len(bin_data) == buf["byteLength"], f"byteLength mismatch in {gltf_path.name}"
        for img in doc.get("images", []):
            img_path = out_dir / img["uri"]
            assert img_path.is_file(), f"Missing {img_path}"
            assert img_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        for bv in doc["bufferViews"]:
            assert bv["byteOffset"] % 4 == 0
            assert bv["byteLength"] % 4 == 0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tex_info = generate_textures(OUT_DIR)
    assets_meta, patches = build_all_gltf_assets(OUT_DIR, tex_info)
    write_kdl_world(OUT_DIR)
    write_readme(OUT_DIR, tex_info)
    self_verify(OUT_DIR, tex_info, patches)

    # Hash every generated artifact under calibration/ (excluding reference_values.json itself)
    file_manifest: dict[str, dict[str, Any]] = {}
    for path in sorted(OUT_DIR.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(OUT_DIR).as_posix()
        if rel == "reference_values.json":
            continue
        digest, size = sha256_file(path)
        file_manifest[rel] = {
            "bytes": size,
            "sha256": digest,
        }

    sun_dir = sun_direction_from_angles(WORLD_SUN_AZIMUTH_DEG, WORLD_SUN_ELEVATION_DEG)
    world_nl = round(sun_dir[2], 10)  # dot((0,0,1), sun_dir)

    reference_doc: dict[str, Any] = {
        "schema_version": 1,
        "suite": "vectis_v04_m20_linear_hdr_exposure_calibration",
        "generator": GENERATOR_NAME,
        "regeneration_command": "python -B tools/gen_v04_calibration_assets.py",
        "conventions": {
            "coordinate_system": "right_handed_y_up_meters",
            "front_normal": [0.0, 0.0, 1.0],
            "winding": "CCW",
            "uv_origin": "top_left_0_0_gltf2_d3d12",
            "world_transform": "v_world = position + v_local * half_extents",
            "srgb_eotf": "IEC 61966-2-1: c<=0.04045 ? c/12.92 : ((c+0.055)/1.055)^2.4",
            "srgb_oetf": "IEC 61966-2-1: c<=0.0031308 ? 12.92*c : 1.055*c^(1/2.4)-0.055",
            "tonemap_operator": "Narkowicz ACES filmic matching shaders/city.hlsl::tone",
            "tonemap_formula": "clamp((c*(2.51*c+0.03))/(c*(2.43*c+0.59)+0.14), 0, 1), where c = max(hdr * exposure, 0)",
            "exposure_multipliers": list(EXPOSURE_LEVELS),
            "acceptance_thresholds_m20": {
                "hdr_sum_relative_error_max": 0.005,
                "near_black_absolute_error_max": 0.0001,
                "final_display_srgb_u8_channel_delta_max": 1,
                "require_hdr_invariance_across_exposures": True,
                "require_luminance_gt_1_readable": True,
                "require_grayscale_strictly_monotonic": True,
                "require_all_values_finite": True,
            },
        },
        "lighting_models": {
            "unit_nl1": {
                "description": "Normalized diffuse calibration lighting (incident irradiance E_inc = pi, N.L = 1.0 -> diffuse radiance L_d = albedo) plus emissive radiance.",
                "diffuse_scale": 1.0,
                "emissive_scale": 1.0,
            },
            "unit_irradiance": {
                "description": "Physical unit irradiance Lambertian lighting (incident irradiance E_inc = 1.0, N.L = 1.0 -> diffuse radiance L_d = albedo / pi) plus emissive radiance.",
                "diffuse_scale": round(1.0 / math.pi, 10),
                "emissive_scale": 1.0,
            },
            "kdl_world_sun": {
                "world_file": "world/world.vworld",
                "sun_angle_deg": [WORLD_SUN_AZIMUTH_DEG, WORLD_SUN_ELEVATION_DEG],
                "sun_direction": sun_dir,
                "board_front_nl": world_nl,
            },
        },
        "hdr_irradiance_multiplier_table": {
            "description": "Irradiance multiplier per highlight step for M2-compatible unit-albedo panels (highlight_ramp_compat.gltf & calibration_board_compat.gltf) prior to M21 KHR_materials_emissive_strength.",
            "steps": [
                {
                    "step_index": i,
                    "step_id": step_id,
                    "label": label,
                    "irradiance_multiplier": strength,
                    "expected_unit_albedo_hdr": evaluate_exposure_reference([strength, strength, strength]),
                }
                for i, (step_id, strength, label) in enumerate(HIGHLIGHT_STEPS)
            ],
            "external_conformance_reference": "KhronosGroup/glTF-Sample-Assets EmissiveStrengthTest",
        },
        "world_mount": {
            "world_file": "world/world.vworld",
            "layer_file": "world/layers/base_calibration.vlayer",
            "entity_id": "calibration_board_main",
            "asset": "../calibration_board_compat.gltf",
            "position": list(WORLD_POSITION),
            "half_extents": list(WORLD_HALF_EXTENTS),
            "color_tint": list(WORLD_TINT),
            "world_bounds": {
                "min": [WORLD_POSITION[0] - 1.60, WORLD_POSITION[1], WORLD_POSITION[2] - 0.04],
                "max": [WORLD_POSITION[0] + 1.60, WORLD_POSITION[1] + 2.00, WORLD_POSITION[2]],
            },
            "home_chunk": [0, 0],
            "recommended_camera": {
                "eye": [WORLD_POSITION[0], WORLD_POSITION[1] + 1.0, WORLD_POSITION[2] + 4.0],
                "target": [WORLD_POSITION[0], WORLD_POSITION[1] + 1.0, WORLD_POSITION[2]],
                "up": [0.0, 1.0, 0.0],
                "vertical_fov_deg": 35.0,
            },
        },
        "textures": {
            name: {
                "width": info["width"],
                "height": info["height"],
                "color_space": "srgb",
                "pixel_format": "rgba8_unorm_srgb",
                "bytes": file_manifest[name]["bytes"],
                "sha256": file_manifest[name]["sha256"],
            }
            for name, info in sorted(tex_info.items())
        },
        "assets": assets_meta,
        "patches": patches,
        "files": file_manifest,
    }

    ref_text = json.dumps(reference_doc, indent=2, sort_keys=False) + "\n"
    (OUT_DIR / "reference_values.json").write_bytes(ref_text.encode("utf-8"))

    ref_sha, ref_bytes = sha256_file(OUT_DIR / "reference_values.json")
    print(f"Generated {len(file_manifest) + 1} files in {OUT_DIR}")
    print(f"  Textures: {len(tex_info)}")
    print(f"  glTF assets: {len(assets_meta)} ({sum(1 for m in assets_meta.values() if m['m2_gltf_import_compatible'])} M2-compat, {sum(1 for m in assets_meta.values() if not m['m2_gltf_import_compatible'])} HDR-emissive)")
    print(f"  Calibrated patches recorded: {len(patches)}")
    print(f"  reference_values.json: {ref_bytes} bytes, sha256={ref_sha}")


if __name__ == "__main__":
    main()
