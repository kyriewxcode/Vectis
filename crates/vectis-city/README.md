# Streaming City

Run `vectis city generate --out city --instances 10000` in a directory where
`city` is empty or absent. The generator writes only new files and writes
`report.json` last. To regenerate a modified sample, use a fresh output path.
The count can be any integer from 192 through 10816, including 256 and 1024.

The world covers 8 × 8 cells of 256 m in X and Z. Each cell receives an equal
share of the requested population. Remainders are assigned with X varying first.
The SplitMix64 finalizer ranks 16 m plots with seed `0x564543544953`.
IDs use plot coordinates so increasing density preserves occupied plots and IDs.
All geometry and pixel patterns are generated in the `vectis-city` crate.

## Assets and edits

* `world.vworld` applies `layers/base_city.vlayer` followed by the initially
  empty `layers/props_override.vlayer`. The avenue at Z = 128 m has two
  rectangular buildings, `city_A` and `city_B`. Both start at ground level.
* Gabled houses in each cell share a 64 × 64 sRGB facade atlas. The root-relative
  `texture` in `report.json` identifies one PNG that can be replaced independently.
  Street shelters and the two buildings on the avenue share the civic material.
  Shelters span internal east boundaries and are declared once each.
* `lods.json` maps each base glTF path to two glTF draws in near-to-far order.
  Both use the same transform, local bounds and material. Each draw provides
  a world-relative `asset`, `first_index` and `index_count` in units of indices.
  The KDL layer uses the near mesh. To bake the simplified variant independently,
  substitute the far paths in a copy of the layer. All binaries use little-endian
  float32 position, normal and UV with stride 32, followed by uint16 indices.

## Optional skyline

Add `--skyline` to the generator for a second world with the same plot IDs,
avenue and trajectories. This version adds five near/far pairs, district
centers, brick and glass facades, crown towers and trees. It uses KDL tints
and 128 × 128 sRGB atlases with mipmapped filtering. Run the standard
benchmark on the default sample. The skyline has a larger working set and is
a separate visual demonstration. A streaming view uses its own budget.

## Camera tracks

`tracks/low.json` and `tracks/high.json` contain evenly spaced positions in meters
at 60 simulation ticks per second. For tick `i` of `N`, linearly interpolate the
keys at `(i - 1) / (N - 1)` of the track, using the first key for a one-tick run.
Aim from the interpolated position to that position plus `look_offset` and use
the supplied `up` vector. The low track makes two round trips along an open
diagonal street. The high track starts directly above the center of the city.
