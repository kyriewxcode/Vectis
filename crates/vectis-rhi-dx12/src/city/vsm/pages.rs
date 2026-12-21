//! World-space shadow pages. Each 16x16 window maps bijectively into its own
//! quadrant of the 32x32 atlas. Only pages newly written this frame need draws.

const LEVELS: usize = 4;
const SIDE: usize = 16;
const AREA: usize = SIDE * SIDE;
const TOTAL: usize = LEVELS * AREA;
const ATLAS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    level: u32,
    x: i32,
    y: i32,
}

impl Key {
    // Only the low four bits of each delta select a slot. Wrapping subtraction
    // keeps this valid across zero and large jumps between signed coordinates.
    fn slot(self, anchor: [i32; 2]) -> usize {
        let x = self.x.wrapping_sub(anchor[0]) as usize % SIDE;
        let y = self.y.wrapping_sub(anchor[1]) as usize % SIDE;
        y * SIDE + x
    }

    fn inside(self, origin: [i32; 2]) -> bool {
        (self.x.wrapping_sub(origin[0]) as usize) < SIDE
            && (self.y.wrapping_sub(origin[1]) as usize) < SIDE
    }
}

#[derive(Clone)]
pub(super) struct Cache {
    // One anchor per quadrant. Moving the logical window does not move its
    // physical page contents. Store full keys to distinguish collisions.
    anchors: [[i32; 2]; LEVELS],
    owners: Box<[Option<Key>]>,
}

impl Default for Cache {
    fn default() -> Self {
        Self {
            anchors: [[0; 2]; LEVELS],
            owners: vec![None; TOTAL].into_boxed_slice(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rect {
    pub(super) level: u32,
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) px: u32,
    pub(super) py: u32,
    pub(super) w: u32,
    pub(super) h: u32,
}

pub(super) struct Plan {
    /// Requested logical pages only. Zero is unmapped, otherwise 1 + atlas slot.
    pub(super) table: [u32; TOTAL],
    pub(super) rects: Vec<Rect>,
    pub(super) requested: u32,
    pub(super) updated: u32,
    pub(super) evicted: u32,
    /// Includes valid slots not requested this frame.
    pub(super) resident: u32,
}

impl Plan {
    // Take a horizontal run, then extend it vertically while every page is
    // dirty. Split at physical wrap seams even if logical coordinates touch.
    fn rectangles(&mut self, level: usize, mut dirty: [u16; SIDE]) {
        for y in 0..SIDE {
            while dirty[y] != 0 {
                let x = dirty[y].trailing_zeros() as usize;
                let slot = self.table[level * AREA + y * SIDE + x] as usize - 1;
                let (px, py) = (slot % ATLAS, slot / ATLAS);
                let run = (dirty[y] >> x).trailing_ones() as usize;
                let w = run.min(SIDE - px % SIDE);
                let mask = (u16::MAX >> (SIDE - w)) << x;
                let mut h = 0;
                while y + h < SIDE && py % SIDE + h < SIDE && dirty[y + h] & mask == mask {
                    dirty[y + h] &= !mask;
                    h += 1;
                }
                self.rects.push(Rect {
                    level: level as u32,
                    x: x as u32,
                    y: y as u32,
                    px: px as u32,
                    py: py as u32,
                    w: w as u32,
                    h: h as u32,
                });
            }
        }
    }
}

impl Cache {
    pub(super) fn invalidate(&mut self) {
        self.owners.fill(None);
    }

    pub(super) fn invalidate_page(&mut self, level: u32, x: i32, y: i32) -> bool {
        let Some(&anchor) = self.anchors.get(level as usize) else {
            return false;
        };
        let key = Key { level, x, y };
        let owner = &mut self.owners[level as usize * AREA + key.slot(anchor)];
        if *owner == Some(key) {
            *owner = None;
            return true;
        }
        false
    }

    pub(super) fn invalidate_region(
        &mut self,
        level: usize,
        [x, y, right, bottom]: [i32; 4],
    ) -> u32 {
        let mut invalidated = 0u32;
        // Keep the cost bounded even for an oversized caster or a very fine clipmap.
        if right.saturating_sub(x) < 16 && bottom.saturating_sub(y) < 16 {
            for py in y..=bottom {
                for px in x..=right {
                    if self.invalidate_page(level as u32, px, py) {
                        invalidated += 1;
                    }
                }
            }
        } else {
            for slot in &mut self.owners[level * AREA..][..AREA] {
                if slot.is_some_and(|k| (x..=right).contains(&k.x) && (y..=bottom).contains(&k.y)) {
                    *slot = None;
                    invalidated += 1;
                }
            }
        }
        invalidated
    }

    #[cfg(test)]
    pub(super) fn plan(&mut self, origins: [[i32; 2]; LEVELS], wanted: &[bool; TOTAL]) -> Plan {
        self.plan_budgeted(origins, wanted, usize::MAX)
    }

    /// Plan VSM page mappings and dirty-rect updates, capping newly rendered
    /// pages to `max_updates` in priority order (cascade `0 -> 1 -> 2 -> 3`).
    /// Over-budget dirty pages remain unmapped (`table == 0`) so shaders fall
    /// back seamlessly to coarser cascades until subsequent frames catch up.
    pub(super) fn plan_budgeted(
        &mut self,
        origins: [[i32; 2]; LEVELS],
        wanted: &[bool; TOTAL],
        max_updates: usize,
    ) -> Plan {
        let mut plan = Plan {
            table: [0; TOTAL],
            rects: Vec::new(),
            requested: 0,
            updated: 0,
            evicted: 0,
            resident: 0,
        };
        for (level, origin) in origins.into_iter().enumerate() {
            let base = level * AREA;
            let requests = &wanted[base..base + AREA];
            if !requests.iter().any(|&v| v) {
                continue;
            }
            let owners = &mut self.owners[base..base + AREA];
            // Align a cold start or complete replacement to a single draw.
            // A sparse or budgeted request must not discard/desync reusable slots.
            if owners.iter().all(Option::is_none)
                || (max_updates == usize::MAX
                    && requests.iter().all(|&v| v)
                    && !owners.iter().flatten().any(|key| key.inside(origin)))
            {
                self.anchors[level] = origin;
            }
            let mut dirty = [0u16; SIDE];
            for (i, &request) in requests.iter().enumerate() {
                if !request {
                    continue;
                }
                plan.requested += 1;
                let (x, y) = (i % SIDE, i / SIDE);
                let key = Key {
                    level: level as u32,
                    x: origin[0].wrapping_add(x as i32),
                    y: origin[1].wrapping_add(y as i32),
                };
                let slot = key.slot(self.anchors[level]);
                let px = level % 2 * SIDE + slot % SIDE;
                let py = level / 2 * SIDE + slot / SIDE;
                if owners[slot] == Some(key) {
                    plan.table[base + i] = 1 + (py * ATLAS + px) as u32;
                } else if (plan.updated as usize) < max_updates {
                    plan.table[base + i] = 1 + (py * ATLAS + px) as u32;
                    plan.evicted += u32::from(owners[slot].is_some());
                    plan.updated += 1;
                    owners[slot] = Some(key);
                    dirty[y] |= 1 << x;
                }
            }
            plan.rectangles(level, dirty);
        }
        plan.resident = self.owners.iter().flatten().count() as u32;
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Decode every draw back into the two address spaces. A rectangle must
    // neither overwrite a cache hit nor bridge a hole or a physical seam.
    fn checked(cache: &mut Cache, origins: [[i32; 2]; LEVELS], wanted: &[bool; TOTAL]) -> Plan {
        let old = cache.clone();
        let plan = cache.plan(origins, wanted);
        let mut drawn = vec![false; TOTAL];
        let mut mapped = vec![false; TOTAL];
        for r in &plan.rects {
            assert!(r.w > 0 && r.h > 0 && r.x + r.w <= 16 && r.y + r.h <= 16);
            assert!(r.px + r.w <= 32 && r.py + r.h <= 32);
            for y in 0..r.h {
                for x in 0..r.w {
                    let i = (r.level * 256 + (r.y + y) * 16 + r.x + x) as usize;
                    assert_eq!(plan.table[i], 1 + (r.py + y) * 32 + r.px + x);
                    assert!(!drawn[i]);
                    drawn[i] = true;
                }
            }
        }
        for (i, &slot) in plan.table.iter().enumerate() {
            assert_eq!(slot != 0, wanted[i]);
            if slot != 0 {
                assert!(!mapped[slot as usize - 1]);
                mapped[slot as usize - 1] = true;
                let level = i / AREA;
                let key = Key {
                    level: level as u32,
                    x: origins[level][0] + (i % SIDE) as i32,
                    y: origins[level][1] + (i / SIDE % SIDE) as i32,
                };
                assert_eq!(
                    drawn[i],
                    !old.owners[level * AREA..][..AREA].contains(&Some(key))
                );
            }
        }
        assert_eq!(
            plan.requested as usize,
            wanted.iter().filter(|&&v| v).count()
        );
        assert_eq!(plan.updated as usize, drawn.iter().filter(|&&v| v).count());
        assert_eq!(
            plan.resident + plan.evicted,
            old.owners.iter().flatten().count() as u32 + plan.updated
        );
        plan
    }

    #[test]
    fn cold_warm_and_empty_demand() {
        let mut cache = Cache::default();
        let origins = [[-25, 7], [12, -3], [-4, -9], [0, 0]];
        let cold = checked(&mut cache, origins, &[true; TOTAL]);
        assert_eq!((cold.updated, cold.evicted, cold.resident), (1024, 0, 1024));
        assert_eq!(cold.rects.len(), 4);
        for (level, r) in cold.rects.iter().enumerate() {
            assert_eq!((r.x, r.y, r.w, r.h), (0, 0, 16, 16));
            assert_eq!(
                (r.px, r.py),
                ((level as u32 % 2) * 16, (level as u32 / 2) * 16)
            );
        }
        let empty = checked(&mut cache, [[70, -10]; LEVELS], &[false; TOTAL]);
        assert_eq!(
            (empty.requested, empty.updated, empty.resident),
            (0, 0, 1024)
        );
        let warm = checked(&mut cache, origins, &[true; TOTAL]);
        assert_eq!(warm.table, cold.table);
        assert!(warm.rects.is_empty());
    }

    #[test]
    fn invalidate_only_resident_pages_in_mask_footprint() {
        let mut cache = Cache::default();
        let origins = [[-8, -8]; LEVELS];
        checked(&mut cache, origins, &[true; TOTAL]);
        cache.invalidate_region(0, [-10000, 2, 10000, 3]);
        cache.invalidate_region(1, [-9, -9, -7, -7]);
        cache.invalidate_region(2, [8, 8, 2100, 1100]);
        let p = checked(&mut cache, origins, &[true; TOTAL]);
        assert_eq!((p.updated, p.evicted, p.resident), (36, 0, 1024));
    }

    #[test]
    fn slide_across_zero_and_return() {
        let mut cache = Cache::default();
        let wanted = std::array::from_fn(|i| i / AREA == 1);
        let start = checked(&mut cache, [[-1, -1]; LEVELS], &wanted);
        let east = checked(&mut cache, [[0, -1]; LEVELS], &wanted);
        assert_eq!((east.updated, east.evicted), (16, 16));
        assert_eq!(
            east.rects,
            [Rect {
                level: 1,
                x: 15,
                y: 0,
                px: 16,
                py: 0,
                w: 1,
                h: 16,
            }]
        );
        for y in 0..SIDE {
            let row = AREA + y * SIDE;
            assert_eq!(east.table[row..row + 15], start.table[row + 1..row + 16]);
        }
        let south = checked(&mut cache, [[0, 0]; LEVELS], &wanted);
        assert_eq!((south.updated, south.rects.len()), (16, 2));
        let back = checked(&mut cache, [[-1, -1]; LEVELS], &wanted);
        assert_eq!(back.table, start.table);
        assert_eq!((back.updated, back.evicted, back.rects.len()), (31, 31, 2));
    }

    #[test]
    fn full_teleport_realigns_all_quadrants() {
        let mut cache = Cache::default();
        checked(&mut cache, [[i32::MIN, -30]; LEVELS], &[true; TOTAL]);
        let jump = checked(&mut cache, [[i32::MAX - 20, 99]; LEVELS], &[true; TOTAL]);
        assert_eq!(
            (jump.updated, jump.evicted, jump.rects.len()),
            (1024, 1024, 4)
        );
    }

    #[test]
    fn sparse_collisions_and_invalidation_are_keyed_by_world_page() {
        let mut cache = Cache::default();
        let origins = [[-8, -8]; LEVELS];
        let sparse = std::array::from_fn(|i| (i % 17 == 0 || i % 7 < 3) && i / AREA != 2);
        let cold = checked(&mut cache, origins, &sparse);
        assert_eq!(cold.requested, cold.resident);
        let mut single = [false; TOTAL];
        single[0] = true;
        let alias = checked(&mut cache, [[8, -8]; LEVELS], &single);
        assert_eq!(
            (alias.updated, alias.evicted, alias.resident),
            (1, 1, cold.resident)
        );
        cache.invalidate_page(0, -8, -8); // Old key aliases the new owner.
        assert_eq!(checked(&mut cache, [[8, -8]; LEVELS], &single).updated, 0);
        let back = checked(&mut cache, origins, &sparse);
        assert_eq!((back.updated, back.evicted), (1, 1));
        let mut clone = cache.clone();
        clone.invalidate_page(0, -8, -8);
        let patch = checked(&mut clone, origins, &sparse);
        assert_eq!(
            (patch.updated, patch.evicted, patch.resident),
            (1, 0, cold.resident)
        );
        assert_eq!(checked(&mut cache, origins, &sparse).updated, 0);
        cache.invalidate();
        let reset = checked(&mut cache, origins, &sparse);
        assert_eq!((reset.updated, reset.evicted), (cold.updated, 0));
    }

    #[test]
    fn budgeted_plan_prioritizes_fine_cascades_and_converges_without_thrash() {
        let mut cache = Cache::default();
        let origins = [[-8, -8]; LEVELS];
        let wanted = [true; TOTAL];
        // Frame 1: cap to 20 pages -> all 20 must come from level 0, deferred pages stay unmapped (0).
        let p1 = cache.plan_budgeted(origins, &wanted, 20);
        assert_eq!(p1.updated, 20);
        assert_eq!(p1.resident, 20);
        assert!(p1.rects.iter().all(|r| r.level == 0));
        assert_eq!(p1.table[..AREA].iter().filter(|&&s| s != 0).count(), 20);
        assert!(p1.table[AREA..].iter().all(|&s| s == 0));

        // Run budgeted frames until all 1024 pages converge with zero evictions.
        let mut total_updated = p1.updated;
        for _ in 0..60 {
            let p = cache.plan_budgeted(origins, &wanted, 20);
            assert!(p.updated <= 20);
            assert_eq!(p.evicted, 0);
            total_updated += p.updated;
            if p.updated == 0 {
                break;
            }
        }
        assert_eq!(total_updated, TOTAL as u32);
        let warm = cache.plan_budgeted(origins, &wanted, 20);
        assert_eq!((warm.updated, warm.resident), (0, TOTAL as u32));
        assert!(warm.table.iter().all(|&s| s != 0));
    }
}
