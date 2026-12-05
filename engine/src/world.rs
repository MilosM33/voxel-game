//! Voxel storage in 32x32x32 chunks, with tracking of which chunks need redrawing.

use std::collections::VecDeque;

use glam::{IVec3, Vec3};

use crate::palette::Palette;

pub type Voxel = u8;
pub const EMPTY: Voxel = 0;
/// Chunk edge length in voxels.
pub const CHUNK: i32 = 1 << CHUNK_SHIFT;
const CHUNK_SHIFT: i32 = 5;
const CHUNK_VOLUME: usize = (CHUNK * CHUNK * CHUNK) as usize;

/// What a ram hit: see [`World::carve_oriented_box`].
#[derive(Default, Debug)]
pub struct RamResult {
    /// Cubes knocked out, with what they were.
    pub removed: Vec<(IVec3, Voxel)>,
    /// Cubes in the way that were too hard to break.
    pub blocked: usize,
}

pub struct World {
    size_chunks: IVec3,
    chunks: Vec<Option<Box<[Voxel; CHUNK_VOLUME]>>>,
    dirty_flag: Vec<bool>,
    dirty_queue: VecDeque<usize>,
    solid_count: usize,
}

impl World {
    /// An empty world of the given size in chunks. Every chunk starts dirty.
    pub fn new(size_chunks: IVec3) -> Self {
        assert!(size_chunks.min_element() > 0, "world size must be positive");
        let n = (size_chunks.x * size_chunks.y * size_chunks.z) as usize;
        Self {
            size_chunks,
            chunks: vec![None; n],
            dirty_flag: vec![true; n],
            dirty_queue: (0..n).collect(),
            solid_count: 0,
        }
    }

    pub fn solid_count(&self) -> usize {
        self.solid_count
    }

    /// True if the chunk has never been populated with a solid voxel.
    pub fn chunk_is_empty(&self, c: IVec3) -> bool {
        self.chunk_index(c).map_or(true, |ci| self.chunks[ci].is_none())
    }

    /// The raw voxels of a chunk, or `None` when the chunk is empty or out of range.
    pub fn chunk_voxels(&self, c: IVec3) -> Option<&[Voxel; CHUNK_VOLUME]> {
        let ci = self.chunk_index(c)?;
        self.chunks[ci].as_deref()
    }

    /// Number of allocated (non-empty) 32x32x32 chunks.
    pub fn allocated_chunks(&self) -> usize {
        self.chunks.iter().filter(|c| c.is_some()).count()
    }

    /// Size in voxels.
    pub fn size(&self) -> IVec3 {
        self.size_chunks * CHUNK
    }

    pub fn size_chunks(&self) -> IVec3 {
        self.size_chunks
    }

    pub fn in_bounds(&self, p: IVec3) -> bool {
        p.cmpge(IVec3::ZERO).all() && p.cmplt(self.size()).all()
    }

    fn chunk_index(&self, c: IVec3) -> Option<usize> {
        if c.cmpge(IVec3::ZERO).all() && c.cmplt(self.size_chunks).all() {
            Some((c.x + self.size_chunks.x * (c.z + self.size_chunks.z * c.y)) as usize)
        } else {
            None
        }
    }

    fn chunk_coord(&self, index: usize) -> IVec3 {
        let i = index as i32;
        let s = self.size_chunks;
        IVec3::new(i % s.x, i / (s.x * s.z), (i / s.x) % s.z)
    }

    fn local_index(p: IVec3) -> usize {
        let l = p & (CHUNK - 1);
        (l.x + CHUNK * (l.z + CHUNK * l.y)) as usize
    }

    /// The voxel at `p`; `EMPTY` outside the world.
    pub fn get(&self, p: IVec3) -> Voxel {
        if !self.in_bounds(p) {
            return EMPTY;
        }
        let ci = self.chunk_index(p >> CHUNK_SHIFT).unwrap();
        match &self.chunks[ci] {
            Some(chunk) => chunk[Self::local_index(p)],
            None => EMPTY,
        }
    }

    pub fn is_solid(&self, p: IVec3) -> bool {
        self.get(p) != EMPTY
    }

    /// Sets the voxel at `p`. Returns false (and changes nothing) outside the world.
    pub fn set(&mut self, p: IVec3, v: Voxel) -> bool {
        if !self.in_bounds(p) {
            return false;
        }
        let c = p >> CHUNK_SHIFT;
        let ci = self.chunk_index(c).unwrap();
        let li = Self::local_index(p);
        let chunk = match &mut self.chunks[ci] {
            Some(chunk) => chunk,
            None => {
                if v == EMPTY {
                    return true;
                }
                self.chunks[ci] = Some(vec![EMPTY; CHUNK_VOLUME].into_boxed_slice().try_into().unwrap());
                self.chunks[ci].as_mut().unwrap()
            }
        };
        let old = chunk[li];
        if old == v {
            return true;
        }
        if old == EMPTY {
            self.solid_count += 1;
        } else if v == EMPTY {
            self.solid_count -= 1;
        }
        chunk[li] = v;
        self.mark_dirty(c);
        // A voxel on a chunk face (or edge, or corner) changes what the
        // neighbouring chunks must draw there, including corner darkening.
        let l = p & (CHUNK - 1);
        let step = |a: i32| -> &'static [i32] {
            if a == 0 {
                &[-1, 0]
            } else if a == CHUNK - 1 {
                &[0, 1]
            } else {
                &[0]
            }
        };
        for &dx in step(l.x) {
            for &dy in step(l.y) {
                for &dz in step(l.z) {
                    if (dx, dy, dz) != (0, 0, 0) {
                        self.mark_dirty(c + IVec3::new(dx, dy, dz));
                    }
                }
            }
        }
        true
    }

    fn mark_dirty(&mut self, c: IVec3) {
        if let Some(ci) = self.chunk_index(c) {
            if !self.dirty_flag[ci] {
                self.dirty_flag[ci] = true;
                self.dirty_queue.push_back(ci);
            }
        }
    }

    /// Hands out up to `max` chunks that need redrawing, oldest first.
    pub fn take_dirty(&mut self, max: usize) -> Vec<IVec3> {
        let n = max.min(self.dirty_queue.len());
        let taken: Vec<usize> = self.dirty_queue.drain(..n).collect();
        taken
            .into_iter()
            .map(|ci| {
                self.dirty_flag[ci] = false;
                self.chunk_coord(ci)
            })
            .collect()
    }

    pub fn dirty_count(&self) -> usize {
        self.dirty_queue.len()
    }
}

/// Bulk edits: the destructible-terrain part of the world.
impl World {
    /// Calls `f` for every in-world voxel whose centre is within `radius` of `center`.
    fn for_sphere(&self, center: Vec3, radius: f32, mut f: impl FnMut(IVec3)) {
        if !center.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return;
        }
        let max = self.size() - IVec3::ONE;
        let lo = (center - radius).floor().max(Vec3::ZERO).as_ivec3();
        let hi = (center + radius).ceil().min(max.as_vec3()).as_ivec3();
        for y in lo.y..=hi.y {
            for z in lo.z..=hi.z {
                for x in lo.x..=hi.x {
                    let p = IVec3::new(x, y, z);
                    if (p.as_vec3() + 0.5).distance_squared(center) <= radius * radius {
                        f(p);
                    }
                }
            }
        }
    }

    /// Removes the voxel at `p` if `power` can break it, returning what was there.
    pub fn dig(&mut self, p: IVec3, power: u8, palette: &Palette) -> Option<Voxel> {
        let old = self.get(p);
        if old == EMPTY || !palette.breakable(old, power) {
            return None;
        }
        self.set(p, EMPTY);
        Some(old)
    }

    /// Blasts out a sphere. Voxels harder than `power` survive.
    /// Returns every removed voxel with what it was, e.g. to spawn debris or count pickups.
    pub fn carve_sphere(
        &mut self,
        center: Vec3,
        radius: f32,
        power: u8,
        palette: &Palette,
    ) -> Vec<(IVec3, Voxel)> {
        let mut targets = Vec::new();
        self.for_sphere(center, radius, |p| targets.push(p));
        self.dig_all(targets, power, palette)
    }

    /// Removes a box of voxels, `min` and `max` both included. Same rules as `carve_sphere`.
    pub fn carve_box(
        &mut self,
        min: IVec3,
        max: IVec3,
        power: u8,
        palette: &Palette,
    ) -> Vec<(IVec3, Voxel)> {
        let lo = min.max(IVec3::ZERO);
        let hi = max.min(self.size() - IVec3::ONE);
        let mut targets = Vec::new();
        for y in lo.y..=hi.y {
            for z in lo.z..=hi.z {
                for x in lo.x..=hi.x {
                    targets.push(IVec3::new(x, y, z));
                }
            }
        }
        self.dig_all(targets, power, palette)
    }

    fn dig_all(
        &mut self,
        targets: Vec<IVec3>,
        power: u8,
        palette: &Palette,
    ) -> Vec<(IVec3, Voxel)> {
        targets
            .into_iter()
            .filter_map(|p| self.dig(p, power, palette).map(|old| (p, old)))
            .collect()
    }

    /// For rams and ploughs: everything inside an upright box turned by `yaw` (as
    /// [`crate::Camera`] yaw: the box's length runs along its local Z). Cubes weak
    /// enough for `power` are removed; the rest are counted as `blocked`.
    pub fn carve_oriented_box(
        &mut self,
        centre: Vec3,
        half: Vec3,
        yaw: f32,
        power: u8,
        palette: &Palette,
    ) -> RamResult {
        let mut result = RamResult::default();
        if !centre.is_finite() || !half.is_finite() || !yaw.is_finite() {
            return result;
        }
        let (sin, cos) = yaw.sin_cos();
        // The upright box that surrounds the turned one.
        let reach = Vec3::new(
            cos.abs() * half.x + sin.abs() * half.z,
            half.y,
            sin.abs() * half.x + cos.abs() * half.z,
        );
        let lo = (centre - reach).floor().as_ivec3().max(IVec3::ZERO);
        let hi = (centre + reach).ceil().as_ivec3().min(self.size());
        for y in lo.y..hi.y {
            for z in lo.z..hi.z {
                for x in lo.x..hi.x {
                    let p = IVec3::new(x, y, z);
                    let d = p.as_vec3() + 0.5 - centre;
                    // The cube's centre in the box's own axes.
                    let local = Vec3::new(cos * d.x - sin * d.z, d.y, sin * d.x + cos * d.z);
                    if local.abs().cmpgt(half).any() {
                        continue;
                    }
                    let voxel = self.get(p);
                    if voxel == EMPTY {
                        continue;
                    }
                    if palette.breakable(voxel, power) {
                        self.set(p, EMPTY);
                        result.removed.push((p, voxel));
                    } else {
                        result.blocked += 1;
                    }
                }
            }
        }
        result
    }

    /// Fills the empty voxels of a sphere with `v`. Returns how many were filled.
    pub fn fill_sphere(&mut self, center: Vec3, radius: f32, v: Voxel) -> usize {
        let mut targets = Vec::new();
        self.for_sphere(center, radius, |p| targets.push(p));
        let mut filled = 0;
        for p in targets {
            if self.get(p) == EMPTY {
                self.set(p, v);
                filled += 1;
            }
        }
        filled
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::UNBREAKABLE;

    fn v(x: i32, y: i32, z: i32) -> IVec3 {
        IVec3::new(x, y, z)
    }

    fn drained(size: IVec3) -> World {
        let mut w = World::new(size);
        w.take_dirty(usize::MAX);
        w
    }

    fn dirty_set(w: &mut World) -> Vec<IVec3> {
        let mut d = w.take_dirty(usize::MAX);
        d.sort_by_key(|c| (c.x, c.y, c.z));
        d
    }

    #[test]
    fn get_outside_is_empty() {
        let w = World::new(v(2, 1, 1));
        assert_eq!(w.size(), v(64, 32, 32));
        assert_eq!(w.get(v(-1, 0, 0)), EMPTY);
        assert_eq!(w.get(v(64, 0, 0)), EMPTY);
        assert_eq!(w.get(v(0, 32, 0)), EMPTY);
    }

    #[test]
    fn set_outside_is_ignored() {
        let mut w = drained(v(2, 1, 1));
        assert!(!w.set(v(-1, 0, 0), 3));
        assert_eq!(w.dirty_count(), 0);
    }

    #[test]
    fn set_then_get() {
        let mut w = World::new(v(2, 1, 1));
        assert!(w.set(v(5, 6, 7), 9));
        assert_eq!(w.get(v(5, 6, 7)), 9);
        assert!(w.is_solid(v(5, 6, 7)));
        assert!(!w.is_solid(v(5, 6, 8)));
    }

    #[test]
    fn new_world_is_all_dirty() {
        assert_eq!(World::new(v(2, 1, 1)).dirty_count(), 2);
    }

    #[test]
    fn set_marks_own_chunk_dirty() {
        let mut w = drained(v(2, 1, 1));
        w.set(v(5, 5, 5), 1);
        assert_eq!(w.take_dirty(10), vec![v(0, 0, 0)]);
        assert!(w.take_dirty(10).is_empty());
    }

    #[test]
    fn set_on_border_marks_neighbour() {
        let mut w = drained(v(2, 1, 1));
        w.set(v(31, 5, 5), 1);
        assert_eq!(dirty_set(&mut w), vec![v(0, 0, 0), v(1, 0, 0)]);
        w.set(v(32, 5, 5), 1);
        assert_eq!(dirty_set(&mut w), vec![v(0, 0, 0), v(1, 0, 0)]);
    }

    #[test]
    fn set_same_value_not_dirty() {
        let mut w = drained(v(2, 1, 1));
        w.set(v(5, 5, 5), EMPTY);
        assert_eq!(w.dirty_count(), 0);
    }

    #[test]
    fn take_dirty_respects_max() {
        let mut w = World::new(v(3, 1, 1));
        assert_eq!(w.take_dirty(2).len(), 2);
        assert_eq!(w.dirty_count(), 1);
    }

    fn filled(size: IVec3, voxel: Voxel) -> World {
        let mut w = World::new(size);
        let s = w.size();
        for y in 0..s.y {
            for z in 0..s.z {
                for x in 0..s.x {
                    w.set(v(x, y, z), voxel);
                }
            }
        }
        w.take_dirty(usize::MAX);
        w
    }

    fn count(w: &World, voxel: Voxel) -> usize {
        let s = w.size();
        let mut n = 0;
        for y in 0..s.y {
            for z in 0..s.z {
                for x in 0..s.x {
                    n += (w.get(v(x, y, z)) == voxel) as usize;
                }
            }
        }
        n
    }

    #[test]
    fn carve_sphere_removes_and_reports() {
        let mut w = filled(v(1, 1, 1), 1);
        let removed = w.carve_sphere(Vec3::splat(16.0), 3.0, 1, &Palette::new());
        assert!(!removed.is_empty());
        assert_eq!(removed.len(), count(&w, EMPTY));
        assert!(removed.iter().all(|&(p, old)| old == 1 && w.get(p) == EMPTY));
        assert_eq!(w.get(v(16, 16, 16)), EMPTY);
        assert_eq!(w.get(v(16, 16, 20)), 1);
    }

    #[test]
    fn carve_respects_hardness() {
        let mut pal = Palette::new();
        pal.set(2, [0; 3], 3);
        pal.set(3, [0; 3], UNBREAKABLE);
        let mut w = World::new(v(1, 1, 1));
        w.set(v(4, 4, 4), 2);
        w.set(v(5, 4, 4), 3);
        let c = Vec3::new(5.0, 4.5, 4.5);
        assert!(w.carve_sphere(c, 3.0, 1, &pal).is_empty());
        assert_eq!(w.carve_sphere(c, 3.0, 3, &pal), vec![(v(4, 4, 4), 2)]);
        assert!(w.carve_sphere(c, 3.0, 255, &pal).is_empty());
        assert_eq!(w.get(v(5, 4, 4)), 3);
    }

    #[test]
    fn carve_at_world_edge_does_not_panic() {
        let mut w = filled(v(1, 1, 1), 1);
        assert!(!w.carve_sphere(Vec3::ZERO, 5.0, 1, &Palette::new()).is_empty());
        assert!(w.carve_sphere(Vec3::splat(-100.0), 5.0, 1, &Palette::new()).is_empty());
        assert!(w.carve_sphere(Vec3::splat(f32::NAN), 5.0, 1, &Palette::new()).is_empty());
    }

    #[test]
    fn carve_across_border_dirties_all_touched_chunks() {
        let mut w = filled(v(2, 1, 1), 1);
        w.carve_sphere(Vec3::new(32.0, 8.0, 8.0), 2.0, 1, &Palette::new());
        assert_eq!(dirty_set(&mut w), vec![v(0, 0, 0), v(1, 0, 0)]);
    }

    #[test]
    fn fill_sphere_only_fills_empty() {
        let mut w = World::new(v(1, 1, 1));
        w.set(v(8, 8, 8), 5);
        let n = w.fill_sphere(Vec3::splat(8.5), 2.0, 1);
        assert_eq!(w.get(v(8, 8, 8)), 5);
        assert!(n > 0);
        assert_eq!(n, count(&w, 1));
    }

    #[test]
    fn carve_box_inclusive() {
        let mut w = filled(v(1, 1, 1), 1);
        assert_eq!(w.carve_box(v(1, 1, 1), v(2, 2, 2), 1, &Palette::new()).len(), 8);
        assert_eq!(w.carve_box(v(-50, -50, -50), v(0, 0, 0), 1, &Palette::new()).len(), 1);
    }

    #[test]
    fn dig_returns_removed_voxel() {
        let mut pal = Palette::new();
        pal.set(3, [0; 3], UNBREAKABLE);
        let mut w = World::new(v(1, 1, 1));
        w.set(v(1, 1, 1), 1);
        w.set(v(2, 1, 1), 3);
        assert_eq!(w.dig(v(1, 1, 1), 1, &pal), Some(1));
        assert_eq!(w.dig(v(1, 1, 1), 1, &pal), None);
        assert_eq!(w.dig(v(2, 1, 1), 255, &pal), None);
        assert_eq!(w.dig(v(-1, 1, 1), 1, &pal), None);
    }

    #[test]
    fn straight_ram_box_removes_exactly_its_cubes() {
        let mut w = filled(v(1, 1, 1), 1);
        let hit = w.carve_oriented_box(Vec3::new(8.0, 8.0, 8.0), Vec3::new(2.0, 1.0, 3.0), 0.0, 1, &Palette::new());
        assert_eq!((hit.removed.len(), hit.blocked), (4 * 2 * 6, 0));
        assert_eq!(w.get(v(6, 7, 5)), EMPTY);
        assert_eq!(w.get(v(5, 7, 5)), 1);
        assert_eq!(w.get(v(6, 7, 11)), 1);
    }

    #[test]
    fn turned_ram_box_reaches_along_its_diagonal() {
        let mut w = filled(v(1, 1, 1), 1);
        let centre = Vec3::new(16.0, 8.0, 16.0);
        let half = Vec3::new(2.0, 1.0, 6.0);
        // Yaw 0: long along Z. A quarter turn: long along X.
        let turned = w.carve_oriented_box(centre, half, std::f32::consts::FRAC_PI_2, 1, &Palette::new());
        assert_eq!(turned.removed.len(), 4 * 2 * 12);
        assert_eq!(w.get(v(21, 8, 16)), EMPTY);
        assert_eq!(w.get(v(16, 8, 21)), 1);

        let mut w = filled(v(1, 1, 1), 1);
        let eighth = w.carve_oriented_box(centre, half, std::f32::consts::FRAC_PI_4, 1, &Palette::new());
        let volume = 4.0 * 2.0 * 12.0;
        assert!((eighth.removed.len() as f32 - volume).abs() < volume * 0.15, "{}", eighth.removed.len());
        // Yaw turns left: forward (-Z) swings towards -X, so the box lies along the (-1, -1) diagonal.
        assert_eq!(w.get(v(12, 8, 12)), EMPTY);
        assert_eq!(w.get(v(20, 8, 12)), 1);
    }

    #[test]
    fn ram_box_counts_what_it_cannot_break() {
        let mut pal = Palette::new();
        pal.set(2, [0; 3], UNBREAKABLE);
        let mut w = filled(v(1, 1, 1), 1);
        w.set(v(8, 8, 8), 2);
        w.set(v(9, 8, 8), 2);
        let hit = w.carve_oriented_box(Vec3::splat(8.5), Vec3::splat(2.0), 0.3, 1, &pal);
        assert_eq!(hit.blocked, 2);
        assert_eq!(w.get(v(8, 8, 8)), 2);
        assert!(!hit.removed.is_empty());
        // Nothing weak enough: everything is counted, nothing removed.
        let hit = w.carve_oriented_box(Vec3::splat(20.0), Vec3::splat(1.0), 0.0, 0, &pal);
        assert_eq!((hit.removed.len(), hit.blocked), (0, 8));
        // Outside the world, or nonsense input: nothing.
        let hit = w.carve_oriented_box(Vec3::splat(-50.0), Vec3::splat(2.0), 0.0, 1, &pal);
        assert_eq!((hit.removed.len(), hit.blocked), (0, 0));
        let hit = w.carve_oriented_box(Vec3::splat(f32::NAN), Vec3::splat(2.0), 0.0, 1, &pal);
        assert_eq!((hit.removed.len(), hit.blocked), (0, 0));
    }
}
