//! Voxel storage in 32x32x32 chunks, with tracking of which chunks need redrawing.

use std::collections::{HashSet, VecDeque};

use glam::{IVec3, Vec3};

use crate::palette::Palette;

pub type Voxel = u8;
pub const EMPTY: Voxel = 0;
/// Chunk edge length in voxels.
pub const CHUNK: i32 = 1 << CHUNK_SHIFT;
const CHUNK_SHIFT: i32 = 5;
#[cfg(test)]
const CHUNK_VOLUME: usize = (CHUNK * CHUNK * CHUNK) as usize;
/// Occupancy words in a chunk: one per (y, z), bits over x. The mesher reads these
/// instead of the voxel bytes.
pub(crate) const ROW_COUNT: usize = (CHUNK * CHUNK) as usize;
/// Voxels in one horizontal slice of a chunk.
const SLICE: usize = (CHUNK * CHUNK) as usize;
/// Chunks along an edge of an index page. Empty pages stay unallocated, so a tall
/// world of air does not pay for a pointer per chunk.
const PAGE_SHIFT: i32 = 2;
const PAGE: i32 = 1 << PAGE_SHIFT;
const PAGE_VOLUME: usize = (PAGE * PAGE * PAGE) as usize;

/// What a ram hit: see [`World::carve_oriented_box`].
#[derive(Default, Debug)]
pub struct RamResult {
    /// Cubes knocked out, with what they were.
    pub removed: Vec<(IVec3, Voxel)>,
    /// Cubes in the way that were too hard to break.
    pub blocked: usize,
}

/// Bricks are 8x8x8 voxels, 4x4x4 of them to a chunk.
const BRICK_SHIFT: i32 = 3;
const BRICK: i32 = 1 << BRICK_SHIFT;

/// One chunk's voxels, with coarse summaries of where its solid voxels are, kept up
/// to date by every edit, so that searches can skip empty space without reading it.
///
/// Only the horizontal slices that hold a solid voxel are stored. A thin crust — the
/// usual shape of open ground — keeps a handful of slices instead of the full 32.
struct Chunk {
    slices: [Option<Box<[Voxel; SLICE]>>; CHUNK as usize],
    /// Bit `x` of `rows[z + CHUNK * y]` is set when voxel (x, y, z) is solid.
    rows: [u32; ROW_COUNT],
    /// Bit `bx + 4 * (bz + 4 * by)` is set when that 8x8x8 brick has a solid voxel.
    bricks: u64,
    /// Queued in [`World::dirty_queue`]. Empty chunks use [`World::dirty_empty`] instead.
    dirty: bool,
}

impl Chunk {
    fn new() -> Box<Self> {
        Box::new(Chunk {
            slices: std::array::from_fn(|_| None),
            rows: [0; ROW_COUNT],
            bricks: 0,
            dirty: false,
        })
    }

    fn voxel(&self, l: IVec3) -> Voxel {
        match &self.slices[l.y as usize] {
            Some(slice) => slice[(l.x + CHUNK * l.z) as usize],
            None => EMPTY,
        }
    }

    /// Writes `v` at local `l`. The occupancy rows must already describe the new state,
    /// so an emptied slice can be dropped.
    fn put(&mut self, l: IVec3, v: Voxel) {
        let yi = l.y as usize;
        let i = (l.x + CHUNK * l.z) as usize;
        if v == EMPTY {
            if let Some(slice) = &mut self.slices[yi] {
                slice[i] = EMPTY;
            }
            let base = (CHUNK * l.y) as usize;
            if self.rows[base..base + CHUNK as usize].iter().all(|&r| r == 0) {
                self.slices[yi] = None;
            }
        } else {
            let slice = self.slices[yi].get_or_insert_with(|| Box::new([EMPTY; SLICE]));
            slice[i] = v;
        }
    }

    fn brick_bit(l: IVec3) -> u64 {
        let b = l >> BRICK_SHIFT;
        1u64 << (b.x + 4 * (b.z + 4 * b.y))
    }

    /// Records that local voxel `l` became solid (`solid`) or empty.
    fn note(&mut self, l: IVec3, solid: bool) {
        let row = (l.z + CHUNK * l.y) as usize;
        if solid {
            self.rows[row] |= 1 << l.x;
            self.bricks |= Self::brick_bit(l);
            return;
        }
        self.rows[row] &= !(1u32 << l.x);
        // The brick stays marked while any of its rows still has a solid voxel in it.
        let b = l & !(BRICK - 1);
        let mask = 0xFFu32 << b.x;
        for y in b.y..b.y + BRICK {
            let base = (CHUNK * y) as usize;
            for z in b.z..b.z + BRICK {
                if self.rows[base + z as usize] & mask != 0 {
                    return;
                }
            }
        }
        self.bricks &= !Self::brick_bit(l);
    }
}

/// Bits `from..to` of a row mask (`0 <= from <= to <= 32`).
#[inline]
fn span_mask(from: i32, to: i32) -> u32 {
    let upper = if to >= 32 { u32::MAX } else { (1u32 << to) - 1 };
    upper & !((1u32 << from) - 1)
}

/// One page of the chunk index. Absent pages are regions that have never held a voxel.
struct Page {
    chunks: [Option<Box<Chunk>>; PAGE_VOLUME],
}

pub struct World {
    size_chunks: IVec3,
    /// Size in voxels.
    size: IVec3,
    /// Pages along each axis.
    pages_size: IVec3,
    pages: Vec<Option<Box<Page>>>,
    dirty_queue: VecDeque<IVec3>,
    /// Dirty chunks that have no storage (an edit next door, or a chunk just emptied).
    dirty_empty: HashSet<IVec3>,
    solid_count: usize,
    /// Tells this world apart from every other one made in this process.
    id: u64,
    /// Voxels changed so far.
    edits: u64,
}

impl World {
    /// An empty world of the given size in chunks. Nothing is dirty until a voxel changes:
    /// an empty chunk has nothing to draw, and a large world must not queue every slot.
    pub fn new(size_chunks: IVec3) -> Self {
        assert!(size_chunks.min_element() > 0, "world size must be positive");
        let pages_size = IVec3::new(
            (size_chunks.x + PAGE - 1) >> PAGE_SHIFT,
            (size_chunks.y + PAGE - 1) >> PAGE_SHIFT,
            (size_chunks.z + PAGE - 1) >> PAGE_SHIFT,
        );
        let n = (pages_size.x * pages_size.y * pages_size.z) as usize;
        let mut pages = Vec::with_capacity(n);
        pages.resize_with(n, || None);
        Self {
            size_chunks,
            size: size_chunks * CHUNK,
            pages_size,
            pages,
            dirty_queue: VecDeque::new(),
            dirty_empty: HashSet::new(),
            solid_count: 0,
            id: {
                static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
            edits: 0,
        }
    }

    /// Changes whenever any voxel changes (and differs between worlds): while it stays
    /// the same, anything worked out from the voxels alone still holds.
    pub fn edit_stamp(&self) -> (u64, u64) {
        (self.id, self.edits)
    }

    pub fn solid_count(&self) -> usize {
        self.solid_count
    }

    /// True when the chunk holds no solid voxel (or lies outside the world).
    pub fn chunk_is_empty(&self, c: IVec3) -> bool {
        self.chunk(c).is_none()
    }

    /// Occupancy rows of a chunk: `rows[z + CHUNK * y]` has bit `x` set when that voxel
    /// is solid. `None` when the chunk is empty or out of range.
    pub(crate) fn chunk_occupancy(&self, c: IVec3) -> Option<&[u32; ROW_COUNT]> {
        self.chunk(c).map(|chunk| &chunk.rows)
    }

    /// One horizontal slice of a chunk, indexed `x + CHUNK * z`. `None` when that slice
    /// (or the chunk, or the coordinate) is empty.
    pub(crate) fn chunk_slice(&self, c: IVec3, local_y: i32) -> Option<&[Voxel; SLICE]> {
        let chunk = self.chunk(c)?;
        match chunk.slices.get(local_y as usize) {
            Some(Some(slice)) => Some(slice.as_ref()),
            _ => None,
        }
    }

    /// Bytes of the chunk index and the voxels it actually stores. Empty air is not counted
    /// beyond the page table, which stays a pointer per page rather than per chunk.
    pub fn stored_bytes(&self) -> usize {
        let mut n = self.pages.capacity() * std::mem::size_of::<Option<Box<Page>>>();
        for page in self.pages.iter().flatten() {
            n += std::mem::size_of::<Page>();
            for chunk in page.chunks.iter().flatten() {
                n += std::mem::size_of::<Chunk>();
                n += chunk.slices.iter().flatten().count() * SLICE;
            }
        }
        n
    }

    /// Number of allocated (non-empty) 32x32x32 chunks.
    pub fn allocated_chunks(&self) -> usize {
        self.pages.iter().flatten().map(|p| p.chunks.iter().filter(|c| c.is_some()).count()).sum()
    }

    /// Size in voxels.
    pub fn size(&self) -> IVec3 {
        self.size
    }

    pub fn size_chunks(&self) -> IVec3 {
        self.size_chunks
    }

    #[inline]
    pub fn in_bounds(&self, p: IVec3) -> bool {
        // Negative coordinates wrap to huge unsigned ones.
        (p.x as u32) < self.size.x as u32 && (p.y as u32) < self.size.y as u32 && (p.z as u32) < self.size.z as u32
    }

    fn in_chunk_bounds(&self, c: IVec3) -> bool {
        c.cmpge(IVec3::ZERO).all() && c.cmplt(self.size_chunks).all()
    }

    fn page_index(&self, p: IVec3) -> Option<usize> {
        if p.cmpge(IVec3::ZERO).all() && p.cmplt(self.pages_size).all() {
            Some((p.x + self.pages_size.x * (p.z + self.pages_size.z * p.y)) as usize)
        } else {
            None
        }
    }

    fn local_in_page(c: IVec3) -> usize {
        let l = c & (PAGE - 1);
        (l.x + PAGE * (l.z + PAGE * l.y)) as usize
    }

    fn chunk(&self, c: IVec3) -> Option<&Chunk> {
        if !self.in_chunk_bounds(c) {
            return None;
        }
        let pi = self.page_index(c >> PAGE_SHIFT)?;
        self.pages[pi].as_ref()?.chunks[Self::local_in_page(c)].as_deref()
    }

    /// The chunk at `c`, allocating its page and its storage when they are missing.
    fn ensure_chunk(&mut self, c: IVec3) -> &mut Chunk {
        let pi = self.page_index(c >> PAGE_SHIFT).expect("chunk is inside the world");
        if self.pages[pi].is_none() {
            self.pages[pi] = Some(Box::new(Page { chunks: std::array::from_fn(|_| None) }));
        }
        let li = Self::local_in_page(c);
        let slot = &mut self.pages[pi].as_mut().unwrap().chunks[li];
        if slot.is_none() {
            *slot = Some(Chunk::new());
        }
        slot.as_mut().unwrap()
    }

    fn chunk_mut_existing(&mut self, c: IVec3) -> Option<&mut Chunk> {
        if !self.in_chunk_bounds(c) {
            return None;
        }
        let pi = self.page_index(c >> PAGE_SHIFT)?;
        self.pages[pi].as_mut()?.chunks[Self::local_in_page(c)].as_mut().map(|c| c.as_mut())
    }

    /// Drops a chunk that no longer holds a solid voxel. A dirty one stays queued.
    fn drop_chunk(&mut self, c: IVec3) {
        let Some(pi) = self.page_index(c >> PAGE_SHIFT) else { return };
        let Some(page) = self.pages[pi].as_mut() else { return };
        let li = Self::local_in_page(c);
        let Some(chunk) = page.chunks[li].as_ref() else { return };
        if chunk.bricks != 0 {
            return;
        }
        let dirty = chunk.dirty;
        page.chunks[li] = None;
        if dirty {
            self.dirty_empty.insert(c);
        }
        if page.chunks.iter().all(|slot| slot.is_none()) {
            self.pages[pi] = None;
        }
    }

    /// The voxel at `p`; `EMPTY` outside the world.
    #[inline]
    pub fn get(&self, p: IVec3) -> Voxel {
        if !self.in_bounds(p) {
            return EMPTY;
        }
        match self.chunk(p >> CHUNK_SHIFT) {
            Some(chunk) => chunk.voxel(p & (CHUNK - 1)),
            None => EMPTY,
        }
    }

    #[inline]
    pub fn is_solid(&self, p: IVec3) -> bool {
        if !self.in_bounds(p) {
            return false;
        }
        let Some(chunk) = self.chunk(p >> CHUNK_SHIFT) else { return false };
        let l = p & (CHUNK - 1);
        chunk.rows[(l.z + CHUNK * l.y) as usize] & (1 << l.x) != 0
    }

    /// Whether the 8x8x8 brick `b` (in brick units: voxel coordinate >> 3) holds no
    /// solid voxel. Bricks outside the world are empty.
    #[inline]
    pub fn brick_is_empty(&self, b: IVec3) -> bool {
        let p = b << BRICK_SHIFT;
        if !self.in_bounds(p) {
            return true;
        }
        match self.chunk(p >> CHUNK_SHIFT) {
            Some(chunk) => chunk.bricks & Chunk::brick_bit(p & (CHUNK - 1)) == 0,
            None => true,
        }
    }

    /// Whether any voxel of row (`y`, `z`) with `x0 <= x < x1` is solid.
    pub fn row_has_solid(&self, y: i32, z: i32, x0: i32, x1: i32) -> bool {
        if (y as u32) >= self.size.y as u32 || (z as u32) >= self.size.z as u32 {
            return false;
        }
        let (x0, x1) = (x0.max(0), x1.min(self.size.x));
        let row = ((z & (CHUNK - 1)) + CHUNK * (y & (CHUNK - 1))) as usize;
        let mut x = x0;
        while x < x1 {
            let cx = x >> CHUNK_SHIFT;
            let end = ((cx + 1) << CHUNK_SHIFT).min(x1);
            if let Some(chunk) = self.chunk(IVec3::new(cx, y >> CHUNK_SHIFT, z >> CHUNK_SHIFT)) {
                if chunk.rows[row] & span_mask(x & (CHUNK - 1), end - (cx << CHUNK_SHIFT)) != 0 {
                    return true;
                }
            }
            x = end;
        }
        false
    }

    /// Whether any voxel in the box from `min` to `max` (both included) is solid.
    pub fn any_solid_in(&self, min: IVec3, max: IVec3) -> bool {
        let min = min.max(IVec3::ZERO);
        let max = max.min(self.size - IVec3::ONE);
        if min.cmpgt(max).any() {
            return false;
        }
        // Brick by brick, looking at the rows only inside bricks that have something.
        for by in min.y >> BRICK_SHIFT..=max.y >> BRICK_SHIFT {
            for bz in min.z >> BRICK_SHIFT..=max.z >> BRICK_SHIFT {
                for bx in min.x >> BRICK_SHIFT..=max.x >> BRICK_SHIFT {
                    let b = IVec3::new(bx, by, bz);
                    if self.brick_is_empty(b) {
                        continue;
                    }
                    let lo = (b << BRICK_SHIFT).max(min);
                    let hi = ((b + 1) << BRICK_SHIFT).min(max + 1);
                    for y in lo.y..hi.y {
                        for z in lo.z..hi.z {
                            if self.row_has_solid(y, z, lo.x, hi.x) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    /// Sets the voxel at `p`. Returns false (and changes nothing) outside the world.
    pub fn set(&mut self, p: IVec3, v: Voxel) -> bool {
        if !self.in_bounds(p) {
            return false;
        }
        let c = p >> CHUNK_SHIFT;
        let l = p & (CHUNK - 1);
        if v == EMPTY && self.chunk(c).is_none() {
            return true;
        }
        // A neighbour edit may already have queued this chunk before it held a voxel.
        let transfer = self.dirty_empty.remove(&c);
        let old = {
            let chunk = self.ensure_chunk(c);
            if transfer {
                chunk.dirty = true;
            }
            chunk.voxel(l)
        };
        if old == v {
            return true;
        }
        self.edits += 1;
        if old == EMPTY {
            self.solid_count += 1;
        } else if v == EMPTY {
            self.solid_count -= 1;
        }
        let empty = {
            let chunk = self.ensure_chunk(c);
            if old == EMPTY {
                chunk.note(l, true);
            } else if v == EMPTY {
                chunk.note(l, false);
            }
            chunk.put(l, v);
            chunk.bricks == 0
        };
        if empty {
            self.drop_chunk(c);
        }
        self.mark_dirty(c);
        // A voxel on a chunk face (or edge, or corner) changes what the
        // neighbouring chunks must draw there, including corner darkening.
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
        if !self.in_chunk_bounds(c) {
            return;
        }
        if let Some(chunk) = self.chunk_mut_existing(c) {
            if !chunk.dirty {
                chunk.dirty = true;
                self.dirty_queue.push_back(c);
            }
        } else if self.dirty_empty.insert(c) {
            self.dirty_queue.push_back(c);
        }
    }

    /// Hands out up to `max` chunks that need redrawing, oldest first.
    pub fn take_dirty(&mut self, max: usize) -> Vec<IVec3> {
        let n = max.min(self.dirty_queue.len());
        let mut taken = Vec::with_capacity(n);
        for _ in 0..n {
            let c = self.dirty_queue.pop_front().expect("dirty queue length was checked");
            if let Some(chunk) = self.chunk_mut_existing(c) {
                chunk.dirty = false;
            } else {
                self.dirty_empty.remove(&c);
            }
            taken.push(c);
        }
        taken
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
        if lo.cmpge(hi).any() {
            return result;
        }
        // Only solid voxels can be removed or blocked, so this reads just the rows'
        // solid bits, and only over the stretch of each row that can be inside the box.
        // Every solid candidate still gets the exact per-cube test below. Visiting y, z,
        // then x keeps the order of `removed` what a plain triple loop would give.
        for y in lo.y..hi.y {
            let dy = y as f32 + 0.5 - centre.y;
            if dy.abs() > half.y {
                continue;
            }
            for z in lo.z..hi.z {
                let dz = z as f32 + 0.5 - centre.z;
                // local.x = cos * dx - sin * dz, local.z = sin * dx + cos * dz.
                let (from_x, to_x) = row_reach(cos, -sin * dz, half.x);
                let (from_z, to_z) = row_reach(sin, cos * dz, half.z);
                let (from, to) = (from_x.max(from_z) + centre.x, to_x.min(to_z) + centre.x);
                // Two cubes of slack either side for rounding: the exact test decides.
                let x0 = ((from - 0.5).floor() - 2.0).clamp(lo.x as f32, hi.x as f32) as i32;
                let x1 = ((to - 0.5).ceil() + 3.0).clamp(lo.x as f32, hi.x as f32) as i32;
                let (cy, cz) = (y >> CHUNK_SHIFT, z >> CHUNK_SHIFT);
                let row = ((z & (CHUNK - 1)) + CHUNK * (y & (CHUNK - 1))) as usize;
                let mut x = x0;
                while x < x1 {
                    let cx = x >> CHUNK_SHIFT;
                    let base = cx << CHUNK_SHIFT;
                    let end = (base + CHUNK).min(x1);
                    if let Some(chunk) = self.chunk(IVec3::new(cx, cy, cz)) {
                        let mut bits = chunk.rows[row] & span_mask(x - base, end - base);
                        while bits != 0 {
                            let lx = bits.trailing_zeros() as i32;
                            bits &= bits - 1;
                            let p = IVec3::new(base + lx, y, z);
                            let dx = p.x as f32 + 0.5 - centre.x;
                            // The cube's centre in the box's own axes.
                            let local_x = cos * dx - sin * dz;
                            let local_z = sin * dx + cos * dz;
                            if local_x.abs() > half.x || local_z.abs() > half.z {
                                continue;
                            }
                            let voxel = chunk.voxel(IVec3::new(lx, y & (CHUNK - 1), z & (CHUNK - 1)));
                            if palette.breakable(voxel, power) {
                                result.removed.push((p, voxel));
                            } else {
                                result.blocked += 1;
                            }
                        }
                    }
                    x = end;
                }
            }
        }
        // Removing a cube changes nothing about whether another one is inside or breakable,
        // so they can all go once the box has been searched.
        for &(p, _) in &result.removed {
            self.set(p, EMPTY);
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

/// Where along a row `a * dx + b` stays within `-half..=half`, as a range of `dx`.
/// Unbounded when `a` is too small for the division to be trusted: the caller only uses
/// this to narrow a row down, with slack, before its exact per-cube test.
fn row_reach(a: f32, b: f32, half: f32) -> (f32, f32) {
    if a.abs() < 0.01 {
        return (f32::NEG_INFINITY, f32::INFINITY);
    }
    let (p, q) = ((-half - b) / a, (half - b) / a);
    (p.min(q), p.max(q))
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
    fn new_world_starts_clean() {
        let w = World::new(v(512, 32, 512));
        assert_eq!(w.dirty_count(), 0);
        assert_eq!(w.allocated_chunks(), 0);
        // A pointer per page, not per chunk: the full slot array would be tens of megabytes.
        assert!(w.stored_bytes() < 8 * 1024 * 1024, "{}", w.stored_bytes());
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
        w.set(v(5, 5, 5), 1);
        w.set(v(37, 5, 5), 1);
        w.set(v(69, 5, 5), 1);
        assert_eq!(w.take_dirty(2).len(), 2);
        assert_eq!(w.dirty_count(), 1);
    }

    #[test]
    fn a_thin_crust_skips_the_empty_slices() {
        let mut w = World::new(v(1, 1, 1));
        for z in 0..CHUNK {
            for x in 0..CHUNK {
                for y in 0..8 {
                    w.set(v(x, y, z), 1);
                }
            }
        }
        // Eight stored slices, not a dense 32³, plus the page and the row mask.
        let dense = CHUNK_VOLUME + 64 * 1024;
        assert!(w.stored_bytes() < dense / 2, "{}", w.stored_bytes());
        assert_eq!(w.allocated_chunks(), 1);
    }

    #[test]
    fn clearing_the_last_voxel_frees_the_chunk() {
        let mut w = World::new(v(1, 1, 1));
        w.set(v(1, 1, 1), 3);
        assert_eq!(w.allocated_chunks(), 1);
        w.set(v(1, 1, 1), EMPTY);
        assert_eq!(w.allocated_chunks(), 0);
        assert_eq!(w.get(v(1, 1, 1)), EMPTY);
        assert!(!w.is_solid(v(1, 1, 1)));
        // The emptied chunk still needs a redraw, then it is gone from the queue too.
        assert_eq!(w.take_dirty(10), vec![v(0, 0, 0)]);
        assert_eq!(w.dirty_count(), 0);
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

    /// Tiny repeatable random numbers for the randomised tests.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        fn below(&mut self, n: u32) -> i32 {
            (self.next() % n) as i32
        }

        fn unit(&mut self) -> f32 {
            self.next() as f32 / (1u64 << 31) as f32
        }
    }

    /// A world with patches of every density, from solid ground to clear air, in a mix
    /// of soft, hard and unbreakable cubes.
    fn random_world(rng: &mut Lcg) -> World {
        let mut w = World::new(v(3, 2, 3));
        let s = w.size();
        for y in 0..s.y {
            for z in 0..s.z {
                for x in 0..s.x {
                    let patch = ((x / 11) * 7 + (y / 9) * 3 + (z / 13) * 5) % 6;
                    let keep = match patch {
                        0 => 0,
                        1 => 2,
                        2 => 20,
                        3 => 60,
                        4 => 97,
                        _ => 100,
                    };
                    if rng.below(100) < keep {
                        w.set(v(x, y, z), 1 + rng.below(4) as Voxel);
                    }
                }
            }
        }
        // Chunks that hold something but are empty again, as after mowing.
        for z in 64..96 {
            for x in 0..32 {
                w.set(v(x, 40, z), 1);
                w.set(v(x, 40, z), EMPTY);
            }
        }
        w
    }

    fn ram_palette() -> Palette {
        let mut pal = Palette::new();
        pal.set(1, [0; 3], 1);
        pal.set(2, [0; 3], 2);
        pal.set(3, [0; 3], 5);
        pal.set(4, [0; 3], UNBREAKABLE);
        pal
    }

    /// `carve_oriented_box` the plain way: every cube of the surrounding upright box,
    /// one at a time.
    fn reference_carve(w: &mut World, centre: Vec3, half: Vec3, yaw: f32, power: u8, palette: &Palette) -> RamResult {
        let mut result = RamResult::default();
        if !centre.is_finite() || !half.is_finite() || !yaw.is_finite() {
            return result;
        }
        let (sin, cos) = yaw.sin_cos();
        let reach = Vec3::new(
            cos.abs() * half.x + sin.abs() * half.z,
            half.y,
            sin.abs() * half.x + cos.abs() * half.z,
        );
        let lo = (centre - reach).floor().as_ivec3().max(IVec3::ZERO);
        let hi = (centre + reach).ceil().as_ivec3().min(w.size());
        for y in lo.y..hi.y {
            for z in lo.z..hi.z {
                for x in lo.x..hi.x {
                    let p = IVec3::new(x, y, z);
                    let d = p.as_vec3() + 0.5 - centre;
                    let local = Vec3::new(cos * d.x - sin * d.z, d.y, sin * d.x + cos * d.z);
                    if local.abs().cmpgt(half).any() {
                        continue;
                    }
                    let voxel = w.get(p);
                    if voxel == EMPTY {
                        continue;
                    }
                    if palette.breakable(voxel, power) {
                        w.set(p, EMPTY);
                        result.removed.push((p, voxel));
                    } else {
                        result.blocked += 1;
                    }
                }
            }
        }
        result
    }

    fn same_voxels(a: &World, b: &World) -> bool {
        let s = a.size();
        (0..s.y).all(|y| (0..s.z).all(|z| (0..s.x).all(|x| a.get(v(x, y, z)) == b.get(v(x, y, z)))))
    }

    #[test]
    fn oriented_box_carve_matches_the_plain_search() {
        let mut rng = Lcg(7);
        let pal = ram_palette();
        let mut fast = random_world(&mut rng);
        let mut slow = random_world(&mut Lcg(7));
        assert!(same_voxels(&fast, &slow));
        fast.take_dirty(usize::MAX);
        slow.take_dirty(usize::MAX);
        let size = fast.size().as_vec3();
        let (mut removed, mut blocked) = (0, 0);
        let turns = [0.0, std::f32::consts::FRAC_PI_2, std::f32::consts::PI, -std::f32::consts::FRAC_PI_4, 1e-4];
        for round in 0..160 {
            // Centres in and around the world, so boxes straddle chunk and world borders.
            let centre = Vec3::new(
                rng.unit() * (size.x + 40.0) - 20.0,
                rng.unit() * (size.y + 30.0) - 15.0,
                rng.unit() * (size.z + 40.0) - 20.0,
            );
            let half = Vec3::new(0.3 + rng.unit() * 30.0, 0.3 + rng.unit() * 20.0, 0.3 + rng.unit() * 40.0);
            let yaw = if round % 3 == 0 { turns[round / 3 % turns.len()] } else { rng.unit() * 12.0 - 6.0 };
            let power = rng.below(7) as u8;
            let a = fast.carve_oriented_box(centre, half, yaw, power, &pal);
            let b = reference_carve(&mut slow, centre, half, yaw, power, &pal);
            assert_eq!(a.removed, b.removed, "round {round}: {centre} {half} {yaw}");
            assert_eq!(a.blocked, b.blocked, "round {round}");
            removed += a.removed.len();
            blocked += a.blocked;
            assert_eq!(fast.solid_count(), slow.solid_count());
            assert_eq!(fast.take_dirty(usize::MAX), slow.take_dirty(usize::MAX), "round {round}");
        }
        assert!(same_voxels(&fast, &slow));
        assert!(removed > 10_000 && blocked > 10_000, "{removed} {blocked}");
    }

    #[test]
    fn solid_summaries_agree_with_the_voxels() {
        let mut rng = Lcg(11);
        let mut w = random_world(&mut rng);
        // Clear and refill bits of it, so summaries have to be taken back as well as set.
        for _ in 0..40 {
            let c = Vec3::new(rng.unit() * 96.0, rng.unit() * 64.0, rng.unit() * 96.0);
            if rng.below(2) == 0 {
                w.carve_box(c.as_ivec3() - 6, c.as_ivec3() + 6, 255, &Palette::new());
            } else {
                w.fill_sphere(c, 4.0, 2);
            }
        }
        let s = w.size();
        for by in -1..=s.y / 8 {
            for bz in -1..=s.z / 8 {
                for bx in -1..=s.x / 8 {
                    let b = v(bx, by, bz);
                    let lo = b * 8;
                    let expect = !(0..8).any(|y| (0..8).any(|z| (0..8).any(|x| w.is_solid(lo + v(x, y, z)))));
                    assert_eq!(w.brick_is_empty(b), expect, "brick {b}");
                }
            }
        }
        for _ in 0..3000 {
            let a = v(rng.below(110) - 7, rng.below(78) - 7, rng.below(110) - 7);
            let b = a + v(rng.below(20), rng.below(12), rng.below(20));
            let any = (a.y..=b.y).any(|y| (a.z..=b.z).any(|z| (a.x..=b.x).any(|x| w.is_solid(v(x, y, z)))));
            assert_eq!(w.any_solid_in(a, b), any, "{a} {b}");
            let row = (a.x..b.x).any(|x| w.is_solid(v(x, a.y, a.z)));
            assert_eq!(w.row_has_solid(a.y, a.z, a.x, b.x), row, "{a} {b}");
        }
    }

    #[test]
    fn edit_stamp_changes_with_every_change_and_only_then() {
        let mut w = World::new(v(1, 1, 1));
        let start = w.edit_stamp();
        w.set(v(1, 1, 1), EMPTY);
        w.set(v(-1, 1, 1), 3);
        assert_eq!(w.edit_stamp(), start);
        w.set(v(1, 1, 1), 3);
        let after = w.edit_stamp();
        assert_ne!(after, start);
        w.set(v(1, 1, 1), 3);
        assert_eq!(w.edit_stamp(), after);
        w.set(v(1, 1, 1), 4);
        assert_ne!(w.edit_stamp(), after);
        assert_ne!(World::new(v(1, 1, 1)).edit_stamp(), World::new(v(1, 1, 1)).edit_stamp());
    }
}
