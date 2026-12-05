//! Voxel storage in 16x16x16 chunks, with tracking of which chunks need redrawing.

use std::collections::VecDeque;

use glam::IVec3;

pub type Voxel = u8;
pub const EMPTY: Voxel = 0;
/// Chunk edge length in voxels.
pub const CHUNK: i32 = 16;
const CHUNK_VOLUME: usize = (CHUNK * CHUNK * CHUNK) as usize;

pub struct World {
    size_chunks: IVec3,
    chunks: Vec<Vec<Voxel>>,
    dirty_flag: Vec<bool>,
    dirty_queue: VecDeque<usize>,
}

impl World {
    /// An empty world of the given size in chunks. Every chunk starts dirty.
    pub fn new(size_chunks: IVec3) -> Self {
        assert!(size_chunks.min_element() > 0, "world size must be positive");
        let n = (size_chunks.x * size_chunks.y * size_chunks.z) as usize;
        Self {
            size_chunks,
            chunks: vec![vec![EMPTY; CHUNK_VOLUME]; n],
            dirty_flag: vec![true; n],
            dirty_queue: (0..n).collect(),
        }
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
        let ci = self.chunk_index(p >> 4).unwrap();
        self.chunks[ci][Self::local_index(p)]
    }

    pub fn is_solid(&self, p: IVec3) -> bool {
        self.get(p) != EMPTY
    }

    /// Sets the voxel at `p`. Returns false (and changes nothing) outside the world.
    pub fn set(&mut self, p: IVec3, v: Voxel) -> bool {
        if !self.in_bounds(p) {
            return false;
        }
        let c = p >> 4;
        let ci = self.chunk_index(c).unwrap();
        let li = Self::local_index(p);
        if self.chunks[ci][li] == v {
            return true;
        }
        self.chunks[ci][li] = v;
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

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(w.size(), v(32, 16, 16));
        assert_eq!(w.get(v(-1, 0, 0)), EMPTY);
        assert_eq!(w.get(v(32, 0, 0)), EMPTY);
        assert_eq!(w.get(v(0, 16, 0)), EMPTY);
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
        w.set(v(15, 5, 5), 1);
        assert_eq!(dirty_set(&mut w), vec![v(0, 0, 0), v(1, 0, 0)]);
        w.set(v(16, 5, 5), 1);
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
}
