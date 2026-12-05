//! Finds parts of the world that an edit has cut loose from the ground.

use std::collections::HashSet;

use glam::IVec3;

use crate::palette::Palette;
use crate::world::{Voxel, World, EMPTY};

// Down comes last so a depth-first search tries it first and reaches the ground quickly.
const SIDES: [IVec3; 6] = [IVec3::Y, IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z, IVec3::NEG_Y];

/// Looks at the structures containing the `seeds` (typically the neighbours of cubes
/// that were just removed) and returns every connected part that is no longer held up.
///
/// A part is held up if it contains an anchor cube (see [`Palette::set_anchor`]) or
/// touches the bottom of the world. Parts of more than `limit` cubes are treated as
/// held up too: that bounds the work, and a mountain should not start rolling.
pub fn find_detached(world: &World, palette: &Palette, seeds: &[IVec3], limit: usize) -> Vec<Vec<IVec3>> {
    search(world, palette, seeds, limit).0
}

/// `find_detached`, also reporting how many cubes were looked at.
fn search(world: &World, palette: &Palette, seeds: &[IVec3], limit: usize) -> (Vec<Vec<IVec3>>, usize) {
    // Cubes already known to belong to a held-up structure, and to a loose part.
    let mut held: HashSet<IVec3> = HashSet::new();
    let mut loose: HashSet<IVec3> = HashSet::new();
    let mut parts = Vec::new();
    let mut visited = 0;
    for &seed in seeds {
        if !world.is_solid(seed) || held.contains(&seed) || loose.contains(&seed) {
            continue;
        }
        let mut part = vec![seed];
        let mut seen: HashSet<IVec3> = HashSet::from([seed]);
        let mut stack = vec![seed];
        let mut supported = false;
        while let Some(p) = stack.pop() {
            visited += 1;
            let voxel: Voxel = world.get(p);
            if palette.is_anchor(voxel) || p.y == 0 || part.len() > limit {
                supported = true;
                break;
            }
            for side in SIDES {
                let q = p + side;
                if held.contains(&q) {
                    supported = true;
                    break;
                }
                if world.get(q) != EMPTY && seen.insert(q) {
                    part.push(q);
                    stack.push(q);
                }
            }
            if supported {
                break;
            }
        }
        if supported {
            held.extend(part);
        } else {
            loose.extend(part.iter().copied());
            parts.push(part);
        }
    }
    (parts, visited)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GROUND: Voxel = 1;
    const WOOD: Voxel = 2;

    fn palette() -> Palette {
        let mut p = Palette::new();
        p.set_anchor(GROUND, true);
        p
    }

    /// Ground up to y = 3 (lifted off the world floor) and a 2x2 pillar on it from y = 4 to 19.
    fn pillar_world() -> World {
        let mut w = World::new(IVec3::new(1, 1, 1));
        for z in 0..32 {
            for x in 0..32 {
                for y in 1..4 {
                    w.set(IVec3::new(x, y, z), GROUND);
                }
            }
        }
        for y in 4..20 {
            for (x, z) in [(10, 10), (11, 10), (10, 11), (11, 11)] {
                w.set(IVec3::new(x, y, z), WOOD);
            }
        }
        w
    }

    fn neighbours_of(removed: &[(IVec3, Voxel)]) -> Vec<IVec3> {
        removed.iter().flat_map(|&(p, _)| SIDES.map(|s| p + s)).collect()
    }

    #[test]
    fn standing_pillar_is_supported() {
        let w = pillar_world();
        assert!(find_detached(&w, &palette(), &[IVec3::new(10, 19, 10)], 60_000).is_empty());
    }

    #[test]
    fn pillar_with_its_base_cut_detaches_in_one_part() {
        let mut w = pillar_world();
        let removed = w.carve_box(IVec3::new(10, 4, 10), IVec3::new(11, 5, 11), 1, &palette());
        let parts = find_detached(&w, &palette(), &neighbours_of(&removed), 60_000);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].len(), 4 * 14);
        assert!(parts[0].iter().all(|p| w.get(*p) == WOOD));
    }

    #[test]
    fn ground_never_detaches() {
        let mut w = pillar_world();
        // Undercut the ground itself: a floating slab of ground stays, because it is an anchor.
        let removed = w.carve_box(IVec3::new(0, 1, 0), IVec3::new(31, 1, 31), 1, &palette());
        assert!(find_detached(&w, &palette(), &neighbours_of(&removed), 60_000).is_empty());
    }

    #[test]
    fn the_world_floor_holds_things_up() {
        let mut w = World::new(IVec3::new(1, 1, 1));
        for y in 0..5 {
            w.set(IVec3::new(3, y, 3), WOOD);
        }
        assert!(find_detached(&w, &palette(), &[IVec3::new(3, 4, 3)], 60_000).is_empty());
        w.set(IVec3::new(3, 0, 3), EMPTY);
        assert_eq!(find_detached(&w, &palette(), &[IVec3::new(3, 4, 3)], 60_000).len(), 1);
    }

    #[test]
    fn a_part_over_the_limit_stays() {
        let mut w = pillar_world();
        w.carve_box(IVec3::new(10, 4, 10), IVec3::new(11, 5, 11), 1, &palette());
        assert!(find_detached(&w, &palette(), &[IVec3::new(10, 6, 10)], 20).is_empty());
    }

    #[test]
    fn many_seeds_in_one_structure_do_not_repeat_the_search() {
        let mut w = pillar_world();
        w.carve_box(IVec3::new(10, 4, 10), IVec3::new(11, 5, 11), 1, &palette());
        // Every cube of the loose part as a seed, several times over.
        let seeds: Vec<IVec3> = (0..10)
            .flat_map(|_| (6..20).flat_map(|y| [IVec3::new(10, y, 10), IVec3::new(11, y, 11)]))
            .collect();
        let (parts, visited) = search(&w, &palette(), &seeds, 60_000);
        assert_eq!(parts.len(), 1);
        assert_eq!(visited, 56);
        // The same for a part too big to fall: one search of `limit` cubes, not one per seed.
        let (parts, visited) = search(&w, &palette(), &seeds, 20);
        assert!(parts.is_empty());
        assert!(visited <= 21 + seeds.len(), "visited {visited}");
    }

    #[test]
    fn seeds_outside_or_empty_are_ignored() {
        let w = pillar_world();
        let seeds = [IVec3::new(-5, 0, 0), IVec3::new(5, 25, 5), IVec3::new(100, 100, 100)];
        assert!(find_detached(&w, &palette(), &seeds, 60_000).is_empty());
    }
}
