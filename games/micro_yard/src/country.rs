//! Land generated past the authored countryside.
//!
//! The worked farm and the hills and woods already on the map stay where they
//! are. On every side of that square, the same materials continue: rolling
//! ground, a two-track lane, wheat, birch and pine, and a half-timbered house
//! where the slope can hold one. A cell's contents come from its coordinates,
//! so the country is the same every time the yard is built.

/// The authored countryside, in voxels. Hills, woods and the farm live here.
pub const AUTHORED: i32 = 7168;
/// Generated country on each side. A whole number of chunks, and of [`CELL`].
pub const BAND: i32 = 512;
/// One generated plot. The band is exactly one plot deep.
pub const CELL: i32 = 512;

const CELL_N: i32 = AUTHORED / CELL;
/// Half-timbered house footprint. Matches `build_farmhouse`.
pub const HOUSE_W: i32 = 170;
pub const HOUSE_D: i32 = 140;

/// How far the ring lane sits in from the outer edge of the band.
const ROAD_INSET: f32 = 110.0;
const ROAD_AMP: f32 = 12.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Forest,
    Wheat,
    Farm,
    Pasture,
}

#[derive(Clone, Copy)]
struct Track {
    along_z: bool,
    base: f32,
    amp: f32,
    freq: f32,
    phase: f32,
    t0: i32,
    t1: i32,
}

pub struct Field {
    pub x0: i32,
    pub x1: i32,
    pub z0: i32,
    pub z1: i32,
}

pub struct Tree {
    pub x: i32,
    pub z: i32,
    pub pine: bool,
}

/// A rail fence. `along_z` means the posts share `fixed` as their x.
pub struct Fence {
    pub along_z: bool,
    pub fixed: i32,
    pub from: i32,
    pub to: i32,
}

/// Same mixer the yard uses for grass, ruts and trees.
fn hsh(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut n = (x.wrapping_mul(374761393) as u32)
        ^ (y.wrapping_mul(668265263) as u32)
        ^ (z.wrapping_mul(2147483647) as u32)
        ^ seed.wrapping_mul(1274126177);
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    ((n ^ (n >> 16)) & 0x00ff_ffff) as f32 / 16_777_216.0
}

fn tracks() -> [Track; 4] {
    let west = -BAND as f32 + ROAD_INSET;
    let east = AUTHORED as f32 + BAND as f32 - ROAD_INSET;
    let t0 = -BAND + 40;
    let t1 = AUTHORED + BAND - 40;
    [
        Track {
            along_z: true,
            base: west,
            amp: ROAD_AMP,
            freq: 0.0052,
            phase: 0.4,
            t0,
            t1,
        },
        Track {
            along_z: true,
            base: east,
            amp: ROAD_AMP,
            freq: 0.0046,
            phase: 1.3,
            t0,
            t1,
        },
        Track {
            along_z: false,
            base: west,
            amp: ROAD_AMP,
            freq: 0.0048,
            phase: 0.2,
            t0,
            t1,
        },
        Track {
            along_z: false,
            base: east,
            amp: ROAD_AMP,
            freq: 0.0056,
            phase: 0.9,
            t0,
            t1,
        },
    ]
}

pub fn in_authored(cx: i32, cz: i32) -> bool {
    (0..AUTHORED).contains(&cx) && (0..AUTHORED).contains(&cz)
}

/// Voxels from `(cx, cz)` to the authored square. Zero inside it.
pub fn past_authored(v: i32) -> i32 {
    if v < 0 {
        -v
    } else if v >= AUTHORED {
        v - (AUTHORED - 1)
    } else {
        0
    }
}

fn country(world: i32) -> i32 {
    world - BAND
}

fn world_of(country: i32) -> i32 {
    country + BAND
}

fn cell_of(v: i32) -> i32 {
    v.div_euclid(CELL)
}

fn band_cell(cx: i32, cz: i32) -> bool {
    let inside = (0..CELL_N).contains(&cx) && (0..CELL_N).contains(&cz);
    !inside && (-1..=CELL_N).contains(&cx) && (-1..=CELL_N).contains(&cz)
}

pub fn kind(cell_x: i32, cell_z: i32) -> Kind {
    let h = hsh(cell_x, 0, cell_z, 7101);
    if h < 0.36 {
        Kind::Forest
    } else if h < 0.52 {
        Kind::Wheat
    } else if h < 0.68 {
        Kind::Farm
    } else {
        Kind::Pasture
    }
}

fn each_band_cell(mut f: impl FnMut(i32, i32, Kind)) {
    for cz in -1..=CELL_N {
        for cx in -1..=CELL_N {
            if band_cell(cx, cz) {
                f(cx, cz, kind(cx, cz));
            }
        }
    }
}

/// Signed distance to the ring lane, whether this cell is a rut, and whether
/// it is the grassy strip between the ruts. Same widths as the farm lanes.
pub fn road(cx: i32, cz: i32) -> (f32, bool, bool) {
    let wob = (hsh(cx / 6, 0, cz / 6, 81) - 0.5) * 8.0;
    let mut cross = 10_000.0f32;
    let mut best = f32::MAX;
    let mut rut_cross = 10_000.0f32;
    let mut best_rut = f32::MAX;
    let mut rut = false;
    let mut center = false;
    for t in tracks() {
        let (along, perp) = if t.along_z {
            (cz, cx as f32)
        } else {
            (cx, cz as f32)
        };
        if along <= t.t0 || along >= t.t1 {
            continue;
        }
        let signed = perp - (t.base + t.amp * (along as f32 * t.freq + t.phase).sin());
        let abs = signed.abs();
        let this_rut =
            (signed + 48.0).abs() + wob * 0.45 < 16.0 || (signed - 48.0).abs() + wob * 0.45 < 16.0;
        if this_rut && abs < best_rut {
            best_rut = abs;
            rut_cross = signed;
            rut = true;
        }
        if abs < 34.0 {
            center = true;
        }
        if abs < best {
            best = abs;
            cross = signed;
        }
    }
    if rut {
        cross = rut_cross;
    }
    (cross, rut, center)
}

fn clear_ground(cx: i32, cz: i32) -> bool {
    if in_authored(cx, cz) {
        return false;
    }
    let dx = if cx < 0 {
        -cx
    } else {
        (cx - (AUTHORED - 1)).max(0)
    };
    let dz = if cz < 0 {
        -cz
    } else {
        (cz - (AUTHORED - 1)).max(0)
    };
    if dx.max(dz) < 100 {
        return false;
    }
    let (cross, rut, _) = road(cx, cz);
    !rut && cross.abs() >= 150.0
}

/// Span of `length` voxels inside a cell, kept off the ring lane.
fn axis_span(cell: i32, length: i32) -> (i32, i32) {
    let origin = cell * CELL;
    if cell < 0 {
        let end = origin + CELL - 40;
        (end - length, end)
    } else if cell >= CELL_N {
        let start = origin + 40;
        (start, start + length)
    } else {
        let start = origin + (CELL - length) / 2;
        (start, start + length)
    }
}

fn field_country(cell_x: i32, cell_z: i32) -> (i32, i32, i32, i32) {
    let x_len = if cell_x < 0 || cell_x >= CELL_N {
        200
    } else {
        400
    };
    let z_len = if cell_z < 0 || cell_z >= CELL_N {
        200
    } else {
        400
    };
    let (x0, x1) = axis_span(cell_x, x_len);
    let (z0, z1) = axis_span(cell_z, z_len);
    (x0, x1, z0, z1)
}

fn house_window(cell_x: i32, cell_z: i32) -> (i32, i32, i32, i32) {
    let x_len = if cell_x < 0 || cell_x >= CELL_N {
        210
    } else {
        300
    };
    let z_len = if cell_z < 0 || cell_z >= CELL_N {
        210
    } else {
        300
    };
    let (x0, x1) = axis_span(cell_x, x_len);
    let (z0, z1) = axis_span(cell_z, z_len);
    (x0, x1, z0, z1)
}

/// The house, including its roof overhang, sits in the band and off the lane.
fn house_fits(ox: i32, oz: i32) -> bool {
    for x in [ox - 14, ox + HOUSE_W + 14] {
        for z in [oz - 14, oz + HOUSE_D + 14] {
            if in_authored(x, z) {
                return false;
            }
            if !((-BAND + 8)..(AUTHORED + BAND - 8)).contains(&x) {
                return false;
            }
            if !((-BAND + 8)..(AUTHORED + BAND - 8)).contains(&z) {
                return false;
            }
        }
    }
    let (cross, rut, _) = road(ox + HOUSE_W / 2, oz + HOUSE_D / 2);
    !rut && cross.abs() >= 100.0
}

pub fn is_wheat(world_x: i32, world_z: i32) -> bool {
    let cx = country(world_x);
    let cz = country(world_z);
    if in_authored(cx, cz) {
        return false;
    }
    let (cell_x, cell_z) = (cell_of(cx), cell_of(cz));
    if !band_cell(cell_x, cell_z) || kind(cell_x, cell_z) != Kind::Wheat {
        return false;
    }
    let (x0, x1, z0, z1) = field_country(cell_x, cell_z);
    (x0..x1).contains(&cx) && (z0..z1).contains(&cz)
}

pub fn fields() -> Vec<Field> {
    let mut out = Vec::new();
    each_band_cell(|cx, cz, kind| {
        if kind != Kind::Wheat {
            return;
        }
        let (x0, x1, z0, z1) = field_country(cx, cz);
        out.push(Field {
            x0: world_of(x0),
            x1: world_of(x1),
            z0: world_of(z0),
            z1: world_of(z1),
        });
    });
    out
}

pub fn fences() -> Vec<Fence> {
    let mut out = Vec::new();
    for f in fields() {
        let len_x = f.x1 - f.x0;
        let len_z = f.z1 - f.z0;
        // The rail sits on the side of the field that faces the authored map.
        if len_z >= len_x {
            let x = if f.x0 < BAND { f.x1 + 8 } else { f.x0 - 8 };
            out.push(Fence {
                along_z: true,
                fixed: x,
                from: f.z0,
                to: f.z1,
            });
        } else {
            let z = if f.z0 < BAND { f.z1 + 8 } else { f.z0 - 8 };
            out.push(Fence {
                along_z: false,
                fixed: z,
                from: f.x0,
                to: f.x1,
            });
        }
    }
    out
}

/// House origins to try, in world voxels, a list per farm plot. The caller
/// keeps the one whose ground is flat enough for the crust.
pub fn house_choices() -> Vec<Vec<(i32, i32)>> {
    let mut out = Vec::new();
    each_band_cell(|cx, cz, kind| {
        if kind != Kind::Farm {
            return;
        }
        let (x0, x1, z0, z1) = house_window(cx, cz);
        let room_x = (x1 - x0 - HOUSE_W).max(0);
        let room_z = (z1 - z0 - HOUSE_D).max(0);
        let mut choices = Vec::new();
        for dz in [0, room_z / 2, room_z] {
            for dx in [0, room_x / 2, room_x] {
                let ox = x0 + dx;
                let oz = z0 + dz;
                if house_fits(ox, oz) {
                    choices.push((world_of(ox), world_of(oz)));
                }
            }
        }
        if !choices.is_empty() {
            out.push(choices);
        }
    });
    out
}

pub fn trees() -> Vec<Tree> {
    let mut out = Vec::new();
    each_band_cell(|cx, cz, kind| match kind {
        Kind::Forest => grove(cx, cz, 116, 0.78, &mut out),
        Kind::Pasture => grove(cx, cz, 220, 0.25, &mut out),
        _ => {}
    });
    out
}

fn grove(cell_x: i32, cell_z: i32, step: i32, pine_share: f32, out: &mut Vec<Tree>) {
    let origin_x = cell_x * CELL;
    let origin_z = cell_z * CELL;
    let mut z = origin_z + 100;
    while z < origin_z + CELL - 100 {
        let mut x = origin_x + 100;
        while x < origin_x + CELL - 100 {
            let jx = ((hsh(x, 0, z, 401) - 0.5) * 36.0) as i32;
            let jz = ((hsh(x, 1, z, 402) - 0.5) * 36.0) as i32;
            let px = x + jx;
            let pz = z + jz;
            if clear_ground(px, pz) {
                let pine = hsh(px, 2, pz, 403) < pine_share;
                out.push(Tree {
                    x: world_of(px),
                    z: world_of(pz),
                    pine,
                });
            }
            x += step;
        }
        z += step;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ring_mixes_woods_wheat_and_farms() {
        let mut forest = 0;
        let mut wheat = 0;
        let mut farm = 0;
        let mut pasture = 0;
        each_band_cell(|_, _, kind| match kind {
            Kind::Forest => forest += 1,
            Kind::Wheat => wheat += 1,
            Kind::Farm => farm += 1,
            Kind::Pasture => pasture += 1,
        });
        assert!(forest >= 8, "forest plots {forest}");
        assert!(wheat >= 4, "wheat plots {wheat}");
        assert!(farm >= 4, "farm plots {farm}");
        assert!(pasture >= 4, "pasture plots {pasture}");
    }

    #[test]
    fn the_ring_lane_has_ruts_and_stays_out_of_the_authored_map() {
        let mut ruts = 0;
        for z in (-BAND + 80..AUTHORED + BAND - 80).step_by(6) {
            for x in (-BAND + 40)..(-BAND + 220) {
                let (cross, rut, _) = road(x, z);
                if !rut {
                    continue;
                }
                ruts += 1;
                assert!(
                    (cross.abs() - 48.0).abs() < 20.0,
                    "west rut at ({x}, {z}) shaded with offset {cross}"
                );
                assert!(!in_authored(x, z));
                break;
            }
        }
        assert!(ruts > 40, "west lane ruts {ruts}");
        assert!(fields().len() >= 4);
        assert!(trees().len() > 40);
    }
}
