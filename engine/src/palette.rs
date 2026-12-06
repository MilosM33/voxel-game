//! Voxel colours and durability. Index 0 is "empty" and is never drawn.

use crate::world::Voxel;

/// Hardness value that no amount of power can break.
pub const UNBREAKABLE: u8 = 255;

#[derive(Clone)]
pub struct Palette {
    colors: [[u8; 3]; 256],
    hardness: [u8; 256],
    anchor: [bool; 256],
    passable: [bool; 256],
}

impl Palette {
    /// Every entry starts mid-grey with hardness 1.
    pub fn new() -> Self {
        Self { colors: [[128; 3]; 256], hardness: [1; 256], anchor: [false; 256], passable: [false; 256] }
    }

    pub fn set(&mut self, v: Voxel, rgb: [u8; 3], hardness: u8) {
        self.colors[v as usize] = rgb;
        self.hardness[v as usize] = hardness;
    }

    /// Colour as 0..1 floats.
    pub fn color(&self, v: Voxel) -> [f32; 3] {
        self.colors[v as usize].map(|c| c as f32 / 255.0)
    }

    pub fn hardness(&self, v: Voxel) -> u8 {
        self.hardness[v as usize]
    }

    /// Marks a voxel type as ground: structures touching it are held up,
    /// and it never falls itself.
    pub fn set_anchor(&mut self, v: Voxel, anchor: bool) {
        self.anchor[v as usize] = anchor;
    }

    pub fn is_anchor(&self, v: Voxel) -> bool {
        self.anchor[v as usize]
    }

    /// Marks a voxel type as a plant that vehicles roll through: wheels and hull do not
    /// rest on it or bump into it. It is still solid for everything else (walking,
    /// shooting, falling parts), and stays in the world until something removes it.
    pub fn set_passable(&mut self, v: Voxel, passable: bool) {
        self.passable[v as usize] = passable;
    }

    pub fn is_passable(&self, v: Voxel) -> bool {
        self.passable[v as usize]
    }

    /// Whether something with the given power can break this voxel.
    pub fn breakable(&self, v: Voxel, power: u8) -> bool {
        let h = self.hardness(v);
        h != UNBREAKABLE && h <= power
    }
}

impl Default for Palette {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palette_defaults_and_set() {
        let mut p = Palette::new();
        assert_eq!(p.hardness(7), 1);
        p.set(7, [255, 0, 0], 3);
        assert_eq!(p.color(7), [1.0, 0.0, 0.0]);
        assert_eq!(p.hardness(7), 3);
    }

    #[test]
    fn anchors_are_off_until_set() {
        let mut p = Palette::new();
        assert!(!p.is_anchor(3));
        p.set_anchor(3, true);
        assert!(p.is_anchor(3) && !p.is_anchor(4));
    }
}
