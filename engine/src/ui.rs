//! Flat panels and pixel text drawn over the picture: a game's HUD.
//!
//! A game clears [`Ui`] and fills it again in every update. Positions are in *units*:
//! the screen is always 720 units high, whatever the window size, and as wide as its
//! shape makes it. Every item hangs off an anchor point given as a fraction of the
//! screen, so `(0.5, 1.0)` is the middle of the bottom edge, and y grows downward.

/// Rows and columns of one glyph.
const GLYPH_W: usize = 5;
const GLYPH_H: usize = 7;
/// Cells from the start of one letter to the start of the next.
const ADVANCE: f32 = 6.0;
/// Units from the top of the screen to the bottom.
pub const UI_HEIGHT: f32 = 720.0;

/// Where a line of text sits relative to its position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    Left,
    Center,
    Right,
}

/// A point on the screen: an anchor as a fraction of the screen, plus an offset in units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiPos {
    pub anchor: (f32, f32),
    pub offset: (f32, f32),
}

impl UiPos {
    pub const fn new(anchor_x: f32, anchor_y: f32, x: f32, y: f32) -> Self {
        Self { anchor: (anchor_x, anchor_y), offset: (x, y) }
    }

    /// The same anchor, moved by `(x, y)` units.
    pub fn moved(self, x: f32, y: f32) -> Self {
        Self { anchor: self.anchor, offset: (self.offset.0 + x, self.offset.1 + y) }
    }
}

enum Item {
    Rect { at: UiPos, size: (f32, f32), color: [f32; 3], alpha: f32 },
    Text { at: UiPos, cell: f32, color: [f32; 3], align: Align, text: String },
}

/// One axis-aligned rectangle in pixels, top-left origin, ready to draw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct UiQuad {
    pub min: (f32, f32),
    pub max: (f32, f32),
    pub color: [f32; 3],
    pub alpha: f32,
}

/// What a game wants drawn over the picture this frame.
#[derive(Default)]
pub struct Ui {
    items: Vec<Item>,
}

impl Ui {
    /// Forgets everything; call at the start of each update before drawing the HUD again.
    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// A filled rectangle with its top-left corner at `at`. `alpha` 1 is opaque.
    pub fn rect(&mut self, at: UiPos, width: f32, height: f32, color: [f32; 3], alpha: f32) {
        self.items.push(Item::Rect { at, size: (width, height), color, alpha: alpha.clamp(0.0, 1.0) });
    }

    /// A line of text whose top edge is at `at`. `cell` is the size of one pixel of
    /// the 5x7 letters in units, so a letter is `7 * cell` units tall. Letters are
    /// capitals; a character the font does not have leaves a gap.
    pub fn text(&mut self, at: UiPos, cell: f32, color: [f32; 3], align: Align, text: &str) {
        if !text.is_empty() {
            self.items.push(Item::Text { at, cell, color, align, text: text.to_string() });
        }
    }

    /// The same with a dark copy one cell down and right, which keeps it readable
    /// over a bright field or the sky.
    pub fn text_shadowed(&mut self, at: UiPos, cell: f32, color: [f32; 3], align: Align, text: &str) {
        self.text(at.moved(cell, cell), cell, [0.04, 0.04, 0.05], align, text);
        self.text(at, cell, color, align, text);
    }

    /// Width in units of `text` drawn with `cell`.
    pub fn text_width(text: &str, cell: f32) -> f32 {
        let n = text.chars().count() as f32;
        if n == 0.0 { 0.0 } else { (n * ADVANCE - 1.0) * cell }
    }

    /// Height in units of a line drawn with `cell`.
    pub fn text_height(cell: f32) -> f32 {
        GLYPH_H as f32 * cell
    }

    /// Every rectangle to draw on a screen of `width` x `height` pixels, in order.
    /// Letter cells are a whole number of pixels so they stay crisp.
    pub(crate) fn quads(&self, width: u32, height: u32) -> Vec<UiQuad> {
        let (width, height) = (width.max(1) as f32, height.max(1) as f32);
        let unit = height / UI_HEIGHT;
        let place = |at: &UiPos| {
            ((at.anchor.0 * width + at.offset.0 * unit).round(), (at.anchor.1 * height + at.offset.1 * unit).round())
        };
        let mut out = Vec::new();
        for item in &self.items {
            match item {
                Item::Rect { at, size, color, alpha } => {
                    let (x, y) = place(at);
                    let (w, h) = ((size.0 * unit).round(), (size.1 * unit).round());
                    if w > 0.0 && h > 0.0 {
                        out.push(UiQuad { min: (x, y), max: (x + w, y + h), color: *color, alpha: *alpha });
                    }
                }
                Item::Text { at, cell, color, align, text } => {
                    let px = (cell * unit).round().max(1.0);
                    let (mut x, y) = place(at);
                    let wide = (text.chars().count() as f32 * ADVANCE - 1.0) * px;
                    x -= match align {
                        Align::Left => 0.0,
                        Align::Center => (wide * 0.5).round(),
                        Align::Right => wide,
                    };
                    for ch in text.chars() {
                        for (row, bits) in glyph(ch).iter().enumerate() {
                            // One rectangle per run of lit cells in the row.
                            let mut col = 0;
                            while col < GLYPH_W {
                                if bits & (1 << (GLYPH_W - 1 - col)) == 0 {
                                    col += 1;
                                    continue;
                                }
                                let start = col;
                                while col < GLYPH_W && bits & (1 << (GLYPH_W - 1 - col)) != 0 {
                                    col += 1;
                                }
                                out.push(UiQuad {
                                    min: (x + start as f32 * px, y + row as f32 * px),
                                    max: (x + col as f32 * px, y + (row + 1) as f32 * px),
                                    color: *color,
                                    alpha: 1.0,
                                });
                            }
                        }
                        x += ADVANCE * px;
                    }
                }
            }
        }
        out
    }
}

/// The seven rows of a character, five bits each, the left column in bit 4.
fn glyph(ch: char) -> [u8; GLYPH_H] {
    let rows: [&str; GLYPH_H] = match ch.to_ascii_uppercase() {
        'A' => [".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
        'B' => ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
        'C' => [".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."],
        'D' => ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."],
        'E' => ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
        'F' => ["#####", "#....", "#....", "####.", "#....", "#....", "#...."],
        'G' => [".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".###."],
        'H' => ["#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
        'I' => [".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."],
        'J' => ["..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."],
        'K' => ["#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"],
        'L' => ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
        'M' => ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"],
        'N' => ["#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"],
        'O' => [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
        'P' => ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
        'Q' => [".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"],
        'R' => ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
        'S' => [".####", "#....", "#....", ".###.", "....#", "....#", "####."],
        'T' => ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
        'U' => ["#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
        'V' => ["#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."],
        'W' => ["#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"],
        'X' => ["#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"],
        'Y' => ["#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."],
        'Z' => ["#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"],
        '0' => [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
        '1' => ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
        '2' => [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
        '3' => ["####.", "....#", "....#", ".###.", "....#", "....#", "####."],
        '4' => ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
        '5' => ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
        '6' => [".###.", "#....", "#....", "####.", "#...#", "#...#", ".###."],
        '7' => ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
        '8' => [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
        '9' => [".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."],
        '.' => [".....", ".....", ".....", ".....", ".....", ".##..", ".##.."],
        ',' => [".....", ".....", ".....", ".....", ".##..", "..#..", ".#..."],
        ':' => [".....", ".##..", ".##..", ".....", ".##..", ".##..", "....."],
        '!' => ["..#..", "..#..", "..#..", "..#..", "..#..", ".....", "..#.."],
        '?' => [".###.", "#...#", "....#", "...#.", "..#..", ".....", "..#.."],
        '-' => [".....", ".....", ".....", ".###.", ".....", ".....", "....."],
        '+' => [".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."],
        '/' => ["....#", "....#", "...#.", "..#..", ".#...", "#....", "#...."],
        '(' => ["...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."],
        ')' => [".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."],
        '[' => [".###.", ".#...", ".#...", ".#...", ".#...", ".#...", ".###."],
        ']' => [".###.", "...#.", "...#.", "...#.", "...#.", "...#.", ".###."],
        '%' => ["##..#", "##..#", "...#.", "..#..", ".#...", "#..##", "#..##"],
        '\'' => ["..#..", "..#..", ".....", ".....", ".....", ".....", "....."],
        '=' => [".....", ".....", "#####", ".....", "#####", ".....", "....."],
        '>' => [".#...", "..#..", "...#.", "....#", "...#.", "..#..", ".#..."],
        '<' => ["...#.", "..#..", ".#...", "#....", ".#...", "..#..", "...#."],
        '*' => [".....", "#.#.#", ".###.", "#####", ".###.", "#.#.#", "....."],
        '$' => ["..#..", ".####", "#.#..", ".###.", "..#.#", "####.", "..#.."],
        '_' => [".....", ".....", ".....", ".....", ".....", ".....", "#####"],
        _ => ["....."; GLYPH_H],
    };
    rows.map(|row| row.bytes().fold(0u8, |bits, b| bits << 1 | (b == b'#') as u8))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_glyph_row_is_five_cells_wide() {
        for ch in (b' '..=b'~').map(char::from) {
            assert!(glyph(ch).iter().all(|&bits| bits < 1 << GLYPH_W), "{ch}");
        }
        assert_eq!(glyph('a'), glyph('A'), "small letters are drawn as capitals");
        assert_eq!(glyph(' '), [0; GLYPH_H]);
        assert_eq!(glyph('T')[0], 0b11111);
        assert_eq!(glyph('T')[6], 0b00100);
    }

    #[test]
    fn letters_and_digits_are_all_different() {
        let all: Vec<char> = ('A'..='Z').chain('0'..='9').collect();
        for (i, &a) in all.iter().enumerate() {
            for &b in &all[i + 1..] {
                assert_ne!(glyph(a), glyph(b), "{a} and {b} look the same");
            }
        }
    }

    #[test]
    fn a_rect_scales_with_the_screen_and_hangs_off_its_anchor() {
        let mut ui = Ui::default();
        ui.rect(UiPos::new(1.0, 1.0, -110.0, -60.0), 100.0, 50.0, [1.0; 3], 0.5);
        let q = ui.quads(2560, 1440);
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].min, (2560.0 - 220.0, 1440.0 - 120.0));
        assert_eq!(q[0].max, (2560.0 - 20.0, 1440.0 - 20.0));
        assert_eq!(q[0].alpha, 0.5);
        let small = ui.quads(1280, 720);
        assert_eq!(small[0].min, (1280.0 - 110.0, 720.0 - 60.0));
    }

    #[test]
    fn text_is_laid_out_in_whole_pixel_cells() {
        let mut ui = Ui::default();
        ui.text(UiPos::new(0.0, 0.0, 10.0, 10.0), 2.0, [1.0; 3], Align::Left, "I");
        let q = ui.quads(1280, 720);
        // 'I': a three-cell bar, five single cells, a three-cell bar.
        assert_eq!(q.len(), 7);
        assert_eq!(q[0].min, (12.0, 10.0));
        assert_eq!(q[0].max, (18.0, 12.0));
        assert_eq!(q[6].max, (18.0, 24.0));
        assert_eq!(Ui::text_width("I", 2.0), 10.0);
        assert_eq!(Ui::text_width("II", 2.0), 22.0);
        assert_eq!(Ui::text_height(2.0), 14.0);
    }

    #[test]
    fn aligned_text_ends_or_centres_on_its_position() {
        let right_edge = |align| {
            let mut ui = Ui::default();
            ui.text(UiPos::new(0.5, 0.0, 0.0, 0.0), 1.0, [1.0; 3], align, "HH");
            let q = ui.quads(1280, 720);
            (
                q.iter().map(|q| q.min.0).fold(f32::MAX, f32::min),
                q.iter().map(|q| q.max.0).fold(f32::MIN, f32::max),
            )
        };
        assert_eq!(right_edge(Align::Left), (640.0, 651.0));
        assert_eq!(right_edge(Align::Right), (629.0, 640.0));
        assert_eq!(right_edge(Align::Center), (634.0, 645.0));
    }

    #[test]
    fn clearing_leaves_nothing_to_draw() {
        let mut ui = Ui::default();
        ui.text_shadowed(UiPos::new(0.0, 0.0, 0.0, 0.0), 1.0, [1.0; 3], Align::Left, "A");
        assert!(!ui.is_empty());
        ui.clear();
        assert!(ui.is_empty() && ui.quads(100, 100).is_empty());
    }
}
