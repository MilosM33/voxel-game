//! A 5×7 pixel font for text drawn onto the screen: capitals, digits and a little
//! punctuation. Lower-case letters are drawn as capitals; anything else is a blank.

/// Columns from one character to the next: five for the glyph and one empty.
pub const PITCH: u32 = 6;
/// Rows a glyph is tall.
pub const HEIGHT: u32 = 7;
/// Columns a glyph is wide.
pub const WIDTH: u32 = 5;

/// Every character that has a picture of its own, besides the space.
pub const SUPPORTED: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:/-'!%";

/// Seven rows from the top, five bits each, left bit first.
pub fn glyph(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b00010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        '.' => [0, 0, 0, 0, 0, 0b00110, 0b00110],
        ',' => [0, 0, 0, 0, 0b00110, 0b00100, 0b01000],
        ':' => [0, 0b00110, 0b00110, 0, 0b00110, 0b00110, 0],
        '/' => [0b00001, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b10000],
        '-' => [0, 0, 0, 0b11111, 0, 0, 0],
        '\'' => [0b00100, 0b00100, 0, 0, 0, 0, 0],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0, 0b00100],
        '%' => [0b11001, 0b11001, 0b00010, 0b00100, 0b01000, 0b10011, 0b10011],
        _ => [0; 7],
    }
}

/// The lit cells of `text` as horizontal runs: (first column, row, length), counted
/// from the top left of the first character. Neighbouring lit cells in a row are one
/// run, so a line of text is a few hundred rectangles rather than a thousand squares.
pub fn text_runs(text: &str) -> Vec<(u32, u32, u32)> {
    let mut runs = Vec::new();
    for (i, c) in text.chars().enumerate() {
        let left = i as u32 * PITCH;
        for (row, bits) in glyph(c).into_iter().enumerate() {
            let mut col = 0;
            while col < WIDTH {
                if bits & (0b10000 >> col) == 0 {
                    col += 1;
                    continue;
                }
                let start = col;
                while col < WIDTH && bits & (0b10000 >> col) != 0 {
                    col += 1;
                }
                runs.push((left + start, row as u32, col - start));
            }
        }
    }
    runs
}

/// Columns `chars` characters take up, without the gap after the last one.
pub fn text_width(chars: usize) -> u32 {
    (chars as u32 * PITCH).saturating_sub(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_supported_character_has_a_picture_and_no_two_are_alike() {
        let glyphs: Vec<[u8; 7]> = SUPPORTED.chars().map(glyph).collect();
        for (c, g) in SUPPORTED.chars().zip(&glyphs) {
            assert!(g.iter().any(|&row| row != 0), "{c} is blank");
            assert!(g.iter().all(|&row| row < 32), "{c} is wider than five columns");
        }
        for i in 0..glyphs.len() {
            for j in i + 1..glyphs.len() {
                assert_ne!(glyphs[i], glyphs[j], "two characters look the same");
            }
        }
    }

    #[test]
    fn lower_case_is_drawn_as_capitals_and_unknown_characters_are_blank() {
        assert_eq!(glyph('a'), glyph('A'));
        assert_eq!(glyph(' '), [0; 7]);
        assert_eq!(glyph('é'), [0; 7]);
        assert!(text_runs(" é").is_empty());
    }

    #[test]
    fn text_is_laid_out_left_to_right_in_merged_runs() {
        // T: a full bar on top, then a single cell in the middle column of six rows.
        let t = text_runs("T");
        assert_eq!(t[0], (0, 0, 5));
        assert_eq!(t.len(), 7);
        assert!(t[1..].iter().all(|&(col, _, len)| (col, len) == (2, 1)));
        // The second character starts one pitch to the right.
        let tt = text_runs("TT");
        assert_eq!(tt[7], (6, 0, 5));
        assert_eq!(text_width(2), 11);
        assert_eq!(text_width(0), 0);
    }
}
