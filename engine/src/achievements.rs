//! Achievements: goals a game declares, counters it reports, and the banner and panel
//! that show them on screen.
//!
//! An achievement is "counter X reached N". A game declares its list in `init` with
//! [`Achievements::define`] and reports what the player did with [`Achievements::add`];
//! it never unlocks anything itself. The engine counts play time under
//! [`PLAY_SECONDS`], shows a banner when something unlocks, and opens the panel on
//! [`Achievements::key`]. With a save file set, counters and unlocks survive restarts.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use crate::font;
use crate::input::KeyCode;

/// The counter the engine advances by itself: seconds played with achievements declared.
pub const PLAY_SECONDS: &str = "play_seconds";
/// How long an unlock banner stays up.
pub const BANNER_SECONDS: f32 = 4.0;
/// Longest wait before changed counters are written to the save file.
const SAVE_EVERY: f32 = 10.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Achievement {
    /// Name in the save file. No spaces; never reuse one for a different goal.
    pub id: &'static str,
    pub title: &'static str,
    /// One line saying what to do.
    pub description: &'static str,
    /// The counter this watches.
    pub stat: &'static str,
    /// Unlocks when the counter reaches this.
    pub goal: f64,
    /// Counter units per unit shown in the panel: 60 shows seconds as minutes.
    pub shown_per: f64,
}

impl Achievement {
    pub fn new(
        id: &'static str,
        title: &'static str,
        description: &'static str,
        stat: &'static str,
        goal: f64,
    ) -> Self {
        Self { id, title, description, stat, goal, shown_per: 1.0 }
    }

    /// Shows progress in larger units than the counter is kept in.
    pub fn shown_per(mut self, per: f64) -> Self {
        if per.is_finite() && per > 0.0 {
            self.shown_per = per;
        }
        self
    }
}

/// A coloured rectangle on the screen, in pixels from the top-left corner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub color: [f32; 3],
}

pub struct Achievements {
    list: Vec<Achievement>,
    stats: BTreeMap<String, f64>,
    /// Ids already unlocked. Kept apart from the counters so an unlock is never taken
    /// back and its banner is never shown twice.
    done: BTreeSet<String>,
    banners: VecDeque<usize>,
    banner_left: f32,
    /// Whether the panel is showing.
    pub open: bool,
    /// The key that opens and closes the panel.
    pub key: KeyCode,
    path: Option<PathBuf>,
    dirty: bool,
    since_save: f32,
    save_failed: bool,
}

impl Default for Achievements {
    fn default() -> Self {
        Self {
            list: Vec::new(),
            stats: BTreeMap::new(),
            done: BTreeSet::new(),
            banners: VecDeque::new(),
            banner_left: 0.0,
            open: false,
            key: KeyCode::Tab,
            path: None,
            dirty: false,
            since_save: 0.0,
            save_failed: false,
        }
    }
}

impl Achievements {
    /// Adds an achievement to the end of the list. A second one with the same id is ignored.
    pub fn define(&mut self, achievement: Achievement) {
        if self.list.iter().any(|a| a.id == achievement.id) {
            return;
        }
        self.list.push(achievement);
        self.check();
    }

    /// Whether the game has declared no achievements.
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Every achievement, in the order declared.
    pub fn list(&self) -> &[Achievement] {
        &self.list
    }

    /// Raises a counter. Negative and non-finite amounts are ignored: counters only go up.
    pub fn add(&mut self, stat: &str, amount: f64) {
        if !amount.is_finite() || amount <= 0.0 {
            return;
        }
        match self.stats.get_mut(stat) {
            Some(value) => *value += amount,
            None => {
                self.stats.insert(stat.to_string(), amount);
            }
        }
        self.dirty = true;
        self.check();
    }

    /// The value of a counter; zero if nothing was ever added.
    pub fn get(&self, stat: &str) -> f64 {
        self.stats.get(stat).copied().unwrap_or(0.0)
    }

    pub fn is_unlocked(&self, id: &str) -> bool {
        self.done.contains(id)
    }

    /// How many of the declared achievements are unlocked.
    pub fn unlocked_count(&self) -> usize {
        self.list.iter().filter(|a| self.done.contains(a.id)).count()
    }

    /// Progress as shown in the panel: (so far, goal), both in shown units. "So far"
    /// is rounded down and never passes the goal.
    pub fn progress(&self, achievement: &Achievement) -> (u64, u64) {
        let goal = (achievement.goal / achievement.shown_per).ceil().max(1.0) as u64;
        let so_far = (self.get(achievement.stat) / achievement.shown_per).floor().max(0.0) as u64;
        (so_far.min(goal), goal)
    }

    /// The achievement whose unlock banner is up, if any.
    pub fn banner(&self) -> Option<&Achievement> {
        self.banners.front().map(|&i| &self.list[i])
    }

    /// Unlocks whatever has reached its goal and queues a banner for each.
    fn check(&mut self) {
        let mut unlocked = false;
        for (i, a) in self.list.iter().enumerate() {
            if self.done.contains(a.id) || self.stats.get(a.stat).copied().unwrap_or(0.0) < a.goal {
                continue;
            }
            self.done.insert(a.id.to_string());
            if self.banners.is_empty() {
                self.banner_left = BANNER_SECONDS;
            }
            self.banners.push_back(i);
            unlocked = true;
        }
        if unlocked {
            self.dirty = true;
            self.save();
        }
    }

    /// One tick: counts play time, runs the banner clock, toggles the panel and saves
    /// now and then. Does nothing while no achievements are declared.
    pub fn step(&mut self, dt: f32, toggle: bool) {
        if self.list.is_empty() {
            return;
        }
        if toggle {
            self.open = !self.open;
        }
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.add(PLAY_SECONDS, dt as f64);
        // A banner waits while the panel is open: the panel would cover it.
        if !self.banners.is_empty() && !self.open {
            self.banner_left -= dt;
            if self.banner_left <= 0.0 {
                self.banners.pop_front();
                self.banner_left = BANNER_SECONDS;
            }
        }
        self.since_save += dt;
        if self.dirty && self.since_save >= SAVE_EVERY {
            self.save();
        }
    }

    /// Keeps progress in `path` from now on, and reads what is already there. A missing
    /// or unreadable file is a fresh start. Counters already raised in this run are kept.
    pub fn save_to(&mut self, path: impl Into<PathBuf>) {
        let path = path.into();
        if let Ok(text) = std::fs::read_to_string(&path) {
            self.read(&text);
        }
        self.path = Some(path);
        self.save_failed = false;
        self.check();
    }

    fn read(&mut self, text: &str) {
        for line in text.lines() {
            let mut words = line.split_whitespace();
            match (words.next(), words.next(), words.next()) {
                (Some("stat"), Some(name), Some(value)) => {
                    let Ok(value) = value.parse::<f64>() else { continue };
                    if value.is_finite() && value > 0.0 {
                        let slot = self.stats.entry(name.to_string()).or_insert(0.0);
                        *slot = slot.max(value);
                    }
                }
                (Some("done"), Some(id), None) => {
                    self.done.insert(id.to_string());
                }
                _ => {}
            }
        }
    }

    fn written(&self) -> String {
        let mut out = String::new();
        for (name, value) in &self.stats {
            out.push_str(&format!("stat {name} {value}\n"));
        }
        for id in &self.done {
            out.push_str(&format!("done {id}\n"));
        }
        out
    }

    /// Writes progress to the save file now, if one is set. The file is replaced in one
    /// step, so a crash part-way leaves the old one. A failure is reported once and
    /// never stops the game.
    pub fn save(&mut self) {
        self.since_save = 0.0;
        let Some(path) = &self.path else { return };
        match write_whole(path, &self.written()) {
            Ok(()) => self.dirty = false,
            Err(error) => {
                if !self.save_failed {
                    eprintln!("could not save achievements to {}: {error}", path.display());
                }
                self.save_failed = true;
            }
        }
    }

    /// What to draw for the banner and the panel in a `width` × `height` picture: plain
    /// rectangles, later ones on top. Empty while neither is showing.
    pub fn overlay_rects(&self, width: u32, height: u32) -> Vec<Rect> {
        let mut out = Vec::new();
        if self.list.is_empty() {
            return out;
        }
        let (w, h) = (width.max(1) as f32, height.max(1) as f32);
        // Whole pixels per font cell, so text stays crisp; smaller on a narrow window
        // so a useful number of characters still fits.
        let cell = (h / 240.0).min(w / 300.0).round().max(1.0);
        if self.open {
            self.panel_rects(&mut out, w, h, cell);
        } else if let Some(a) = self.banner() {
            banner_rects(&mut out, a, w, h, cell);
        }
        out
    }

    fn panel_rects(&self, out: &mut Vec<Rect>, w: f32, h: f32, cell: f32) {
        let pitch = font::PITCH as f32 * cell;
        let line = 11.0 * cell;
        let pad = 5.0 * cell;
        let edge = 2.0 * cell;
        // Header, a gap, the rows, a gap and the footer.
        let fitting = (((h - 2.0 * (edge + pad)) / line).floor() as usize).saturating_sub(4);
        let shown = &self.list[..self.list.len().min(fitting)];
        let cols = (((w - 2.0 * (edge + pad)) / pitch).floor() as usize).min(66);
        if cols < 4 {
            return;
        }
        let panel_w = cols as f32 * pitch + 2.0 * pad;
        let panel_h = (shown.len() + 4) as f32 * line + 2.0 * pad;
        if panel_w > w || panel_h > h {
            return;
        }
        let x0 = ((w - panel_w) * 0.5).floor();
        let y0 = ((h - panel_h) * 0.5).floor();
        frame(out, x0, y0, panel_w, panel_h, cell);

        let left = x0 + pad;
        let column = |c: usize| left + c as f32 * pitch;
        let mut y = y0 + pad + 2.0 * cell;
        let count = format!("{} / {}", self.unlocked_count(), self.list.len());
        text(out, left, y, cell, &clip("ACHIEVEMENTS", cols), GOLD);
        if cols >= 12 + 2 + count.len() {
            text(out, column(cols - count.len()), y, cell, &count, WHITE);
        }
        out.push(Rect { x: left, y: y + 9.0 * cell, w: cols as f32 * pitch - cell, h: cell, color: BORDER });
        y += 2.0 * line;

        let title_cols = shown.iter().map(|a| a.title.chars().count()).max().unwrap_or(0) + 2;
        for a in shown {
            let unlocked = self.done.contains(a.id);
            // A box: filled when unlocked, hollow when locked.
            let box_color = if unlocked { GOLD } else { GREY };
            out.push(Rect { x: left, y: y + cell, w: 5.0 * cell, h: 5.0 * cell, color: box_color });
            if !unlocked {
                out.push(Rect { x: left + cell, y: y + 2.0 * cell, w: 3.0 * cell, h: 3.0 * cell, color: PANEL });
            }
            let progress = if unlocked {
                String::new()
            } else {
                let (so_far, goal) = self.progress(a);
                format!("{so_far} / {goal}")
            };
            let room = cols.saturating_sub(2);
            text(out, column(2), y, cell, &clip(a.title, room), if unlocked { GOLD } else { GREY });
            // The progress number goes on the right if it leaves the title whole.
            let right = cols.saturating_sub(progress.len());
            let progress_fits = !progress.is_empty() && right >= 2 + title_cols;
            if progress_fits {
                text(out, column(right), y, cell, &progress, GREY);
            }
            let from = 2 + title_cols;
            let until = if progress_fits { right.saturating_sub(1) } else { cols };
            if until > from + 3 {
                let color = if unlocked { WHITE } else { GREY };
                text(out, column(from), y, cell, &clip(a.description, until - from), color);
            }
            y += line;
        }
        y += line;
        let hint = format!("{} TO CLOSE", key_name(self.key));
        if hint.len() <= cols {
            text(out, column(cols - hint.len()), y, cell, &hint, GREY);
        }
    }
}

const PANEL: [f32; 3] = [0.06, 0.07, 0.09];
const BORDER: [f32; 3] = [0.55, 0.5, 0.3];
const GOLD: [f32; 3] = [1.0, 0.95, 0.55];
const WHITE: [f32; 3] = [0.92, 0.92, 0.92];
const GREY: [f32; 3] = [0.5, 0.51, 0.54];

fn key_name(key: KeyCode) -> String {
    match key {
        KeyCode::Tab => "TAB".into(),
        other => format!("{other:?}").trim_start_matches("Key").to_uppercase(),
    }
}

fn clip(text: &str, chars: usize) -> String {
    text.chars().take(chars).collect()
}

/// A dark box with a border one cell thick.
fn frame(out: &mut Vec<Rect>, x: f32, y: f32, w: f32, h: f32, cell: f32) {
    out.push(Rect { x, y, w, h, color: BORDER });
    out.push(Rect { x: x + cell, y: y + cell, w: w - 2.0 * cell, h: h - 2.0 * cell, color: PANEL });
}

fn text(out: &mut Vec<Rect>, x: f32, y: f32, cell: f32, text: &str, color: [f32; 3]) {
    for (col, row, len) in font::text_runs(text) {
        out.push(Rect {
            x: x + col as f32 * cell,
            y: y + row as f32 * cell,
            w: len as f32 * cell,
            h: cell,
            color,
        });
    }
}

/// "Achievement unlocked" and the title, in a box at the top centre.
fn banner_rects(out: &mut Vec<Rect>, a: &Achievement, w: f32, h: f32, cell: f32) {
    const HEADING: &str = "ACHIEVEMENT UNLOCKED";
    let pitch = font::PITCH as f32 * cell;
    let pad = 4.0 * cell;
    let edge = 2.0 * cell;
    let room = ((w - 2.0 * (edge + pad)) / pitch).floor() as usize;
    if room < 4 {
        return;
    }
    let heading = clip(HEADING, room);
    let title = clip(a.title, room);
    let cols = heading.chars().count().max(title.chars().count());
    let box_w = cols as f32 * pitch + 2.0 * pad;
    let box_h = 19.0 * cell + 2.0 * pad;
    let x0 = ((w - box_w) * 0.5).floor();
    let y0 = 6.0 * cell;
    if y0 + box_h > h {
        return;
    }
    frame(out, x0, y0, box_w, box_h, cell);
    text(out, x0 + pad, y0 + pad, cell, &heading, WHITE);
    text(out, x0 + pad, y0 + pad + 11.0 * cell, cell, &title, GOLD);
}

fn write_whole(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut partial = path.as_os_str().to_owned();
    partial.push(".tmp");
    let partial = PathBuf::from(partial);
    std::fs::write(&partial, text)?;
    std::fs::rename(&partial, path)
}

/// Where a game called `game` keeps its files for this user: `Application Support` on
/// macOS, `%APPDATA%` on Windows, `$XDG_DATA_HOME` or `~/.local/share` elsewhere.
/// `None` if the environment does not say where home is.
pub fn data_dir(game: &str) -> Option<PathBuf> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    let base = if cfg!(target_os = "macos") {
        var("HOME")?.join("Library").join("Application Support")
    } else if cfg!(target_os = "windows") {
        var("APPDATA")?
    } else {
        match var("XDG_DATA_HOME") {
            Some(dir) => dir,
            None => var("HOME")?.join(".local").join("share"),
        }
    };
    Some(base.join(game))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn farm() -> Achievements {
        let mut a = Achievements::default();
        a.define(Achievement::new("first_cut", "First Cut", "Cut your first wheat", "wheat", 1.0));
        a.define(Achievement::new("reaper", "Reaper", "Cut 1000 wheat", "wheat", 1000.0));
        a.define(Achievement::new("settled", "Settling In", "Play for 5 minutes", PLAY_SECONDS, 300.0).shown_per(60.0));
        a
    }

    fn temp_file(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("voxel-achievements-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir.join("nested").join("achievements.txt")
    }

    #[test]
    fn a_counter_reaching_its_goal_unlocks_every_achievement_that_watches_it() {
        let mut a = farm();
        assert_eq!(a.unlocked_count(), 0);
        a.add("wheat", 1.0);
        assert!(a.is_unlocked("first_cut") && !a.is_unlocked("reaper"));
        a.add("wheat", 998.0);
        assert!(!a.is_unlocked("reaper"));
        a.add("wheat", 5.0);
        assert!(a.is_unlocked("reaper"));
        assert_eq!((a.unlocked_count(), a.get("wheat")), (2, 1004.0));
    }

    #[test]
    fn counters_only_go_up() {
        let mut a = farm();
        a.add("wheat", -5.0);
        a.add("wheat", f64::NAN);
        a.add("wheat", f64::INFINITY);
        assert_eq!(a.get("wheat"), 0.0);
        assert_eq!(a.get("never mentioned"), 0.0);
        assert_eq!(a.unlocked_count(), 0);
    }

    #[test]
    fn banners_show_one_at_a_time_for_four_seconds_each() {
        let mut a = farm();
        assert!(a.banner().is_none());
        a.add("wheat", 2000.0);
        assert_eq!(a.banner().unwrap().id, "first_cut");
        a.step(BANNER_SECONDS - 0.5, false);
        assert_eq!(a.banner().unwrap().id, "first_cut");
        a.step(1.0, false);
        assert_eq!(a.banner().unwrap().id, "reaper");
        a.step(BANNER_SECONDS + 0.1, false);
        assert!(a.banner().is_none());
        // A banner waits behind the open panel and shows once it closes.
        a.add(PLAY_SECONDS, 300.0);
        a.step(0.1, true);
        a.step(BANNER_SECONDS * 3.0, false);
        assert_eq!(a.banner().unwrap().id, "settled");
        let panel = a.overlay_rects(1280, 720);
        a.step(0.1, true);
        assert_ne!(a.overlay_rects(1280, 720), panel);
        a.step(BANNER_SECONDS, false);
        assert!(a.banner().is_none());
        // Unlocking again is not possible, so no banner comes back.
        a.add("wheat", 2000.0);
        assert!(a.banner().is_none());
    }

    #[test]
    fn play_time_is_counted_by_the_step_and_shown_in_minutes() {
        let mut a = farm();
        for _ in 0..150 {
            a.step(1.0, false);
        }
        let settled = a.list()[2].clone();
        assert_eq!(a.progress(&settled), (2, 5));
        for _ in 0..150 {
            a.step(1.0, false);
        }
        assert!(a.is_unlocked("settled"));
        // Never shown past the goal.
        a.step(6000.0, false);
        assert_eq!(a.progress(&settled), (5, 5));
    }

    #[test]
    fn nothing_happens_without_declared_achievements() {
        let mut a = Achievements::default();
        a.step(10.0, true);
        assert!(!a.open);
        assert_eq!(a.get(PLAY_SECONDS), 0.0);
        assert!(a.overlay_rects(1280, 720).is_empty());
    }

    #[test]
    fn the_key_opens_and_closes_the_panel() {
        let mut a = farm();
        assert!(a.overlay_rects(1280, 720).is_empty());
        a.step(0.016, true);
        assert!(a.open);
        assert!(!a.overlay_rects(1280, 720).is_empty());
        a.step(0.016, false);
        assert!(a.open);
        a.step(0.016, true);
        assert!(!a.open && a.overlay_rects(1280, 720).is_empty());
    }

    #[test]
    fn panel_and_banner_stay_on_screen_on_whole_pixels_at_any_window_size() {
        let mut a = farm();
        for i in 0..40 {
            // More rows than any window holds, with long texts.
            let id: &'static str = Box::leak(format!("extra{i}").into_boxed_str());
            a.define(Achievement::new(id, "A Rather Long Achievement Title", "With a description that goes on for much longer than the panel is wide, on purpose", "wheat", 500.0));
        }
        a.add("wheat", 3.0);
        a.open = true;
        for (w, h) in [(1280, 720), (720, 1280), (2560, 1080), (320, 200), (128, 128), (40, 30), (1, 1)] {
            let rects = a.overlay_rects(w, h);
            if w >= 320 {
                assert!(rects.len() > 50, "{w}x{h}: nothing drawn");
            }
            for r in rects {
                assert!(r.w > 0.0 && r.h > 0.0, "{w}x{h}: empty {r:?}");
                assert!(r.x >= 0.0 && r.y >= 0.0, "{w}x{h}: {r:?}");
                assert!(r.x + r.w <= w as f32 && r.y + r.h <= h as f32, "{w}x{h}: {r:?}");
                for v in [r.x, r.y, r.w, r.h] {
                    assert_eq!(v, v.round(), "{w}x{h}: {r:?}");
                }
            }
        }
    }

    #[test]
    fn progress_survives_a_restart_and_banners_are_not_shown_again() {
        let path = temp_file("restart");
        let mut a = farm();
        a.save_to(&path);
        a.add("wheat", 40.0);
        a.step(1.0, false);
        a.save();
        assert!(path.exists());

        let mut b = farm();
        b.save_to(&path);
        assert_eq!(b.get("wheat"), 40.0);
        assert_eq!(b.get(PLAY_SECONDS), 1.0);
        assert!(b.is_unlocked("first_cut"));
        assert!(b.banner().is_none(), "an old unlock was announced again");
        std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap()).unwrap();
    }

    #[test]
    fn an_unlock_is_written_at_once_and_other_changes_within_ten_seconds() {
        let path = temp_file("timing");
        let mut a = farm();
        a.save_to(&path);
        assert!(!path.exists(), "nothing to save yet");
        a.add("wheat", 1.0);
        assert!(std::fs::read_to_string(&path).unwrap().contains("done first_cut"));
        a.add("wheat", 6.0);
        a.step(1.0, false);
        assert!(std::fs::read_to_string(&path).unwrap().contains("stat wheat 1\n"));
        a.step(SAVE_EVERY, false);
        assert!(std::fs::read_to_string(&path).unwrap().contains("stat wheat 7\n"));
        std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap()).unwrap();
    }

    #[test]
    fn a_missing_or_broken_file_is_a_fresh_start_and_unknown_names_are_kept() {
        let path = temp_file("broken");
        let mut a = farm();
        a.save_to(&path);
        assert_eq!(a.unlocked_count(), 0);

        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(
            &path,
            "garbage\nstat wheat lots\nstat wheat -4\nstat wheat NaN\nstat old_counter 12\ndone retired\nstat\n\u{0}\u{1}\n",
        )
        .unwrap();
        let mut b = farm();
        b.save_to(&path);
        assert_eq!((b.get("wheat"), b.unlocked_count()), (0.0, 0));
        assert_eq!(b.get("old_counter"), 12.0);
        b.add("wheat", 1.0);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("stat old_counter 12\n") && text.contains("done retired\n"), "{text}");
        std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap()).unwrap();
    }

    #[test]
    fn a_goal_already_met_by_saved_counters_unlocks_when_it_is_declared() {
        let mut a = Achievements::default();
        a.add("wheat", 50.0);
        a.define(Achievement::new("first_cut", "First Cut", "Cut your first wheat", "wheat", 1.0));
        assert!(a.is_unlocked("first_cut"));
        assert_eq!(a.banner().unwrap().id, "first_cut");
        // The same id twice is one achievement.
        a.define(Achievement::new("first_cut", "Again", "", "wheat", 1.0));
        assert_eq!(a.list().len(), 1);
    }

    #[test]
    fn a_save_that_cannot_be_written_does_not_stop_the_game() {
        // A file where the folder should be.
        let blocker = temp_file("blocked");
        std::fs::create_dir_all(blocker.parent().unwrap()).unwrap();
        std::fs::write(&blocker, "in the way").unwrap();
        let mut a = farm();
        a.save_to(blocker.join("achievements.txt"));
        a.add("wheat", 1.0);
        a.step(SAVE_EVERY + 1.0, false);
        assert!(a.is_unlocked("first_cut"));
        std::fs::remove_dir_all(blocker.parent().unwrap().parent().unwrap()).unwrap();
    }
}
