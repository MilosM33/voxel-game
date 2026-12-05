//! Keyboard and mouse state, as a game sees it during one update.

use std::collections::HashSet;

use glam::Vec2;
pub use winit::event::MouseButton;
pub use winit::keyboard::KeyCode;

#[derive(Default)]
pub struct Input {
    keys_down: HashSet<KeyCode>,
    keys_pressed: HashSet<KeyCode>,
    buttons_down: HashSet<MouseButton>,
    buttons_pressed: HashSet<MouseButton>,
    mouse_delta: Vec2,
    captured: bool,
}

impl Input {
    /// Whether the key is held.
    pub fn key_down(&self, key: KeyCode) -> bool {
        self.keys_down.contains(&key)
    }

    /// Whether the key went down since the last update. True for one update only.
    pub fn key_pressed(&self, key: KeyCode) -> bool {
        self.keys_pressed.contains(&key)
    }

    pub fn mouse_down(&self, button: MouseButton) -> bool {
        self.buttons_down.contains(&button)
    }

    pub fn mouse_pressed(&self, button: MouseButton) -> bool {
        self.buttons_pressed.contains(&button)
    }

    /// Mouse movement since the last update, in pixels. Zero unless the mouse is captured.
    pub fn mouse_delta(&self) -> Vec2 {
        self.mouse_delta
    }

    /// Whether the window has grabbed the mouse (after a click; Escape lets go).
    pub fn captured(&self) -> bool {
        self.captured
    }

    pub(crate) fn on_key(&mut self, key: KeyCode, down: bool) {
        if down {
            if self.keys_down.insert(key) {
                self.keys_pressed.insert(key);
            }
        } else {
            self.keys_down.remove(&key);
        }
    }

    pub(crate) fn on_mouse_button(&mut self, button: MouseButton, down: bool) {
        if down {
            if self.buttons_down.insert(button) {
                self.buttons_pressed.insert(button);
            }
        } else {
            self.buttons_down.remove(&button);
        }
    }

    pub(crate) fn on_mouse_motion(&mut self, delta: Vec2) {
        self.mouse_delta += delta;
    }

    pub(crate) fn set_captured(&mut self, captured: bool) {
        self.captured = captured;
    }

    /// Forgets everything held, e.g. when the window loses focus mid-keypress.
    pub(crate) fn release_all(&mut self) {
        self.keys_down.clear();
        self.buttons_down.clear();
    }

    /// Called after each update so "pressed" and the mouse delta are seen exactly once.
    pub(crate) fn end_update(&mut self) {
        self.keys_pressed.clear();
        self.buttons_pressed.clear();
        self.mouse_delta = Vec2::ZERO;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_pressed_only_once() {
        let mut i = Input::default();
        i.on_key(KeyCode::Space, true);
        assert!(i.key_pressed(KeyCode::Space) && i.key_down(KeyCode::Space));
        i.end_update();
        assert!(!i.key_pressed(KeyCode::Space) && i.key_down(KeyCode::Space));
        i.on_key(KeyCode::Space, true); // key repeat while held
        assert!(!i.key_pressed(KeyCode::Space));
        i.on_key(KeyCode::Space, false);
        assert!(!i.key_down(KeyCode::Space));
    }

    #[test]
    fn mouse_delta_accumulates_until_update_ends() {
        let mut i = Input::default();
        i.on_mouse_motion(Vec2::new(1.0, 2.0));
        i.on_mouse_motion(Vec2::new(3.0, 4.0));
        assert_eq!(i.mouse_delta(), Vec2::new(4.0, 6.0));
        i.end_update();
        assert_eq!(i.mouse_delta(), Vec2::ZERO);
    }

    #[test]
    fn mouse_buttons_track_like_keys() {
        let mut i = Input::default();
        i.on_mouse_button(MouseButton::Left, true);
        assert!(i.mouse_pressed(MouseButton::Left) && i.mouse_down(MouseButton::Left));
        i.end_update();
        assert!(!i.mouse_pressed(MouseButton::Left) && i.mouse_down(MouseButton::Left));
    }

    #[test]
    fn release_all_clears_held_state() {
        let mut i = Input::default();
        i.on_key(KeyCode::KeyW, true);
        i.on_mouse_button(MouseButton::Left, true);
        i.release_all();
        assert!(!i.key_down(KeyCode::KeyW) && !i.mouse_down(MouseButton::Left));
    }
}
