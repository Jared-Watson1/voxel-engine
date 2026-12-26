//! Waypoints (M2.5): named positions the player drops and cycles through.

use vx_core::WorldPos;

/// A named position. The frame travels with the position so M6 can add orbital and system
/// waypoints to the same list.
#[derive(Debug, Clone, PartialEq)]
pub struct Waypoint {
    pub name: String,
    pub position: WorldPos,
}

#[derive(Debug, Default, Clone)]
pub struct Waypoints {
    list: Vec<Waypoint>,
    active: Option<usize>,
    dropped: u32,
}

impl Waypoints {
    /// Adds a waypoint and makes it the active one.
    pub fn add(&mut self, name: impl Into<String>, position: WorldPos) {
        self.list.push(Waypoint {
            name: name.into(),
            position,
        });
        self.active = Some(self.list.len() - 1);
    }

    /// Moves the first waypoint of this name, if the player has kept it.
    pub fn follow(&mut self, name: &str, position: WorldPos) {
        if let Some(w) = self.list.iter_mut().find(|w| w.name == name) {
            w.position = position;
        }
    }

    /// Adds a numbered waypoint.
    pub fn drop_at(&mut self, position: WorldPos) {
        self.dropped += 1;
        self.add(format!("WP {}", self.dropped), position);
    }

    pub fn cycle(&mut self) {
        if self.list.is_empty() {
            self.active = None;
        } else {
            self.active = Some(self.active.map_or(0, |i| (i + 1) % self.list.len()));
        }
    }

    pub fn remove_active(&mut self) {
        if let Some(i) = self.active {
            self.list.remove(i);
            self.active = if self.list.is_empty() {
                None
            } else {
                Some(i.min(self.list.len() - 1))
            };
        }
    }

    pub fn active(&self) -> Option<usize> {
        self.active
    }

    pub fn iter(&self) -> impl Iterator<Item = &Waypoint> {
        self.list.iter()
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.list.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    #[test]
    fn waypoints_cycle_and_remove() {
        let mut w = Waypoints::default();
        assert_eq!(w.active(), None);
        w.add("Start", WorldPos::body_fixed(DVec3::X));
        w.drop_at(WorldPos::body_fixed(DVec3::Y));
        w.drop_at(WorldPos::body_fixed(DVec3::Z));
        assert_eq!(w.active(), Some(2));
        assert_eq!(w.iter().nth(2).map(|p| p.name.as_str()), Some("WP 2"));
        w.cycle();
        assert_eq!(w.active(), Some(0));
        w.remove_active();
        assert_eq!((w.len(), w.active()), (2, Some(0)));
        w.remove_active();
        w.remove_active();
        assert_eq!((w.len(), w.active()), (0, None));
        w.cycle();
        assert_eq!(w.active(), None);
    }
}
