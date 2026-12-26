//! Text for markers in the world.

/// A distance in metres or kilometres, with fewer decimals the longer it is.
pub fn distance_text(m: f64) -> String {
    if m.abs() >= 10_000.0 {
        format!("{:.1} km", m / 1000.0)
    } else if m.abs() >= 1000.0 {
        format!("{:.2} km", m / 1000.0)
    } else {
        format!("{m:.0} m")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances_pick_their_unit() {
        assert_eq!(distance_text(12.4), "12 m");
        assert_eq!(distance_text(1234.0), "1.23 km");
        assert_eq!(distance_text(123_456.0), "123.5 km");
    }
}
