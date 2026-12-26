//! One line of a benchmark report: a tag and its `key=value` fields in the order they were added.

use std::fmt::{self, Display};

/// A report line such as `BENCH frames=1621 seconds=20.0`. The keys and their order are read by
/// scripts and compared between runs, so `bench_keys.txt` pins them.
#[derive(Debug, Clone)]
pub struct BenchLine {
    tag: &'static str,
    fields: Vec<(&'static str, String)>,
}

impl BenchLine {
    pub fn new(tag: &'static str) -> Self {
        Self {
            tag,
            fields: Vec::new(),
        }
    }

    /// Adds a field. The value is written as it displays: a caller quotes a value with spaces.
    pub fn push(&mut self, key: &'static str, value: impl Display) -> &mut Self {
        self.fields.push((key, value.to_string()));
        self
    }

    #[cfg(test)]
    pub fn tag(&self) -> &'static str {
        self.tag
    }

    /// The keys in the order they were added.
    #[cfg(test)]
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.fields.iter().map(|(key, _)| *key)
    }
}

impl Display for BenchLine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.tag)?;
        for (key, value) in &self.fields {
            write!(f, " {key}={value}")?;
        }
        Ok(())
    }
}

/// `value` with a fixed number of decimals, for [`BenchLine::push`].
pub fn fixed(value: f64, decimals: usize) -> String {
    format!("{value:.decimals$}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_displays_its_tag_and_fields_in_order() {
        let mut line = BenchLine::new("BENCH");
        line.push("b", 1)
            .push("a", fixed(2.0, 3))
            .push("adapter", "\"two words\"")
            .push("none", fixed(f64::NAN, 1));
        assert_eq!(
            line.to_string(),
            "BENCH b=1 a=2.000 adapter=\"two words\" none=NaN"
        );
    }
}
