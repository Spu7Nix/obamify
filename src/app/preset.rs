use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct Preset {
    pub inner: UnprocessedPreset,
    pub assignments: Vec<usize>,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct UnprocessedPreset {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub source_img: Vec<u8>,
}

impl Preset {
    // Stored presets can come from older versions or incomplete writes.
    pub fn is_valid(&self) -> bool {
        let n = self.inner.width;
        if !(1..=512).contains(&n) || n != self.inner.height {
            return false;
        }
        let count = (n * n) as usize;
        if self.inner.source_img.len() != count * 3 || self.assignments.len() != count {
            return false;
        }
        let mut seen = vec![false; count];
        self.assignments
            .iter()
            .all(|&id| id < count && !std::mem::replace(&mut seen[id], true))
    }
}
