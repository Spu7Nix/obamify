use std::mem;

use image::ImageBuffer;

use crate::app::{SeedColor, SeedPos, preset::Preset};

#[cfg(not(target_arch = "wasm32"))]
use crate::app::preset::UnprocessedPreset;

pub fn init_image(sidelen: u32, source: Preset) -> (u32, Vec<SeedPos>, Vec<SeedColor>, Sim) {
    let imgpath = image::ImageBuffer::from_vec(
        source.inner.width,
        source.inner.height,
        source.inner.source_img,
    )
    .unwrap();
    let assignments = source.assignments;

    let (seeds, colors, seeds_n) = init_colors(sidelen, imgpath);
    let mut sim = Sim::new(source.inner.name);
    sim.cells = vec![CellBody::new(0.0, 0.0, 0.0, 0.0, 0.0); seeds_n];

    sim.set_assignments(assignments, sidelen);
    for cell in &mut sim.cells {
        cell.dst_force = 0.13;
    }
    (seeds_n as u32, seeds, colors, sim)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn init_canvas(
    sidelen: u32,
    source: UnprocessedPreset,
) -> (u32, Vec<SeedPos>, Vec<SeedColor>, Sim) {
    use crate::app::calculate::drawing_process::DRAWING_CANVAS_SIZE;
    let imgpath =
        image::ImageBuffer::from_vec(source.width, source.height, source.source_img).unwrap();
    let assignments = (0..(DRAWING_CANVAS_SIZE * DRAWING_CANVAS_SIZE)).collect::<Vec<usize>>();

    let (seeds, colors, seeds_n) = init_colors(sidelen, imgpath);
    let mut sim = Sim::new(source.name);
    sim.cells = vec![CellBody::new(0.0, 0.0, 0.0, 0.0, 0.0); seeds_n];

    sim.set_assignments(assignments, sidelen);
    (seeds_n as u32, seeds, colors, sim)
}

fn init_colors(
    sidelen: u32,
    source: ImageBuffer<image::Rgb<u8>, Vec<u8>>,
) -> (Vec<SeedPos>, Vec<SeedColor>, usize) {
    let width = source.width() as usize;
    let height = source.height() as usize;

    assert_eq!(width, height);

    let seeds_n = width * height;
    let mut seeds = Vec::with_capacity(seeds_n);
    let mut colors = Vec::with_capacity(seeds_n);
    let pixelsize = sidelen as f32 / width as f32;

    for y in 0..width {
        for x in 0..width {
            let p = source.get_pixel(x as u32, y as u32);
            seeds.push(SeedPos {
                xy: [(x as f32 + 0.5) * pixelsize, (y as f32 + 0.5) * pixelsize],
            });
            colors.push(SeedColor {
                rgba: [
                    p[0] as f32 / 255.0,
                    p[1] as f32 / 255.0,
                    p[2] as f32 / 255.0,
                    1.0,
                ],
            });
        }
    }
    (seeds, colors, seeds_n)
}

#[derive(Clone, Copy)]
pub struct CellBody {
    srcx: f32,
    srcy: f32,
    dstx: f32,
    dsty: f32,

    velx: f32,
    vely: f32,

    accx: f32,
    accy: f32,
    // Weighted velocity totals are consumed after all pairs have been visited.
    alignment: [f32; 3],

    dst_force: f32,
    age: u32,
    stroke_id: u32,
}

const PERSONAL_SPACE: f32 = 0.95;
const MAX_VELOCITY: f32 = 6.0;
const ALIGNMENT_FACTOR: f32 = 0.8;
const QUIET_TICKS: u8 = 12;
const EMPTY: u32 = u32::MAX;

fn factor_curve(x: f32) -> f32 {
    (x * x * x).min(1000.0)
}

impl CellBody {
    fn new(srcx: f32, srcy: f32, dstx: f32, dsty: f32, dst_force: f32) -> Self {
        Self {
            srcx,
            srcy,
            dstx,
            dsty,
            dst_force,
            velx: 0.0,
            vely: 0.0,
            accx: 0.0,
            accy: 0.0,
            alignment: [0.0; 3],
            age: 0,
            stroke_id: 0,
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_age(&mut self, age: u32) {
        self.age = age;
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_dst_force(&mut self, force: f32) {
        self.dst_force = force;
    }
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_stroke_id(&mut self, stroke_id: u32) {
        self.stroke_id = stroke_id;
    }

    fn reset_motion(&mut self) {
        self.age = 0;
        self.velx = 0.0;
        self.vely = 0.0;
        self.accx = 0.0;
        self.accy = 0.0;
        self.alignment = [0.0; 3];
    }

    fn update(&mut self, pos: &mut SeedPos) {
        let [vx, vy, weight] = self.alignment;
        if weight > 0.0 {
            self.accx += (vx / weight - self.velx) * ALIGNMENT_FACTOR;
            self.accy += (vy / weight - self.vely) * ALIGNMENT_FACTOR;
            self.alignment = [0.0; 3];
        }
        self.velx += self.accx;
        self.vely += self.accy;

        self.accx = 0.0;
        self.accy = 0.0;

        self.velx *= 0.97;
        self.vely *= 0.97;

        pos.xy[0] += self.velx.clamp(-MAX_VELOCITY, MAX_VELOCITY);
        pos.xy[1] += self.vely.clamp(-MAX_VELOCITY, MAX_VELOCITY);

        self.age = self.age.saturating_add(1);
    }

    fn apply_dst_force(&mut self, pos: &SeedPos, sidelen: f32) {
        let elapsed = self.age as f32 / 60.0;
        let factor = if self.dst_force == 0.0 {
            0.1
        } else {
            factor_curve(elapsed * self.dst_force)
        };

        let dx = self.dstx - pos.xy[0];
        let dy = self.dsty - pos.xy[1];
        let dist = (dx * dx + dy * dy).sqrt();

        self.accx += (dx * dist * factor) / sidelen;
        self.accy += (dy * dist * factor) / sidelen;
    }

    fn interact(&mut self, other: &mut Self, dx: f32, dy: f32, dist: f32, space: f32) {
        // Coincident cells have no unit separation vector. Push them apart
        // along their source axis without feeding an infinite weight to alignment.
        let (fx, fy) = if dist <= f32::EPSILON {
            if self.srcx != other.srcx {
                (0.05 * (self.srcx - other.srcx).signum(), 0.0)
            } else {
                (0.0, 0.05 * (self.srcy - other.srcy).signum())
            }
        } else {
            let weight = (space - dist) / (space * dist);
            self.alignment[0] += other.velx * weight;
            self.alignment[1] += other.vely * weight;
            self.alignment[2] += weight;
            other.alignment[0] += self.velx * weight;
            other.alignment[1] += self.vely * weight;
            other.alignment[2] += weight;
            // Same-stroke attraction cancels 80% of repulsion.
            let scale = if self.stroke_id == other.stroke_id {
                0.2
            } else {
                1.0
            };
            (dx * weight * scale, dy * weight * scale)
        };
        self.accx += fx;
        self.accy += fy;
        other.accx -= fx;
        other.accy -= fy;
    }

    fn apply_wall_force(&mut self, pos: &SeedPos, sidelen: f32, pixel_size: f32) {
        let personal_space = pixel_size * PERSONAL_SPACE * 0.5;

        if pos.xy[0] < personal_space {
            self.accx += (personal_space - pos.xy[0]) / personal_space;
        } else if pos.xy[0] > sidelen - personal_space {
            self.accx -= (pos.xy[0] - (sidelen - personal_space)) / personal_space;
        }

        if pos.xy[1] < personal_space {
            self.accy += (personal_space - pos.xy[1]) / personal_space;
        } else if pos.xy[1] > sidelen - personal_space {
            self.accy -= (pos.xy[1] - (sidelen - personal_space)) / personal_space;
        }
    }
}

pub struct Sim {
    pub cells: Vec<CellBody>,
    name: String,
    reversed: bool,
    quiet_ticks: u8,
    heads: Vec<u32>,
    links: Vec<u32>,
}

impl Sim {
    pub fn new(name: String) -> Self {
        Self {
            cells: Vec::new(),
            name,
            reversed: false,
            quiet_ticks: 0,
            heads: Vec::new(),
            links: Vec::new(),
        }
    }

    pub fn name(&self) -> String {
        self.name.clone()
    }

    pub fn is_settled(&self) -> bool {
        self.quiet_ticks >= QUIET_TICKS
    }

    pub fn switch(&mut self) {
        for cell in &mut self.cells {
            mem::swap(&mut cell.srcx, &mut cell.dstx);
            mem::swap(&mut cell.srcy, &mut cell.dsty);
            cell.reset_motion();
        }
        self.quiet_ticks = 0;
        self.reversed = !self.reversed;
    }

    pub fn update(&mut self, positions: &mut [SeedPos], sidelen: u32) {
        if self.cells.is_empty() || self.cells.len() != positions.len() || sidelen == 0 {
            return;
        }

        // A one-cell border lets every bucket visit a full 3x3 neighbourhood
        // without excluding the outermost row or column. Each linked list
        // contains only earlier particles, so each pair is processed once.
        let width = self.cells.len().isqrt();
        let stride = width + 2;
        let pixel_size = sidelen as f32 / width as f32;
        let space = pixel_size * PERSONAL_SPACE;
        self.heads.resize(stride * stride, EMPTY);
        self.heads.fill(EMPTY);
        self.links.resize(self.cells.len(), EMPTY);

        for (i, pos) in positions.iter().enumerate() {
            let col = ((pos.xy[0] / pixel_size) as usize).min(width - 1);
            let row = ((pos.xy[1] / pixel_size) as usize).min(width - 1);
            let bucket = (row + 1) * stride + col + 1;
            let (previous, rest) = self.cells.split_at_mut(i);
            let cell = &mut rest[0];
            cell.apply_wall_force(pos, sidelen as f32, pixel_size);
            cell.apply_dst_force(pos, sidelen as f32);

            for center in [bucket - stride, bucket, bucket + stride] {
                for &head in &self.heads[center - 1..=center + 1] {
                    let mut index = head;
                    while index != EMPTY {
                        let j = index as usize;
                        let dx = pos.xy[0] - positions[j].xy[0];
                        let dy = pos.xy[1] - positions[j].xy[1];
                        let dist2 = dx * dx + dy * dy;
                        if dist2 < space * space {
                            cell.interact(&mut previous[j], dx, dy, dist2.sqrt(), space);
                        }
                        index = self.links[j];
                    }
                }
            }

            self.links[i] = self.heads[bucket];
            self.heads[bucket] = i as u32;
        }

        // Velocity alone can be zero at the slow start of a transformation.
        // Require proximity to every destination for several ticks too.
        let tolerance = (pixel_size * 0.1).min(0.25);
        let mut quiet = true;
        for (cell, pos) in self.cells.iter_mut().zip(positions.iter_mut()) {
            cell.update(pos);
            quiet = quiet
                && (cell.dstx - pos.xy[0]).abs() <= tolerance
                && (cell.dsty - pos.xy[1]).abs() <= tolerance
                && cell.velx.abs() < 0.02
                && cell.vely.abs() < 0.02;
        }
        self.quiet_ticks = if quiet {
            self.quiet_ticks.saturating_add(1)
        } else {
            0
        };
        if self.quiet_ticks == QUIET_TICKS {
            self.finish(positions);
        }
    }

    pub fn finish(&mut self, positions: &mut [SeedPos]) {
        self.quiet_ticks = QUIET_TICKS;
        for (cell, pos) in self.cells.iter_mut().zip(positions) {
            pos.xy = [cell.dstx, cell.dsty];
            cell.reset_motion();
        }
    }

    pub fn set_assignments(&mut self, assignments: Vec<usize>, sidelen: u32) {
        let n = self.cells.len();
        if n == 0 || assignments.len() != n || assignments.iter().any(|&i| i >= n) {
            return;
        }
        self.quiet_ticks = 0;
        let width = n.isqrt();
        let pixelsize = sidelen as f32 / width as f32;
        for (dst_idx, src_idx) in assignments.into_iter().enumerate() {
            let cell = &mut self.cells[src_idx];
            cell.srcx = ((src_idx % width) as f32 + 0.5) * pixelsize;
            cell.srcy = ((src_idx / width) as f32 + 0.5) * pixelsize;
            cell.dstx = ((dst_idx % width) as f32 + 0.5) * pixelsize;
            cell.dsty = ((dst_idx / width) as f32 + 0.5) * pixelsize;
        }
    }

    pub(crate) fn prepare_play(&mut self, positions: &mut [SeedPos], reverse: bool) {
        if self.reversed != reverse {
            self.switch();
        }
        self.quiet_ticks = 0;
        for (cell, pos) in self.cells.iter_mut().zip(positions) {
            pos.xy = [cell.srcx, cell.srcy];
            cell.reset_motion();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::preset::UnprocessedPreset;

    fn square(side: u32) -> (Vec<SeedPos>, Sim) {
        let count = (side * side) as usize;
        let p = Preset {
            inner: UnprocessedPreset {
                name: "test".into(),
                width: side,
                height: side,
                source_img: vec![0; count * 3],
            },
            assignments: (0..count).collect(),
        };
        let (_, seeds, _, sim) = init_image(2048, p);
        (seeds, sim)
    }

    #[test]
    fn exact_overlap_separates_without_nonfinite_coordinates() {
        let (mut seeds, mut sim) = square(4);
        seeds[6] = seeds[5];
        let center = seeds[5].xy[0];
        sim.update(&mut seeds, 2048);
        assert!(seeds[5].xy[0] < center && seeds[6].xy[0] > center);
        for _ in 0..30 {
            sim.update(&mut seeds, 2048);
            assert!(seeds.iter().all(|pos| pos.xy.iter().all(|v| v.is_finite())));
        }
    }

    #[test]
    fn mirrored_edge_pairs_feel_equal_and_opposite_forces() {
        for (a, b, axis, edge) in [
            (4, 5, 0, 512.0),
            (6, 7, 0, 1536.0),
            (1, 5, 1, 512.0),
            (9, 13, 1, 1536.0),
        ] {
            let (mut seeds, mut sim) = square(4);
            seeds[a].xy[axis] = edge - 1.0;
            seeds[b].xy[axis] = edge + 1.0;
            sim.update(&mut seeds, 2048);
            assert!(seeds[a].xy[axis] < edge - 1.0);
            assert!(seeds[b].xy[axis] > edge + 1.0);
            assert!((seeds[a].xy[axis] + seeds[b].xy[axis] - edge * 2.0).abs() < 0.001);
        }
    }

    #[test]
    fn replay_and_reverse_clear_residual_motion() {
        let (mut seeds, mut sim) = square(4);
        for _ in 0..QUIET_TICKS {
            sim.update(&mut seeds, 2048);
        }
        assert!(sim.is_settled());
        sim.set_assignments((0..16).rev().collect(), 2048);
        assert!(!sim.is_settled());
        for _ in 0..QUIET_TICKS {
            sim.update(&mut seeds, 2048);
        }
        assert!(!sim.is_settled());
        assert_ne!(sim.cells[0].velx, 0.0);
        sim.prepare_play(&mut seeds, false);
        assert_eq!(seeds[0].xy, [256.0; 2]);
        assert_eq!(sim.cells[0].velx, 0.0);
        sim.prepare_play(&mut seeds, true);
        assert_eq!(seeds[0].xy, [1792.0; 2]);
        assert_eq!(sim.cells[0].age, 0);
    }

    #[test]
    fn a_moving_permutation_reaches_exact_targets_before_idle() {
        let (mut seeds, mut sim) = square(16);
        sim.set_assignments((0..256).map(|i| (i + 50) % 256).collect(), 2048);
        for _ in 0..2000 {
            sim.update(&mut seeds, 2048);
            if sim.is_settled() {
                break;
            }
        }
        assert!(sim.is_settled());
        for (pos, cell) in seeds.iter().zip(&sim.cells) {
            assert_eq!(pos.xy, [cell.dstx, cell.dsty]);
        }
    }

    #[test]
    fn grid_storage_is_reused_at_512() {
        let (mut seeds, mut sim) = square(512);
        sim.update(&mut seeds, 2048);
        let storage = (sim.heads.as_ptr(), sim.links.as_ptr());
        sim.update(&mut seeds, 2048);
        assert_eq!(storage, (sim.heads.as_ptr(), sim.links.as_ptr()));
        assert_eq!(seeds[0].xy, [2.0; 2]);
        assert_eq!(seeds[512 * 512 - 1].xy, [2046.0; 2]);
    }
}
