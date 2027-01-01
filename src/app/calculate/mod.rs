#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, atomic::AtomicBool};
#[cfg(not(target_arch = "wasm32"))]
pub mod drawing_process;
pub mod util;

#[cfg(target_arch = "wasm32")]
pub mod worker;

#[cfg(not(target_arch = "wasm32"))]
mod gpu;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use gpu::adapter_name;

use crate::app::calculate::util::Algorithm;
use crate::app::{
    calculate::util::{GenerationSettings, ProgressSink},
    preset::{Preset, UnprocessedPreset},
};
use egui::ahash::AHasher;
use serde::{Deserialize, Serialize};

#[inline(always)]
fn heuristic(
    apos: (u16, u16),
    bpos: (u16, u16),
    a: (u8, u8, u8),
    b: (u8, u8, u8),
    color_weight: i64,
    spatial_weight: i64,
) -> i64 {
    let spatial = (apos.0 as i64 - bpos.0 as i64).pow(2) + (apos.1 as i64 - bpos.1 as i64).pow(2);
    let color = (a.0 as i64 - b.0 as i64).pow(2)
        + (a.1 as i64 - b.1 as i64).pow(2)
        + (a.2 as i64 - b.2 as i64).pow(2);
    color * color_weight + (spatial * spatial_weight).pow(2)
}

struct ImgDiffWeights<'a> {
    source: Vec<(u8, u8, u8)>,
    target: Vec<(u8, u8, u8)>,
    weights: Vec<i64>,
    sidelen: usize,
    settings: &'a GenerationSettings,
}

impl ImgDiffWeights<'_> {
    fn rows(&self) -> usize {
        self.target.len()
    }

    fn columns(&self) -> usize {
        self.source.len()
    }

    #[inline(always)]
    fn at(&self, row: usize, col: usize) -> i64 {
        let (x1, y1) = (row % self.sidelen, row / self.sidelen);
        let (x2, y2) = (col % self.sidelen, col / self.sidelen);
        let (r1, g1, b1) = self.target[row];
        let (r2, g2, b2) = self.source[col];
        let weight = self.weights[row];
        -heuristic(
            (x1 as u16, y1 as u16),
            (x2 as u16, y2 as u16),
            (r1, g1, b1),
            (r2, g2, b2),
            weight,
            self.settings.proximity_importance,
        )
    }
}

#[derive(Serialize, Deserialize)]
pub enum ProgressMsg {
    Progress(f32),
    UpdatePreview {
        width: u32,
        height: u32,
        data: Vec<u8>,
    },
    UpdateAssignments(Vec<usize>),
    Done(Preset),
    Fallback(String),
    Error(String),
    Cancelled,
}

macro_rules! check_cancel {
    ($flag:ident, $tx:ident) => {
        #[cfg(not(target_arch = "wasm32"))]
        if $flag.load(std::sync::atomic::Ordering::Relaxed) {
            $tx.send(ProgressMsg::Cancelled);
            return Ok(());
        }
    };
}

type FxIndexSet<K> = indexmap::IndexSet<K, std::hash::BuildHasherDefault<AHasher>>;

pub fn process_optimal<S: ProgressSink>(
    unprocessed: UnprocessedPreset,
    settings: GenerationSettings,
    tx: &mut S,
    #[cfg(not(target_arch = "wasm32"))] cancel: Arc<AtomicBool>,
) -> Result<(), Box<dyn std::error::Error>> {
    check_cancel!(cancel, tx);
    let source_img = image::ImageBuffer::from_vec(
        unprocessed.width,
        unprocessed.height,
        unprocessed.source_img,
    )
    .ok_or("Invalid source image dimensions")?;
    let (source_pixels, target_pixels, weights) = util::get_images(source_img, &settings)?;

    let weights = ImgDiffWeights {
        source: source_pixels.clone(),
        target: target_pixels,
        weights,
        sidelen: settings.sidelen as usize,
        settings: &settings,
    };

    // pathfinding::kuhn_munkres, inlined to allow for progress bar and cancelling
    let assignments = {
        // We call x the rows and y the columns. (nx, ny) is the size of the matrix.
        let nx = weights.rows();
        let ny = weights.columns();
        assert!(
            nx <= ny,
            "number of rows must not be larger than number of columns"
        );
        // xy represents matching for x, yz matching for y
        let mut xy: Vec<Option<usize>> = vec![None; nx];
        let mut yx: Vec<Option<usize>> = vec![None; ny];
        // Costs are negated, so zero is a feasible upper bound for every row.
        // The first slack reduction of each root tightens its label lazily.
        let mut lx = vec![0i64; nx];
        let mut ly: Vec<i64> = vec![0; ny];
        // s, augmenting, and slack will be reset every time they are reused. augmenting
        // contains Some(prev) when the corresponding node belongs to the augmenting path.
        let mut s = FxIndexSet::<usize>::default();
        let mut alternating = Vec::with_capacity(ny);
        let mut slack = vec![0; ny];
        let mut slackx = Vec::with_capacity(ny);
        for root in 0..nx {
            check_cancel!(cancel, tx);
            alternating.clear();
            alternating.resize(ny, None);
            // Find y such that the path is augmented. This will be set when breaking for the
            // loop below. Above the loop is some code to initialize the search.
            let mut y = {
                s.clear();
                s.insert(root);
                // Slack for a vertex y is, initially, the margin between the
                // sum of the labels of root and y, and the weight between root and y.
                // As we add x nodes to the alternating path, we update the slack to
                // represent the smallest margin between one of the x nodes and y.
                for y in 0..ny {
                    slack[y] = lx[root] + ly[y] - weights.at(root, y);
                }
                slackx.clear();
                slackx.resize(ny, root);
                Some(loop {
                    check_cancel!(cancel, tx);
                    let mut delta = i64::MAX;
                    let mut x = 0;
                    let mut y = 0;
                    // Select one of the smallest slack delta and its edge (x, y)
                    // for y not in the alternating path already.
                    for yy in 0..ny {
                        if alternating[yy].is_none() && slack[yy] < delta {
                            delta = slack[yy];
                            x = slackx[yy];
                            y = yy;
                        }
                    }
                    // If some slack has been found, remove it from x nodes in the
                    // alternating path, and add it to y nodes in the alternating path.
                    // The slack of y nodes outside the alternating path will be reduced
                    // by this minimal slack as well.
                    if delta > 0 {
                        for &x in &s {
                            lx[x] -= delta;
                        }
                        for y in 0..ny {
                            if alternating[y].is_some() {
                                ly[y] += delta;
                            } else {
                                slack[y] -= delta;
                            }
                        }
                    }
                    // Add (x, y) to the alternating path.
                    alternating[y] = Some(x);
                    if yx[y].is_none() {
                        // We have found an augmenting path.
                        break y;
                    }
                    // This y node had a predecessor, add it to the set of x nodes
                    // in the augmenting path.
                    let x = yx[y].unwrap();
                    s.insert(x);
                    // Update slack because of the added vertex in s might contain a
                    // greater slack than with previously inserted x nodes in the augmenting
                    // path.
                    for y in 0..ny {
                        if alternating[y].is_none() {
                            let alternate_slack = lx[x] + ly[y] - weights.at(x, y);
                            if slack[y] > alternate_slack {
                                slack[y] = alternate_slack;
                                slackx[y] = x;
                            }
                        }
                    }
                })
            };
            // Inverse edges along the augmenting path.
            while y.is_some() {
                let x = alternating[y.unwrap()].unwrap();
                let prec = xy[x];
                yx[y.unwrap()] = Some(x);
                xy[x] = y;
                y = prec;
            }
            if root % 100 == 0 {
                tx.send(ProgressMsg::Progress(root as f32 / nx as f32));

                let data = make_new_img(
                    &source_pixels,
                    &xy.iter().map(|a| a.unwrap_or(0)).collect::<Vec<_>>(),
                    settings.sidelen,
                );

                tx.send(ProgressMsg::UpdatePreview {
                    width: settings.sidelen,
                    height: settings.sidelen,
                    data,
                });
            }
        }
        xy.into_iter().map(Option::unwrap).collect::<Vec<_>>()
    };

    tx.send(ProgressMsg::Done(Preset {
        inner: UnprocessedPreset {
            name: unprocessed.name,
            width: settings.sidelen,
            height: settings.sidelen,
            source_img: source_pixels
                .into_iter()
                .flat_map(|(r, g, b)| [r, g, b])
                .collect(),
        },
        assignments,
    }));

    Ok(())
}

fn make_new_img(source_pixels: &[(u8, u8, u8)], assignments: &[usize], sidelen: u32) -> Vec<u8> {
    let mut img = vec![0; (sidelen * sidelen * 3) as usize];
    for (target_idx, source_idx) in assignments.iter().enumerate() {
        let (r, g, b) = source_pixels[*source_idx];
        let base = target_idx * 3;
        img[base] = r;
        img[base + 1] = g;
        img[base + 2] = b;
    }
    img
}

#[derive(Clone, Copy)]
struct Pixel {
    src_x: u16,
    src_y: u16,
    rgb: (u8, u8, u8),
    h: i64, // current heuristic value
}

impl Pixel {
    fn new(src_x: u16, src_y: u16, rgb: (u8, u8, u8), h: i64) -> Self {
        Self {
            src_x,
            src_y,
            rgb,
            h,
        }
    }

    fn update_heuristic(&mut self, new_h: i64) {
        self.h = new_h;
    }

    #[inline(always)]
    fn calc_heuristic(
        &self,
        target_pos: (u16, u16),
        target_col: (u8, u8, u8),
        weight: i64,
        proximity_importance: i64,
    ) -> i64 {
        heuristic(
            (self.src_x, self.src_y),
            target_pos,
            self.rgb,
            target_col,
            weight,
            proximity_importance,
        )
    }
}

const SWAPS_PER_GENERATION_PER_PIXEL: usize = 128;

pub fn process_genetic<S: ProgressSink>(
    unprocessed: UnprocessedPreset,
    settings: GenerationSettings,
    tx: &mut S,
    #[cfg(not(target_arch = "wasm32"))] cancel: Arc<AtomicBool>,
) -> Result<(), Box<dyn std::error::Error>> {
    check_cancel!(cancel, tx);
    let source_img = image::ImageBuffer::from_vec(
        unprocessed.width,
        unprocessed.height,
        unprocessed.source_img,
    )
    .ok_or("Invalid source image dimensions")?;
    let (source_pixels, target_pixels, weights) = util::get_images(source_img, &settings)?;

    let mut pixels = source_pixels
        .iter()
        .enumerate()
        .map(|(i, &(r, g, b))| {
            let x = (i as u32 % settings.sidelen) as u16;
            let y = (i as u32 / settings.sidelen) as u16;
            let mut p = Pixel::new(x, y, (r, g, b), 0);
            let h = p.calc_heuristic(
                (x, y),
                target_pixels[i],
                weights[i],
                settings.proximity_importance,
            );
            p.update_heuristic(h);
            p
        })
        .collect::<Vec<_>>();

    let mut rng = frand::Rand::with_seed(12345);
    let attempts = if settings.algorithm == Algorithm::Draft {
        8
    } else {
        SWAPS_PER_GENERATION_PER_PIXEL
    };
    let swaps_per_generation = attempts * pixels.len();

    let mut max_dist = settings.sidelen;
    loop {
        let mut swaps_made = 0;
        for _attempt in 0..swaps_per_generation {
            #[cfg(not(target_arch = "wasm32"))]
            if _attempt % 8192 == 0 {
                check_cancel!(cancel, tx);
            }
            let apos = rng.gen_range(0..pixels.len() as u32) as usize;
            let (ax, ay) = source_position(apos, settings.sidelen);
            let bx = (ax as i16 + rng.gen_range(-(max_dist as i16)..(max_dist as i16 + 1)))
                .clamp(0, settings.sidelen as i16 - 1) as u16;
            let by = (ay as i16 + rng.gen_range(-(max_dist as i16)..(max_dist as i16 + 1)))
                .clamp(0, settings.sidelen as i16 - 1) as u16;
            let bpos = by as usize * settings.sidelen as usize + bx as usize;

            let t_a = target_pixels[apos];
            let t_b = target_pixels[bpos];

            let a_on_b_h = pixels[apos].calc_heuristic(
                (bx, by),
                t_b,
                weights[bpos],
                settings.proximity_importance,
            );

            let b_on_a_h = pixels[bpos].calc_heuristic(
                (ax, ay),
                t_a,
                weights[apos],
                settings.proximity_importance,
            );

            let improvement_a = pixels[apos].h - b_on_a_h;
            let improvement_b = pixels[bpos].h - a_on_b_h;
            if improvement_a + improvement_b > 0 {
                // swap
                pixels.swap(apos, bpos);
                pixels[apos].update_heuristic(b_on_a_h);
                pixels[bpos].update_heuristic(a_on_b_h);
                swaps_made += 1;
            }
        }

        check_cancel!(cancel, tx);

        let assignments = pixels
            .iter()
            .map(|p| p.src_y as usize * settings.sidelen as usize + p.src_x as usize)
            .collect::<Vec<_>>();

        if max_dist < 4 && swaps_made < 10 {
            tx.send(ProgressMsg::Done(Preset {
                inner: UnprocessedPreset {
                    name: unprocessed.name,
                    width: settings.sidelen,
                    height: settings.sidelen,
                    source_img: source_pixels
                        .iter()
                        .flat_map(|(r, g, b)| [*r, *g, *b])
                        .collect(),
                },
                assignments,
            }));
            return Ok(());
        }
        let data = make_new_img(&source_pixels, &assignments, settings.sidelen);
        tx.send(ProgressMsg::UpdatePreview {
            width: settings.sidelen,
            height: settings.sidelen,
            data,
        });
        tx.send(ProgressMsg::Progress(
            1.0 - max_dist as f32 / settings.sidelen as f32,
        ));

        max_dist = (max_dist as f32 * 0.99).max(2.0) as u32;
    }
}

fn source_position(index: usize, side: u32) -> (u16, u16) {
    // At 512² only the individual coordinates fit in u16.
    let side = side as usize;
    ((index % side) as u16, (index / side) as u16)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn process<S: ProgressSink>(
    unprocessed: UnprocessedPreset,
    settings: GenerationSettings,
    tx: &mut S,
    cancel: Arc<AtomicBool>,
) -> Result<(), Box<dyn std::error::Error>> {
    check_cancel!(cancel, tx);
    match settings.algorithm {
        Algorithm::Optimal => process_optimal(unprocessed, settings, tx, cancel),
        Algorithm::Genetic | Algorithm::Draft => process_genetic(unprocessed, settings, tx, cancel),
        Algorithm::GpuFast | Algorithm::GpuQuality => {
            // Some graphics backends surface initialization or device errors as panics.
            // Keep the CPU input intact until the compute job has succeeded.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                gpu::solve(
                    &unprocessed,
                    &settings,
                    tx,
                    &cancel,
                    settings.algorithm == Algorithm::GpuQuality,
                )
            }))
            .unwrap_or_else(|_| Err("GPU initialization or computation failed".into()));
            if let Err(reason) = result {
                check_cancel!(cancel, tx);
                log::warn!("Falling back to CPU Fast: {reason}");
                tx.send(ProgressMsg::Fallback(reason));
                tx.send(ProgressMsg::Progress(0.0));
                return process_genetic(unprocessed, settings, tx, cancel);
            }
            Ok(())
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub fn process<S: ProgressSink>(
    unprocessed: UnprocessedPreset,
    settings: GenerationSettings,
    tx: &mut S,
) -> Result<(), Box<dyn std::error::Error>> {
    match settings.algorithm {
        Algorithm::Optimal => process_optimal(unprocessed, settings, tx),
        Algorithm::Genetic | Algorithm::Draft => process_genetic(unprocessed, settings, tx),
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    fn fixture(side: u32, algorithm: Algorithm) -> (UnprocessedPreset, GenerationSettings) {
        let image = image::RgbImage::from_fn(side, side, |x, y| {
            image::Rgb([x as u8, y as u8, (x ^ y) as u8])
        });
        let mut settings = GenerationSettings::default(uuid::Uuid::nil(), "test".into());
        settings.algorithm = algorithm;
        settings.sidelen = side;
        settings.proximity_importance = 0;
        settings.set_raw_target(image::imageops::rotate180(&image));
        (
            UnprocessedPreset {
                name: "fixture".into(),
                width: side,
                height: side,
                source_img: image.into_raw(),
            },
            settings,
        )
    }

    #[test]
    fn large_grid_indices_round_trip() {
        for side in [257, 511, 512] {
            for i in [0, 65535, 65536, side * side - 1] {
                let (x, y) = source_position(i as usize, side);
                assert_eq!(y as u32 * side + x as u32, i);
            }
        }
    }

    #[test]
    fn optimal_recovers_a_zero_cost_permutation() {
        let (src, settings) = fixture(7, Algorithm::Optimal);
        let mut done = None;
        process(
            src,
            settings,
            &mut |m| {
                if let ProgressMsg::Done(p) = m {
                    done = Some(p)
                }
            },
            Arc::new(AtomicBool::new(false)),
        )
        .unwrap();
        assert_eq!(done.unwrap().assignments, (0..49).rev().collect::<Vec<_>>());
    }

    #[test]
    fn unsupported_gpu_input_falls_back_to_original_cpu_fast() {
        // A side below the compute kernel's limits triggers the real recovery path
        // without changing hardware or requiring a GPU on CI.
        let mut reference = None;
        for mode in [
            Algorithm::Genetic,
            Algorithm::GpuFast,
            Algorithm::GpuQuality,
        ] {
            let (src, settings) = fixture(8, mode);
            let mut messages = Vec::new();
            process(
                src,
                settings,
                &mut |m| messages.push(m),
                Arc::new(AtomicBool::new(false)),
            )
            .unwrap();
            assert_eq!(
                matches!(messages.first(), Some(ProgressMsg::Fallback(_))),
                mode != Algorithm::Genetic
            );
            let Some(ProgressMsg::Done(p)) = messages.pop() else {
                panic!("missing output")
            };
            assert!(p.is_valid());
            if let Some(expected) = &reference {
                assert_eq!(expected, &p.assignments);
            } else {
                reference = Some(p.assignments);
            }
        }
    }

    #[test]
    fn cpu_modes_cancel_after_first_progress_without_completing() {
        for mode in [Algorithm::Optimal, Algorithm::Draft, Algorithm::Genetic] {
            let (src, settings) = fixture(32, mode);
            let flag = Arc::new(AtomicBool::new(false));
            let mut cancelled = false;
            process(
                src,
                settings,
                &mut |m| match m {
                    ProgressMsg::Progress(_) => flag.store(true, Ordering::Relaxed),
                    ProgressMsg::Cancelled => cancelled = true,
                    ProgressMsg::Done(_) => panic!("cancelled job completed"),
                    _ => (),
                },
                flag.clone(),
            )
            .unwrap();
            assert!(cancelled);
        }
    }
}
