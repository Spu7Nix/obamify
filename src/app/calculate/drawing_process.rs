use std::{
    error::Error,
    sync::{
        Arc, RwLock,
        atomic::{AtomicU32, Ordering},
        mpsc::{SyncSender, TrySendError},
    },
    thread,
    time::{Duration, Instant},
};

use super::{GenerationSettings, ProgressMsg, heuristic};
use crate::app::{SeedColor, preset::UnprocessedPreset};

pub const DRAWING_CANVAS_SIZE: usize = 128;
const COUNT: usize = DRAWING_CANVAS_SIZE * DRAWING_CANVAS_SIZE;
const STROKE_REWARD: i64 = -10_000_000_000;

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PixelData {
    pub stroke_id: u32,
    pub last_edited: u32,
}

impl PixelData {
    pub(crate) fn init_canvas(frame_count: u32) -> Vec<Self> {
        vec![
            Self {
                stroke_id: 0,
                last_edited: frame_count,
            };
            COUNT
        ]
    }
}

fn xy(index: usize) -> (u16, u16) {
    (
        (index % DRAWING_CANVAS_SIZE) as u16,
        (index / DRAWING_CANVAS_SIZE) as u16,
    )
}

fn radius(frame: u32, last_edited: u32) -> i16 {
    let age = frame.saturating_sub(last_edited);
    (DRAWING_CANVAS_SIZE as f32 * 0.25 * 0.99_f32.powi((age / 30) as i32)).round() as i16
}

// The moving source at 'from' would displace the occupant of 'to'.
// Adjacent swaps must never count the moving source as its own neighbour.
fn stroke_reward(from: usize, to: usize, assignments: &[usize], data: &[PixelData]) -> i64 {
    let stroke = data[assignments[from]].stroke_id;
    if stroke == 0 {
        return 0;
    }
    let (x, y) = xy(to);
    for (dx, dy) in [(0, -1), (-1, 0), (1, 0), (0, 1)] {
        let nx = x as i16 + dx;
        let ny = y as i16 + dy;
        let valid = 0..DRAWING_CANVAS_SIZE as i16;
        if !valid.contains(&nx) || !valid.contains(&ny) {
            continue;
        }
        let adjacent = ny as usize * DRAWING_CANVAS_SIZE + nx as usize;
        let occupant = if adjacent == from { to } else { adjacent };
        if data[assignments[occupant]].stroke_id == stroke {
            return STROKE_REWARD;
        }
    }
    0
}

#[allow(clippy::too_many_arguments)]
pub fn drawing_process_genetic(
    source: UnprocessedPreset,
    settings: GenerationSettings,
    tx: SyncSender<ProgressMsg>,
    colors: Arc<RwLock<Vec<SeedColor>>>,
    pixel_data: Arc<RwLock<Vec<PixelData>>>,
    frame_count: Arc<AtomicU32>,
    my_id: u32,
    current_id: Arc<AtomicU32>,
) -> Result<(), Box<dyn Error>> {
    let cancelled = || current_id.load(Ordering::Acquire) != my_id;
    if cancelled() {
        return Ok(());
    }
    if settings.sidelen as usize != DRAWING_CANVAS_SIZE
        || source.width != settings.sidelen
        || source.height != settings.sidelen
    {
        return Err("Invalid drawing canvas dimensions".into());
    }
    let (target, weights) = settings.get_target()?;
    let target: Vec<_> = target.pixels().map(|p| (p[0], p[1], p[2])).collect();
    let mut assignments: Vec<_> = (0..COUNT).collect();
    let mut data = Vec::new();
    let mut rgb = Vec::with_capacity(COUNT);
    let mut radii = vec![0; COUNT];
    let mut rng = frand::Rand::with_seed(12345);
    let mut idle_batches = 3;
    let mut pending = false;
    while !cancelled() {
        let started = Instant::now();
        {
            // Keep the same lock order as the drawing UI. Hold the locks
            // only while reading a snapshot, never while optimizing.
            let palette = colors.read().map_err(|_| "Drawing palette unavailable")?;
            let metadata = pixel_data.read().map_err(|_| "Stroke data unavailable")?;
            if cancelled() {
                return Ok(());
            }
            if palette.len() != COUNT || metadata.len() != COUNT {
                return Err("Invalid drawing canvas data".into());
            }
            if *metadata != data {
                data.clone_from(&metadata);
                rgb.clear();
                rgb.extend(palette.iter().map(|c| {
                    let [r, g, b, _] = c.rgba.map(|v| (v * 255.0).round() as u8);
                    (r, g, b)
                }));
                if data.iter().any(|p| p.stroke_id != 0) {
                    idle_batches = 0;
                }
            }
        }

        if idle_batches < 3 {
            // Radii follow the original painted particles as the mapping changes.
            let frame = frame_count.load(Ordering::Acquire);
            for (r, pixel) in radii.iter_mut().zip(&data) {
                *r = radius(frame, pixel.last_edited);
            }

            let mut changed = false;
            for attempt in 0..COUNT * 8 {
                if attempt % 4096 == 0 && cancelled() {
                    return Ok(());
                }
                let a = rng.gen_range(0..COUNT as u32) as usize;
                let (ax, ay) = xy(a);
                let radius = radii[assignments[a]];
                if radius == 0 {
                    continue;
                }
                let mut sample = |v: u16| {
                    (v as i16 + rng.gen_range(-radius..radius + 1))
                        .clamp(0, DRAWING_CANVAS_SIZE as i16 - 1) as u16
                };
                let (bx, by) = (sample(ax), sample(ay));
                let b = by as usize * DRAWING_CANVAS_SIZE + bx as usize;
                if a == b || ax.abs_diff(bx).max(ay.abs_diff(by)) > radii[assignments[b]] as u16 {
                    continue;
                }

                // Both the painted colors and the neighbouring strokes can
                // change between swaps. Do not compare against stale costs.
                let cost = |from: usize, to: usize| {
                    let src = assignments[from];
                    heuristic(
                        xy(src),
                        xy(to),
                        rgb[src],
                        target[to],
                        weights[to],
                        settings.proximity_importance,
                    ) + stroke_reward(from, to, &assignments, &data)
                };
                if cost(a, b) + cost(b, a) < cost(a, a) + cost(b, b) {
                    assignments.swap(a, b);
                    changed = true;
                }
            }

            idle_batches = if changed { 0 } else { idle_batches + 1 };
            pending |= changed;
        }

        // If the UI is busy, keep the latest permutation for the next poll.
        // An obsolete worker should never block on a preview or cancellation.
        if pending && !cancelled() {
            match tx.try_send(ProgressMsg::UpdateAssignments(assignments.clone())) {
                Ok(()) => pending = false,
                Err(TrySendError::Full(_)) => (),
                Err(TrySendError::Disconnected(_)) => return Ok(()),
            }
        }
        let interval = if idle_batches >= 3 { 40 } else { 16 };
        thread::sleep(Duration::from_millis(interval).saturating_sub(started.elapsed()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_strokes_move_less_and_new_edits_do_not_underflow() {
        assert_eq!(radius(90, 91), radius(90, 90));
        assert!(radius(3000, 0) < radius(3000, 2999));
    }

    #[test]
    fn proposed_swaps_exclude_the_source_itself() {
        let assignments = (0..COUNT).collect::<Vec<_>>();
        let mut data = PixelData::init_canvas(0);
        data[0].stroke_id = 1;
        assert_eq!(stroke_reward(0, 1, &assignments, &data), 0);
        data[2].stroke_id = 1;
        assert_eq!(stroke_reward(0, 1, &assignments, &data), STROKE_REWARD);
    }

    #[test]
    fn painted_canvas_publishes_a_permutation_and_stops_cleanly() {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let current = Arc::new(AtomicU32::new(1));
        let worker_id = current.clone();
        let worker = thread::spawn(move || {
            let source = UnprocessedPreset {
                name: "stripes".into(),
                width: 128,
                height: 128,
                source_img: vec![0; COUNT * 3],
            };
            let mut settings = GenerationSettings::default(uuid::Uuid::nil(), "stripes".into());
            settings.proximity_importance = 0;
            settings.set_raw_target(image::RgbImage::from_fn(128, 128, |x, _| {
                image::Rgb([if x % 2 == 0 { 255 } else { 0 }; 3])
            }));
            let palette = (0..COUNT)
                .map(|i| SeedColor {
                    rgba: [(i % 2) as f32; 4],
                })
                .collect();
            let mut data = PixelData::init_canvas(0);
            for entry in &mut data {
                entry.stroke_id = 1;
            }
            drawing_process_genetic(
                source,
                settings,
                tx,
                Arc::new(RwLock::new(palette)),
                Arc::new(RwLock::new(data)),
                Arc::new(AtomicU32::new(0)),
                1,
                worker_id,
            )
            .unwrap();
        });
        let result = rx.recv_timeout(Duration::from_secs(5));
        current.store(2, Ordering::Release);
        drop(rx);
        worker.join().unwrap();
        let Ok(ProgressMsg::UpdateAssignments(mut ids)) = result else {
            panic!("Expected a drawing preview");
        };
        assert!(ids.iter().enumerate().any(|(i, &id)| i % 2 != id % 2));
        ids.sort_unstable();
        assert!(ids.into_iter().eq(0..COUNT));
    }

    #[test]
    fn already_cancelled_worker_ignores_full_channel() {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        assert!(tx.try_send(ProgressMsg::Cancelled).is_ok());
        let source = UnprocessedPreset {
            name: "test".into(),
            width: 128,
            height: 128,
            source_img: vec![0; COUNT * 3],
        };
        drawing_process_genetic(
            source,
            GenerationSettings::default(uuid::Uuid::nil(), "test".into()),
            tx,
            Arc::new(RwLock::new(Vec::new())),
            Arc::new(RwLock::new(Vec::new())),
            Arc::new(AtomicU32::new(0)),
            1,
            Arc::new(AtomicU32::new(2)),
        )
        .unwrap();
        assert!(matches!(rx.try_recv(), Ok(ProgressMsg::Cancelled)));
        assert!(rx.try_recv().is_err());
    }
}
