//! Native pixel assignment. Compute uses a separate device so a missing Vulkan
//! feature or a driver failure doesn't prevent the UI from rendering.
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};

use wgpu::util::DeviceExt;

use super::{
    ProgressMsg, make_new_img,
    util::{GenerationSettings, ProgressSink, get_images},
};
use crate::app::preset::{Preset, UnprocessedPreset};

const FAST: usize = 4096;
const REFINE: usize = 12288;
const BATCH: usize = 256;
const PREVIEW_INTERVAL: Duration = Duration::from_millis(100);

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Sweep {
    delta: [i32; 2],
    mask: [u32; 2],
    selected: u32,
    side: u32,
    proximity: u32,
    _pad: u32,
}

fn schedule(side: u32, proximity: u32, high_quality: bool) -> Vec<Sweep> {
    let mut seed = 742281u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    // Both modes have the exact same first phase. The second phase starts
    // from Fast's permutation and accepts only strict improvements.
    let refine = if high_quality { REFINE } else { 0 };
    let mut sweeps = Vec::with_capacity(FAST + refine);
    for steps in [FAST, refine] {
        for k in 0..steps {
            let radius = (side as f32 * 0.45)
                .powf(1.0 - k as f32 / steps as f32)
                .round() as i32;
            let range = (2 * radius + 1) as u32;
            let (dx, dy) = loop {
                let dx = (next() % range) as i32 - radius;
                let dy = (next() % range) as i32 - radius;
                if dx != 0 || dy != 0 {
                    break (dx, dy);
                }
            };
            // The lowest set bit of a nonzero offset toggles when it is
            // added, including negative offsets. Test the coordinate itself
            // so the rule works even when the width isn't a power of two.
            let mask = if dx != 0 && (dy == 0 || next() & 1 == 1) {
                [1 << dx.trailing_zeros(), 0]
            } else {
                [0, 1 << dy.trailing_zeros()]
            };
            sweeps.push(Sweep {
                delta: [dx, dy],
                mask,
                selected: (next() & 1) * (mask[0] | mask[1]),
                side,
                proximity,
                _pad: 0,
            });
        }
    }
    sweeps
}

struct Engine {
    name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    failure: Arc<OnceLock<String>>,
}

static ENGINE: OnceLock<Result<Engine, String>> = OnceLock::new();

pub(crate) fn adapter_name() -> Option<&'static str> {
    let engine = ENGINE.get()?.as_ref().ok()?;
    engine.check().ok()?;
    Some(&engine.name)
}

impl Engine {
    fn new() -> Result<Self, String> {
        let backends = wgpu::Backends::VULKAN;
        if !wgpu::Instance::enabled_backend_features().contains(backends) {
            return Err("Vulkan is unavailable in this build".into());
        }
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let mut adapters = instance.enumerate_adapters(backends);
        adapters.retain(|a| {
            a.get_info().device_type != wgpu::DeviceType::Cpu
                && a.features().contains(wgpu::Features::SHADER_INT64)
        });
        adapters.sort_by_key(|a| a.get_info().device_type != wgpu::DeviceType::DiscreteGpu);
        let mut error = "No Vulkan GPU supports 64-bit integer shaders".to_string();
        for adapter in adapters {
            let name = adapter.get_info().name;
            match Self::open(&adapter, &name) {
                Ok(engine) => return Ok(engine),
                Err(reason) => error = format!("{name}: {reason}"),
            }
        }
        Err(error)
    }

    fn open(adapter: &wgpu::Adapter, name: &str) -> Result<Self, String> {
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("assignment"),
            required_features: wgpu::Features::SHADER_INT64,
            ..Default::default()
        }))
        .map_err(|e| e.to_string())?;
        // Avoid wgpu's default panicking error handler. Poisoning only the
        // compute device lets this job and subsequent jobs fall back to CPU.
        let failure = Arc::new(OnceLock::new());
        let failed = Arc::clone(&failure);
        device.on_uncaptured_error(Box::new(move |e| {
            let _ = failed.set(format!("GPU compute error: {e}"));
        }));
        let lost = Arc::clone(&failure);
        device.set_device_lost_callback(move |_, message| {
            let _ = lost.set(format!("GPU device lost: {message}"));
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("assignment"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../shaders/assignment.wgsl").into()),
        });
        let entries = [0, 1, 2, 3].map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if binding == 3 {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage {
                        read_only: binding < 2,
                    }
                },
                has_dynamic_offset: binding == 3,
                min_binding_size: None,
            },
            count: None,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("assignment"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("assignment"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("assignment"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("improve"),
            compilation_options: Default::default(),
            cache: None,
        });
        let engine = Self {
            name: name.into(),
            device,
            queue,
            pipeline,
            layout,
            failure,
        };
        engine.check()?;
        log::info!("GPU assignment enabled on {name} via Vulkan");
        Ok(engine)
    }

    fn check(&self) -> Result<(), String> {
        match self.failure.get() {
            Some(reason) => Err(reason.clone()),
            None => Ok(()),
        }
    }

    fn upload<T: bytemuck::Pod>(&self, data: &[T], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("assignment data"),
                usage,
                contents: bytemuck::cast_slice(data),
            })
    }

    fn read_ids(&self, buffer: &wgpu::Buffer) -> Result<Vec<usize>, String> {
        let (tx, rx) = mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| e.to_string())?;
        self.check()?;
        rx.recv_timeout(Duration::from_secs(2))
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let result = {
            let view = buffer.slice(..).get_mapped_range();
            validate_ids(bytemuck::cast_slice(&view))
        };
        buffer.unmap();
        result
    }
}

// Reject incomplete or corrupt device output before it can index a preset.
fn validate_ids(raw: &[u32]) -> Result<Vec<usize>, String> {
    let mut seen = vec![false; raw.len()];
    let mut ids = Vec::with_capacity(raw.len());
    for &value in raw {
        let id = value as usize;
        if id >= seen.len() || seen[id] {
            return Err("Invalid GPU pixel assignment".into());
        }
        seen[id] = true;
        ids.push(id);
    }
    Ok(ids)
}

type Rgb = (u8, u8, u8);

struct Input<'a> {
    source: &'a [Rgb],
    target: &'a [Rgb],
    weights: &'a [i64],
}

impl Input<'_> {
    fn run(
        &self,
        gpu: &Engine,
        sweeps: &[Sweep],
        tx: &mut impl ProgressSink,
        cancel: &AtomicBool,
    ) -> Result<Option<Vec<usize>>, String> {
        use wgpu::BufferUsages as Usage;

        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        gpu.check()?;
        let n = sweeps[0].side;
        let src: Vec<_> = self
            .source
            .iter()
            .enumerate()
            .map(|(i, &(r, g, b))| {
                let i = i as u32;
                [u32::from_le_bytes([r, g, b, 0]), (i % n) | ((i / n) << 16)]
            })
            .collect();
        let dst: Vec<_> = self
            .target
            .iter()
            .zip(self.weights)
            .map(|(&(r, g, b), &w)| u32::from_le_bytes([r, g, b, w as u8]))
            .collect();
        let source = gpu.upload(&src, Usage::STORAGE);
        let target = gpu.upload(&dst, Usage::STORAGE);
        let ids = gpu.upload(
            &(0..n * n).collect::<Vec<_>>(),
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("assignment readback"),
            size: ids.size(),
            usage: Usage::MAP_READ | Usage::COPY_DST,
            mapped_at_creation: false,
        });

        // Reuse a single bind group and change only the uniform offset per pass.
        let stride = gpu
            .device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(size_of::<Sweep>() as u32);
        let mut bytes = vec![0u8; stride as usize * sweeps.len()];
        for (row, sweep) in bytes.chunks_exact_mut(stride as usize).zip(sweeps) {
            row[..size_of::<Sweep>()].copy_from_slice(bytemuck::bytes_of(sweep));
        }
        let params = gpu.upload(&bytes, Usage::UNIFORM);
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("assignment"),
            layout: &gpu.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: source.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: target.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: ids.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &params,
                        offset: 0,
                        size: wgpu::BufferSize::new(size_of::<Sweep>() as u64),
                    }),
                },
            ],
        });
        gpu.check()?;
        let mut last_preview = Instant::now();
        for start in (0..sweeps.len()).step_by(BATCH) {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let end = (start + BATCH).min(sweeps.len());
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&gpu.pipeline);
                for step in start..end {
                    pass.set_bind_group(0, &group, &[stride * step as u32]);
                    pass.dispatch_workgroups(n.div_ceil(16), n.div_ceil(8), 1);
                }
            }
            let sample = end == sweeps.len() || last_preview.elapsed() >= PREVIEW_INTERVAL;
            if sample {
                encoder.copy_buffer_to_buffer(&ids, 0, &readback, 0, ids.size());
            }
            let submission = gpu.queue.submit(Some(encoder.finish()));
            gpu.check()?;
            if sample {
                let output = gpu.read_ids(&readback)?;
                if cancel.load(Ordering::Relaxed) {
                    return Ok(None);
                }
                if end == sweeps.len() {
                    return Ok(Some(output));
                }
                tx.send(ProgressMsg::UpdatePreview {
                    width: n,
                    height: n,
                    data: make_new_img(self.source, &output, n),
                });
                tx.send(ProgressMsg::Progress(end as f32 / sweeps.len() as f32));
                last_preview = Instant::now();
            } else {
                // Bound outstanding work so cancel cannot leave an entire HQ
                // search queued ahead of the next job.
                gpu.device
                    .poll(wgpu::PollType::wait_for(submission))
                    .map_err(|e| e.to_string())?;
                gpu.check()?;
                // Indicate that setup finished even when the whole search
                // completes before the first preview is due.
                if start == 0 {
                    tx.send(ProgressMsg::Progress(end as f32 / sweeps.len() as f32));
                }
            }
        }
        Err("Missing GPU result".into())
    }
}

pub(super) fn solve<S: ProgressSink>(
    unprocessed: &UnprocessedPreset,
    settings: &GenerationSettings,
    tx: &mut S,
    cancel: &AtomicBool,
    high_quality: bool,
) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        tx.send(ProgressMsg::Cancelled);
        return Ok(());
    }
    let n = settings.sidelen;
    // With these bounds even the sum of two worst-case costs fits in i64.
    if !(64..=512).contains(&n) || !(0..=100).contains(&settings.proximity_importance) {
        return Err("Unsupported GPU resolution or proximity".into());
    }
    let gpu = ENGINE
        .get_or_init(Engine::new)
        .as_ref()
        .map_err(Clone::clone)?;
    gpu.check()?;
    let image = image::RgbImage::from_raw(
        unprocessed.width,
        unprocessed.height,
        unprocessed.source_img.clone(),
    )
    .ok_or("Invalid source image")?;
    let (source, target, weights) = get_images(image, settings).map_err(|e| e.to_string())?;
    let input = Input {
        source: &source,
        target: &target,
        weights: &weights,
    };
    let sweeps = schedule(n, settings.proximity_importance as u32, high_quality);
    match input.run(gpu, &sweeps, tx, cancel)? {
        Some(assignments) if !cancel.load(Ordering::Relaxed) => {
            tx.send(ProgressMsg::Done(Preset {
                inner: UnprocessedPreset {
                    name: unprocessed.name.clone(),
                    width: n,
                    height: n,
                    source_img: source.into_iter().flat_map(|(r, g, b)| [r, g, b]).collect(),
                },
                assignments,
            }));
        }
        _ => tx.send(ProgressMsg::Cancelled),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::calculate::heuristic;

    #[test]
    fn quality_extends_fast_and_each_translation_flips_one_selected_bit() {
        for n in [64, 65, 127, 128, 255, 256, 257, 511, 512] {
            let fast = schedule(n, 13, false);
            let quality = schedule(n, 13, true);
            assert_eq!(fast.len(), FAST);
            assert_eq!(quality.len(), FAST + REFINE);
            assert_eq!(fast, &quality[..FAST]);
            for sweep in quality {
                let [x, y] = sweep.mask;
                let bit = x | y;
                assert!(bit.is_power_of_two() && (x == 0 || y == 0));
                assert!(sweep.selected == 0 || sweep.selected == bit);
                let offset = sweep.delta[usize::from(x == 0)];
                assert_eq!(offset.trailing_zeros(), bit.trailing_zeros());
            }
        }
    }

    #[test]
    fn readback_requires_a_permutation_and_keeps_wide_indices() {
        assert!(validate_ids(&[1, 0, 0]).is_err());
        assert!(validate_ids(&[0, 2]).is_err());
        let reversed: Vec<_> = (0..512 * 512).rev().collect();
        let ids = validate_ids(&reversed).unwrap();
        assert_eq!(ids[0], 262143);
        assert_eq!(ids[262143], 0);
    }

    fn fixture(n: u32) -> (UnprocessedPreset, GenerationSettings) {
        let source = image::RgbImage::from_fn(n, n, |x, y| {
            image::Rgb([
                (x * 255 / n) as u8,
                (y * 255 / n) as u8,
                (((x * 12 / n) ^ (y * 12 / n)) * 17) as u8,
            ])
        });
        let target = image::RgbImage::from_fn(n, n, |x, y| {
            image::Rgb([
                ((n - 1 - y) * 255 / n) as u8,
                (x * 255 / n) as u8,
                (((y * 9 / n) ^ (x * 15 / n)) * 17) as u8,
            ])
        });
        let mut settings = GenerationSettings::default(uuid::Uuid::nil(), "synthetic".into());
        settings.sidelen = n;
        settings.proximity_importance = 1664 / n as i64;
        settings.set_raw_target(target);
        let preset = UnprocessedPreset {
            name: settings.name.clone(),
            width: n,
            height: n,
            source_img: source.into_raw(),
        };
        (preset, settings)
    }

    #[test]
    fn cancelled_jobs_do_not_require_a_gpu() {
        let (src, settings) = fixture(64);
        let mut messages = vec![];
        solve(
            &src,
            &settings,
            &mut |m| messages.push(m),
            &AtomicBool::new(true),
            true,
        )
        .unwrap();
        assert!(matches!(messages.as_slice(), [ProgressMsg::Cancelled]));
    }

    fn cost(input: &Input<'_>, sweep: &Sweep, i: usize, j: usize) -> i64 {
        let n = sweep.side as usize;
        let xy = |k: usize| ((k % n) as u16, (k / n) as u16);
        heuristic(
            xy(i),
            xy(j),
            input.target[i],
            input.source[j],
            input.weights[i],
            sweep.proximity as i64,
        )
    }

    // Independent sequential implementation, using the original CPU objective.
    fn reference(input: &Input<'_>, sweeps: &[Sweep]) -> Vec<usize> {
        let n = sweeps[0].side;
        let mut ids = (0..(n * n) as usize).collect::<Vec<_>>();
        for s in sweeps {
            let f = |i, j| cost(input, s, i, j);
            for i in 0..n * n {
                let (x, y) = (i % n, i / n);
                if (x & s.mask[0]) | (y & s.mask[1]) != s.selected {
                    continue;
                }
                let (x, y) = (x as i32 + s.delta[0], y as i32 + s.delta[1]);
                if !(0..n as i32).contains(&x) || !(0..n as i32).contains(&y) {
                    continue;
                }
                let (i, j) = (i as usize, (y as u32 * n + x as u32) as usize);
                let (a, b) = (ids[i], ids[j]);
                if f(i, b) + f(j, a) < f(i, a) + f(j, b) {
                    ids.swap(i, j);
                }
            }
        }
        ids
    }

    #[test]
    #[ignore = "requires Vulkan hardware with SHADER_INT64"]
    fn vulkan_solver() {
        let started = Instant::now();
        let gpu = ENGINE.get_or_init(Engine::new).as_ref().unwrap();
        println!("{} Vulkan setup {:?}", gpu.name, started.elapsed());
        let cancel = AtomicBool::new(false);
        for n in [64, 127, 128, 256, 511, 512] {
            let (src, settings) = fixture(n);
            let image = image::RgbImage::from_raw(n, n, src.source_img.clone()).unwrap();
            let (source, target, weights) = get_images(image, &settings).unwrap();
            let input = Input {
                source: &source,
                target: &target,
                weights: &weights,
            };
            if n == 127 {
                let varying = (0..n * n).map(|i| (i % 256) as i64).collect::<Vec<_>>();
                let weighted = Input {
                    weights: &varying,
                    ..input
                };
                for proximity in [0, 13, 100] {
                    let sweeps = schedule(n, proximity, false);
                    // A partial batch at medium distances exercises both
                    // accepted and rejected swaps even at high proximity.
                    let subset = &sweeps[FAST / 2..FAST / 2 + BATCH + 3];
                    let ids = weighted
                        .run(gpu, subset, &mut |_| (), &cancel)
                        .unwrap()
                        .unwrap();
                    assert_eq!(ids, reference(&weighted, subset));
                }
                let stop = AtomicBool::new(false);
                let mut cancelled = false;
                solve(
                    &src,
                    &settings,
                    &mut |msg| match msg {
                        ProgressMsg::Progress(_) => stop.store(true, Ordering::Relaxed),
                        ProgressMsg::Cancelled => cancelled = true,
                        ProgressMsg::Done(_) => panic!("cancelled job returned a preset"),
                        _ => (),
                    },
                    &stop,
                    true,
                )
                .unwrap();
                assert!(cancelled);
            }
            let sweep = schedule(n, settings.proximity_importance as u32, false)[0];
            let mut last_cost = (0..source.len())
                .map(|i| cost(&input, &sweep, i, i) as i128)
                .sum::<i128>();
            if n == 128 {
                let (cpu_src, mut cpu_settings) = fixture(n);
                cpu_settings.algorithm = super::super::Algorithm::Genetic;
                let mut out = None;
                let start = Instant::now();
                super::super::process_genetic(
                    cpu_src,
                    cpu_settings,
                    &mut |msg| {
                        if let ProgressMsg::Done(p) = msg {
                            assert!(out.replace(p).is_none());
                        }
                    },
                    Arc::new(AtomicBool::new(false)),
                )
                .unwrap();
                let elapsed = start.elapsed();
                let p = out.unwrap();
                let total: i128 = p
                    .assignments
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| cost(&input, &sweep, i, j) as i128)
                    .sum();
                println!("{n} x {n} CPU Fast {elapsed:?}, cost {total}");
            }
            for hq in [false, true] {
                let mut out = None;
                let start = Instant::now();
                solve(
                    &src,
                    &settings,
                    &mut |msg| {
                        if let ProgressMsg::Done(p) = msg {
                            assert!(out.replace(p).is_none());
                        }
                    },
                    &cancel,
                    hq,
                )
                .unwrap();
                let elapsed = start.elapsed();
                let p = out.unwrap();
                assert_eq!(p.assignments.len(), (n * n) as usize);
                assert_eq!(p.inner.source_img, src.source_img);
                let total: i128 = p
                    .assignments
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| cost(&input, &sweep, i, j) as i128)
                    .sum();
                println!("{n} x {n} HQ={hq} {elapsed:?}, cost {total}");
                assert!(total <= last_cost);
                // Match the synthetic gradient scores from the original audit.
                match (n, hq) {
                    (64, false) => assert_eq!(total, 27_783_622_878),
                    (128, false) => assert_eq!(total, 117_478_796_092),
                    (256, false) => assert_eq!(total, 484_578_059_598),
                    _ => (),
                }
                last_cost = total;
            }
        }
    }
}
