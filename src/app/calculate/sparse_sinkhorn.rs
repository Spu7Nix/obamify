use super::{heuristic, make_new_img};
use crate::app::calculate::GpuContext;
use crate::app::calculate::ProgressMsg;
use crate::app::calculate::util::{GenerationSettings, ProgressSink};
use crate::app::preset::{Preset, UnprocessedPreset};
use std::error::Error;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use wgpu::util::DeviceExt;

const BASE_CANDIDATE_COUNT: usize = 50;
const MAX_CANDIDATE_COUNT: usize = 1_000;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    node_count: u32,
    edge_count: u32,
    epsilon: f32,
    edge_group_width: u32,
}

pub fn process<S: ProgressSink>(
    unprocessed: UnprocessedPreset,
    settings: GenerationSettings,
    tx: &mut S,
    gpu: &GpuContext,
    cancel: Arc<AtomicBool>,
) -> Result<(), Box<dyn Error>> {
    let source_img = image::ImageBuffer::from_vec(
        unprocessed.width,
        unprocessed.height,
        unprocessed.source_img.clone(),
    )
    .ok_or("invalid source image dimensions")?;
    let (source, target, target_weights) = super::util::get_images(source_img, &settings)?;
    let side = settings.sidelen as usize;
    let node_count = side * side;
    let default_candidate_count = (BASE_CANDIDATE_COUNT * side * side / (64 * 64))
        .clamp(BASE_CANDIDATE_COUNT, MAX_CANDIDATE_COUNT);
    #[cfg(test)]
    let candidate_override = std::env::var("OBAMIFY_SINKHORN_CANDIDATE_COUNT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok());
    #[cfg(not(test))]
    let candidate_override = None;
    let candidate_count = (settings.sparse_sinkhorn_candidates != 0)
        .then_some(settings.sparse_sinkhorn_candidates)
        .or(candidate_override)
        .unwrap_or(default_candidate_count)
        .clamp(BASE_CANDIDATE_COUNT, MAX_CANDIDATE_COUNT);

    #[cfg(test)]
    let iteration_override = std::env::var("OBAMIFY_SINKHORN_ITERATIONS")
        .ok()
        .and_then(|value| value.parse::<u32>().ok());
    #[cfg(not(test))]
    let iteration_override = None;
    let iteration_count = iteration_override
        .unwrap_or(settings.sparse_sinkhorn_iterations)
        .clamp(1, 5_000);
    let spatial_radius = (side / 16).clamp(4, 16);
    let local_candidate_count = (2 * spatial_radius + 1).pow(2);
    let candidate_pool_limit = (candidate_count * 4)
        .max(256)
        .max(local_candidate_count + candidate_count);
    if source.len() != node_count || target.len() != node_count {
        return Err(
            "sparse Sinkhorn expects square, resolution-sized source and target images".into(),
        );
    }
    if cancel.load(Ordering::Relaxed) {
        tx.send(ProgressMsg::Cancelled);
        return Ok(());
    }

    profile_log(format!(
        "building sparse candidates resolution={} nodes={node_count}",
        settings.sidelen
    ));
    let (costs, columns, row_offsets, column_offsets, column_edges, epsilon) = build_sparse_graph(
        &source,
        &target,
        &target_weights,
        side,
        settings.proximity_importance,
        candidate_count,
        candidate_pool_limit,
        spatial_radius,
    );
    profile_log(format!(
        "candidate graph ready edges={} K={candidate_count} epsilon={epsilon:.1}",
        costs.len(),
    ));
    tx.send(ProgressMsg::Progress(0.05));

    let probabilities = run_sinkhorn(
        gpu,
        node_count,
        &costs,
        &columns,
        &row_offsets,
        &column_offsets,
        &column_edges,
        epsilon,
        candidate_count,
        iteration_count,
        &mut |fraction| tx.send(ProgressMsg::Progress(0.05 + fraction * 0.80)),
    )?;
    if cancel.load(Ordering::Relaxed) {
        tx.send(ProgressMsg::Cancelled);
        return Ok(());
    }
    tx.send(ProgressMsg::Progress(0.85));

    let assignments = round_sparse_transport(node_count, &columns, &row_offsets, &probabilities)?;
    let data = make_new_img(&source, &assignments, settings.sidelen);
    tx.send(ProgressMsg::UpdatePreview {
        width: settings.sidelen,
        height: settings.sidelen,
        data,
    });
    tx.send(ProgressMsg::Progress(1.0));
    tx.send(ProgressMsg::Done(Preset {
        inner: UnprocessedPreset {
            name: unprocessed.name,
            width: settings.sidelen,
            height: settings.sidelen,
            source_img: source.into_iter().flat_map(|(r, g, b)| [r, g, b]).collect(),
        },
        assignments,
    }));
    Ok(())
}

fn build_sparse_graph(
    source: &[(u8, u8, u8)],
    target: &[(u8, u8, u8)],
    target_weights: &[i64],
    side: usize,
    proximity_importance: i64,
    candidate_count: usize,
    candidate_pool_limit: usize,
    spatial_radius: usize,
) -> (Vec<f32>, Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>, f32) {
    let n = source.len();
    let mut buckets = vec![Vec::<usize>::new(); 4096];
    for (index, &rgb) in source.iter().enumerate() {
        buckets[bucket_index(rgb)].push(index);
    }

    let mut costs = Vec::with_capacity(n * candidate_count);
    let mut columns = Vec::with_capacity(n * candidate_count);
    let mut row_offsets = Vec::with_capacity(n + 1);
    let mut differences = Vec::with_capacity(n * candidate_count);
    let mut seen = vec![0u32; n];
    row_offsets.push(0);

    for row in 0..n {
        let x = row % side;
        let y = row / side;
        let mut pool = Vec::with_capacity(candidate_pool_limit);
        let marker = row as u32 + 1;
        let (r, g, b) = target[row];
        let center = ((r >> 4) as i32, (g >> 4) as i32, (b >> 4) as i32);
        for yy in y.saturating_sub(spatial_radius)..=(y + spatial_radius).min(side - 1) {
            for xx in x.saturating_sub(spatial_radius)..=(x + spatial_radius).min(side - 1) {
                add_candidate(
                    &mut pool,
                    &mut seen,
                    yy * side + xx,
                    marker,
                    candidate_pool_limit,
                );
            }
        }
        for radius in 0..16i32 {
            'buckets: for br in (center.0 - radius).max(0)..=(center.0 + radius).min(15) {
                for bg in (center.1 - radius).max(0)..=(center.1 + radius).min(15) {
                    for bb in (center.2 - radius).max(0)..=(center.2 + radius).min(15) {
                        if (br - center.0)
                            .abs()
                            .max((bg - center.1).abs())
                            .max((bb - center.2).abs())
                            != radius
                        {
                            continue;
                        }
                        let bucket =
                            &buckets[(br as usize) * 256 + (bg as usize) * 16 + bb as usize];
                        // Spread samples across large color bins instead of taking their
                        // first row-major entries, which biases high resolutions.
                        let sample_count = bucket.len().min(32);
                        for sample in 0..sample_count {
                            let bucket_index = if sample_count == 1 {
                                0
                            } else {
                                sample * (bucket.len() - 1) / (sample_count - 1)
                            };
                            add_candidate(
                                &mut pool,
                                &mut seen,
                                bucket[bucket_index],
                                marker,
                                candidate_pool_limit,
                            );
                            if pool.len() >= candidate_pool_limit {
                                break 'buckets;
                            }
                        }
                    }
                }
            }
            if pool.len() >= candidate_pool_limit {
                break;
            }
        }
        add_candidate(&mut pool, &mut seen, row, marker, candidate_pool_limit); // Keep an identity edge.

        let mut scored = pool
            .into_iter()
            .map(|col| {
                let cost = heuristic(
                    (x as u16, y as u16),
                    ((col % side) as u16, (col / side) as u16),
                    target[row],
                    source[col],
                    target_weights[row],
                    proximity_importance,
                );
                (cost, col)
            })
            .collect::<Vec<_>>();
        scored.sort_unstable_by_key(|&(cost, col)| (cost, col));
        let identity_cost = heuristic(
            (x as u16, y as u16),
            (x as u16, y as u16),
            target[row],
            source[row],
            target_weights[row],
            proximity_importance,
        );
        if scored
            .iter()
            .take(candidate_count)
            .any(|&(_, col)| col == row)
        {
            scored.truncate(candidate_count);
        } else {
            scored.truncate(candidate_count - 1);
            scored.push((identity_cost, row));
        }
        scored.sort_unstable_by_key(|&(cost, col)| (cost, col));
        let minimum = scored.first().map_or(0, |entry| entry.0);
        for (cost, col) in scored {
            costs.push(cost as f32);
            columns.push(col as u32);
            differences.push((cost - minimum).max(0) as f32);
        }
        row_offsets.push(columns.len() as u32);
    }

    let edge_count = columns.len();
    let mut column_lists = vec![Vec::<u32>::new(); n];
    for (edge, &col) in columns.iter().enumerate() {
        column_lists[col as usize].push(edge as u32);
    }
    let mut column_offsets = Vec::with_capacity(n + 1);
    let mut column_edges = Vec::with_capacity(edge_count);
    column_offsets.push(0);
    for edges in column_lists {
        column_edges.extend(edges);
        column_offsets.push(column_edges.len() as u32);
    }
    differences.sort_unstable_by(f32::total_cmp);
    let base_epsilon = differences
        .get(differences.len() / 2)
        .copied()
        .unwrap_or(1.0)
        .max(1.0);
    let epsilon_scale = std::env::var("OBAMIFY_SINKHORN_EPSILON_SCALE")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .unwrap_or(0.25)
        .clamp(0.05, 1.0);
    let epsilon = base_epsilon * epsilon_scale;
    (
        costs,
        columns,
        row_offsets,
        column_offsets,
        column_edges,
        epsilon,
    )
}

fn bucket_index((r, g, b): (u8, u8, u8)) -> usize {
    ((r >> 4) as usize) * 256 + ((g >> 4) as usize) * 16 + (b >> 4) as usize
}

fn add_candidate(
    pool: &mut Vec<usize>,
    seen: &mut [u32],
    index: usize,
    marker: u32,
    pool_limit: usize,
) {
    if pool.len() < pool_limit && seen[index] != marker {
        seen[index] = marker;
        pool.push(index);
    }
}

fn run_sinkhorn(
    gpu: &GpuContext,
    node_count: usize,
    costs: &[f32],
    columns: &[u32],
    row_offsets: &[u32],
    column_offsets: &[u32],
    column_edges: &[u32],
    epsilon: f32,
    candidate_count: usize,
    iterations: u32,
    progress: &mut dyn FnMut(f32),
) -> Result<Vec<f32>, Box<dyn Error>> {
    let device = &gpu.device;
    let iterations = iterations.clamp(1, 5_000);
    let edge_count = costs.len();
    if edge_count != node_count * candidate_count {
        return Err("sparse Sinkhorn candidate edge count does not match configured K".into());
    }
    let edge_groups = (edge_count as u32).div_ceil(64);
    let edge_group_width = edge_groups.min(65_535);
    let edge_group_height = edge_groups.div_ceil(edge_group_width);
    let params = Params {
        node_count: node_count as u32,
        edge_count: edge_count as u32,
        epsilon,
        edge_group_width,
    };
    let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sparse Sinkhorn parameters"),
        contents: bytemuck::bytes_of(&params),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let storage = |label, data: &[u8]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: data,
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let costs_buffer = storage("sparse Sinkhorn costs", bytemuck::cast_slice(costs));
    let columns_buffer = storage("sparse Sinkhorn columns", bytemuck::cast_slice(columns));
    let row_offsets_buffer = storage(
        "sparse Sinkhorn row offsets",
        bytemuck::cast_slice(row_offsets),
    );
    let column_offsets_buffer = storage(
        "sparse Sinkhorn column offsets",
        bytemuck::cast_slice(column_offsets),
    );
    let column_edges_buffer = storage(
        "sparse Sinkhorn column edges",
        bytemuck::cast_slice(column_edges),
    );
    let scale_bytes = (node_count * std::mem::size_of::<f32>()) as u64;
    let row_scale = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sparse Sinkhorn row scales"),
        size: scale_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let column_scale = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sparse Sinkhorn column scales"),
        size: scale_bytes,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let probability_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sparse Sinkhorn probabilities"),
        size: (edge_count * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sparse Sinkhorn readback"),
        size: (edge_count * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sparse Sinkhorn compute shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("sparse_sinkhorn.wgsl").into()),
    });
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sparse Sinkhorn bind group layout"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, true),
            storage_entry(6, false),
            storage_entry(7, false),
            storage_entry(8, false),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("sparse Sinkhorn pipeline layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let make_pipeline = |label, entry_point| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let initialize = make_pipeline("initialize Sinkhorn scales", "initialize");
    let normalize_rows = make_pipeline("normalize Sinkhorn rows", "normalize_rows");
    let normalize_columns = make_pipeline("normalize Sinkhorn columns", "normalize_columns");
    let write_probabilities = make_pipeline("write Sinkhorn probabilities", "write_probabilities");
    profile_log("GPU pipelines ready; starting Sinkhorn batches".to_owned());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sparse Sinkhorn bind group"),
        layout: &bind_group_layout,
        entries: &[
            binding(0, &params_buffer),
            binding(1, &costs_buffer),
            binding(2, &columns_buffer),
            binding(3, &row_offsets_buffer),
            binding(4, &column_offsets_buffer),
            binding(5, &column_edges_buffer),
            binding(6, &row_scale),
            binding(7, &column_scale),
            binding(8, &probability_buffer),
        ],
    });

    let groups = (node_count as u32).div_ceil(64);
    const ITERATIONS_PER_BATCH: u32 = 5;
    for batch_start in (0..iterations).step_by(ITERATIONS_PER_BATCH as usize) {
        let batch_started = std::time::Instant::now();
        let batch_end = (batch_start + ITERATIONS_PER_BATCH).min(iterations);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("sparse Sinkhorn encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("sparse Sinkhorn passes"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &bind_group, &[]);
            if batch_start == 0 {
                pass.set_pipeline(&initialize);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            for _ in batch_start..batch_end {
                pass.set_pipeline(&normalize_rows);
                pass.dispatch_workgroups(groups, 1, 1);
                pass.set_pipeline(&normalize_columns);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            if batch_end == iterations {
                pass.set_pipeline(&write_probabilities);
                pass.dispatch_workgroups(edge_group_width, edge_group_height, 1);
            }
        }
        if batch_end == iterations {
            encoder.copy_buffer_to_buffer(
                &probability_buffer,
                0,
                &readback,
                0,
                (edge_count * 4) as u64,
            );
        }
        gpu.queue.submit(Some(encoder.finish()));
        let _ = device.poll(wgpu::PollType::Wait);
        progress(batch_end as f32 / iterations as f32);
        if std::env::var_os("OBAMIFY_PROFILE").is_some() {
            log::info!(
                "OBAMIFY_PROFILE sinkhorn iterations={batch_end}/{iterations} batch_ms={:.1}",
                batch_started.elapsed().as_secs_f64() * 1000.0,
            );
        }
    }
    let slice = readback.slice(..);
    let (map_tx, map_rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = map_tx.send(result);
    });
    let _ = device.poll(wgpu::PollType::Wait);
    map_rx
        .recv()
        .map_err(|err| format!("waiting for GPU result readback failed: {err}"))?
        .map_err(|err| format!("GPU result readback failed: {err}"))?;
    let view = slice.get_mapped_range();
    let probabilities = bytemuck::cast_slice::<u8, f32>(&view).to_vec();
    drop(view);
    readback.unmap();
    let mut max_row_residual = 0.0f32;
    for row in 0..node_count {
        let sum = probabilities[row_offsets[row] as usize..row_offsets[row + 1] as usize]
            .iter()
            .sum::<f32>();
        max_row_residual = max_row_residual.max((sum - 1.0).abs());
    }
    let mut max_column_residual = 0.0f32;
    for col in 0..node_count {
        let start = column_offsets[col] as usize;
        let end = column_offsets[col + 1] as usize;
        let sum = column_edges[start..end]
            .iter()
            .map(|&edge| probabilities[edge as usize])
            .sum::<f32>();
        max_column_residual = max_column_residual.max((sum - 1.0).abs());
    }
    profile_log(format!(
        "marginal residual max_row={max_row_residual:.5} max_column={max_column_residual:.5}"
    ));
    Ok(probabilities)
}

fn profile_log(message: String) {
    if std::env::var_os("OBAMIFY_PROFILE").is_some() {
        #[cfg(test)]
        eprintln!("OBAMIFY_PROFILE sparse_sinkhorn {message}");
        log::info!("OBAMIFY_PROFILE sparse_sinkhorn {message}");
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn binding(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn round_sparse_transport(
    node_count: usize,
    columns: &[u32],
    row_offsets: &[u32],
    probabilities: &[f32],
) -> Result<Vec<usize>, Box<dyn Error>> {
    let mut ranked = Vec::with_capacity(node_count);
    let mut confidence = Vec::with_capacity(node_count);
    for row in 0..node_count {
        let start = row_offsets[row] as usize;
        let end = row_offsets[row + 1] as usize;
        let mut edges = (start..end)
            .map(|edge| (columns[edge] as usize, probabilities[edge] as f64))
            .collect::<Vec<_>>();
        edges.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        confidence.push(edges.first().map_or(0.0, |edge| edge.1));
        ranked.push(edges);
    }
    let mut order = (0..node_count).collect::<Vec<_>>();
    order.sort_unstable_by(|&a, &b| confidence[b].total_cmp(&confidence[a]));
    let max_probability = confidence.iter().copied().fold(0.0f64, f64::max);
    let target_epsilon = (max_probability * 1.0e-2).max(1.0e-8);
    let mut auction_epsilon = (max_probability * 0.1).max(target_epsilon);
    let mut prices = vec![0.0f64; node_count];
    let max_bids = node_count.saturating_mul(500);

    loop {
        let mut owner = vec![usize::MAX; node_count];
        let mut assigned = vec![usize::MAX; node_count];
        let mut queue = std::collections::VecDeque::with_capacity(node_count);
        queue.extend(order.iter().copied());
        let mut bids = 0usize;
        while let Some(row) = queue.pop_front() {
            if bids >= max_bids {
                return Err(format!(
                    "sparse assignment auction did not converge at epsilon {auction_epsilon:.3e} after {bids} bids"
                ).into());
            }
            let mut best_col = usize::MAX;
            let mut best_value = f64::NEG_INFINITY;
            let mut second_value = f64::NEG_INFINITY;
            for &(col, probability) in &ranked[row] {
                let value = probability - prices[col];
                if value > best_value {
                    second_value = best_value;
                    best_value = value;
                    best_col = col;
                } else if value > second_value {
                    second_value = value;
                }
            }
            if best_col == usize::MAX {
                return Err("sparse candidate graph has an empty row".into());
            }
            let bid = (best_value - second_value).max(0.0) + auction_epsilon;
            prices[best_col] += bid;
            let displaced = owner[best_col];
            owner[best_col] = row;
            assigned[row] = best_col;
            bids += 1;
            if displaced != usize::MAX {
                assigned[displaced] = usize::MAX;
                queue.push_back(displaced);
            }
        }

        if auction_epsilon <= target_epsilon {
            profile_log(format!(
                "rounding auction bids={bids} epsilon={auction_epsilon:.2e}"
            ));
            return Ok(assigned);
        }
        let next_epsilon = (auction_epsilon * 0.1).max(target_epsilon);
        let price_scale = next_epsilon / auction_epsilon;
        prices.iter_mut().for_each(|price| *price *= price_scale);
        auction_epsilon = next_epsilon;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a native WGPU adapter and OBAMIFY_SINKHORN_TEST_IMAGE"]
    fn run_sparse_sinkhorn_on_image() {
        let path = std::env::var("OBAMIFY_SINKHORN_TEST_IMAGE")
            .expect("set OBAMIFY_SINKHORN_TEST_IMAGE to an image path");
        let image = image::open(path)
            .expect("failed to open test image")
            .to_rgb8();
        let source_for_preview = image.clone();
        let (width, height) = image.dimensions();
        let input = UnprocessedPreset {
            name: "sinkhorn test".to_owned(),
            width,
            height,
            source_img: image.into_raw(),
        };

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::GL),
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .expect("no WGPU adapter found");
        eprintln!(
            "test adapter: {:?}; limits: {:?}",
            adapter.get_info(),
            adapter.limits()
        );
        let limits = adapter.limits();
        assert!(
            limits.max_storage_buffers_per_shader_stage >= 8,
            "adapter exposes only {} storage buffers per shader stage",
            limits.max_storage_buffers_per_shader_stage
        );
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sparse Sinkhorn test device"),
            required_features: wgpu::Features::default(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::default(),
            trace: wgpu::Trace::Off,
        }))
        .expect("failed to create test device");
        let gpu = GpuContext { device, queue };
        let mut settings =
            GenerationSettings::default(uuid::Uuid::new_v4(), "sinkhorn test".into());
        settings.algorithm = crate::app::calculate::util::Algorithm::SparseSinkhornGpu;
        settings.sidelen = std::env::var("OBAMIFY_SINKHORN_TEST_RESOLUTION")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(128);
        let resolution = settings.sidelen;
        let (source_pixels, target_pixels, target_weights) =
            super::super::util::get_images(source_for_preview, &settings).unwrap();
        let proximity_importance = settings.proximity_importance;
        let mut messages = Vec::new();
        process(
            input,
            settings,
            &mut |message| messages.push(message),
            &gpu,
            Arc::new(AtomicBool::new(false)),
        )
        .expect("sparse Sinkhorn failed");
        let preset = messages
            .iter()
            .find_map(|message| match message {
                ProgressMsg::Done(preset) => Some(preset),
                _ => None,
            })
            .expect("generation did not produce a preset");
        assert_eq!(
            preset.assignments.len(),
            resolution as usize * resolution as usize
        );
        let mut unique = preset.assignments.clone();
        unique.sort_unstable();
        assert!(
            unique.iter().copied().eq(0..unique.len()),
            "assignment is not one-to-one"
        );
        let total_cost = preset
            .assignments
            .iter()
            .enumerate()
            .map(|(row, &col)| {
                heuristic(
                    (
                        (row % resolution as usize) as u16,
                        (row / resolution as usize) as u16,
                    ),
                    (
                        (col % resolution as usize) as u16,
                        (col / resolution as usize) as u16,
                    ),
                    target_pixels[row],
                    source_pixels[col],
                    target_weights[row],
                    proximity_importance,
                )
            })
            .sum::<i64>();
        eprintln!("generation objective cost: {total_cost}");

        if let Ok(output_path) = std::env::var("OBAMIFY_SINKHORN_TEST_OUTPUT") {
            let pixels = make_new_img(&source_pixels, &preset.assignments, resolution);
            image::RgbImage::from_raw(resolution, resolution, pixels)
                .expect("invalid preview pixels")
                .save(output_path)
                .expect("failed to save preview image");
        }
    }
}
