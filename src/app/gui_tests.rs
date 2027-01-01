use super::*;
use eframe::{CreationContext, Storage};
use egui_wgpu::RenderState;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

#[derive(Default)]
struct Memory(BTreeMap<String, String>);
impl Storage for Memory {
    fn get_string(&self, key: &str) -> Option<String> {
        self.0.get(key).cloned()
    }
    fn set_string(&mut self, key: &str, value: String) {
        self.0.insert(key.into(), value);
    }
    fn flush(&mut self) {}
}

fn images(n: u32) -> (SourceImg, SourceImg) {
    let a = SourceImg::from_fn(n, n, |x, y| {
        image::Rgb([(x * 255 / n) as u8, (y * 255 / n) as u8, 128])
    });
    let b = SourceImg::from_fn(n, n, |x, y| *a.get_pixel(n - 1 - x, n - 1 - y));
    (a, b)
}

fn tick(ctx: &egui::Context, frame: &mut Frame, app: &mut ObamifyApp) -> egui::FullOutput {
    tick_with_events(ctx, frame, app, Vec::new())
}

fn tick_with_events(
    ctx: &egui::Context,
    frame: &mut Frame,
    app: &mut ObamifyApp,
    events: Vec<egui::Event>,
) -> egui::FullOutput {
    let input = egui::RawInput {
        events,
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1024.0, 1024.0),
        )),
        ..Default::default()
    };
    let output = ctx.run(input, |ctx| app.update(ctx, frame));
    let rs = frame.wgpu_render_state.as_ref().unwrap();
    let mut renderer = rs.renderer.write();
    for (id, delta) in &output.textures_delta.set {
        renderer.update_texture(&rs.device, &rs.queue, *id, delta);
    }
    assert!(
        app.gui.error_message.is_none(),
        "{:?}",
        app.gui.error_message
    );
    output
}

fn click(ctx: &egui::Context, frame: &mut Frame, app: &mut ObamifyApp, label: &str) {
    let output = tick(ctx, frame, app);
    let pos = output
        .shapes
        .iter()
        .find_map(|s| match &s.shape {
            egui::Shape::Text(t) if t.galley.text() == label => Some(t.pos + t.galley.size() * 0.5),
            _ => None,
        })
        .unwrap_or_else(|| panic!("Missing button {label}"));
    for pressed in [true, false] {
        tick_with_events(
            ctx,
            frame,
            app,
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: Default::default(),
                },
            ],
        );
    }
}

#[test]
#[ignore = "uses the system GPU with in-memory synthetic images"]
fn headless_ui_lifecycle() {
    let ctx = egui::Context::default();
    let mut store = Memory::default();
    let (a, b) = images(127);
    let initial = Preset {
        inner: UnprocessedPreset {
            name: "Gradient".into(),
            width: 127,
            height: 127,
            source_img: a.clone().into_raw(),
        },
        assignments: (0..127 * 127).collect(),
    };
    eframe::set_value(&mut store, "presets", &vec![initial.clone()]);
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let rs = pollster::block_on(RenderState::create(
        &Default::default(),
        &instance,
        None,
        None,
        1,
        false,
    ))
    .unwrap();
    let mut cc = CreationContext::_new_kittest(ctx.clone());
    cc.storage = Some(&store);
    cc.wgpu_render_state = Some(rs.clone());
    let mut frame = Frame::_new_kittest();
    frame.wgpu_render_state = Some(rs.clone());
    let mut app = ObamifyApp::new(&cc);
    assert_eq!(app.sim.name(), "Gradient");
    assert_eq!(app.gui.algorithm, Algorithm::GpuFast);
    for _ in 0..15 {
        tick(&ctx, &mut frame, &mut app);
    }
    assert!(!app.gui.animate && !app.render_dirty);
    let id = app.egui_tex_id.unwrap();
    let mut settings = GenerationSettings::default(Uuid::new_v4(), "Test".into());
    settings.algorithm = Algorithm::GpuQuality;
    settings.sidelen = 127;
    settings.set_raw_target(b);
    app.gui.show_progress_modal(settings.id);
    app.job = Some(super::super::job::Job::start(&ctx, initial.inner, settings.clone()).unwrap());
    app.finish_job();
    assert!(app.job.is_none() && app.preview_image.is_none());
    app.gui.configuring_generation = Some((a, settings, Default::default()));
    for _ in 0..4 {
        tick(&ctx, &mut frame, &mut app);
    }
    screenshot(&ctx, &mut frame, &mut app, "settings");
    click(&ctx, &mut frame, &mut app, "Generate");
    assert!(app.gui.configuring_generation.is_none());
    assert!(app.job.is_some());
    let started = Instant::now();
    while app.job.is_some() {
        assert!(started.elapsed() < Duration::from_secs(30));
        tick(&ctx, &mut frame, &mut app);
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(app.gui.fallback.is_none(), "{:?}", app.gui.fallback);
    assert_eq!(app.gui.presets.len(), 2);
    assert_eq!(app.gui.current_preset, 1);
    assert_eq!(app.seed_count, 127 * 127);
    assert!(
        app.gui
            .last_run
            .as_ref()
            .unwrap()
            .contains("GPU High Quality")
    );
    click(&ctx, &mut frame, &mut app, "Export GIF…");
    assert!(app.gui.export_dialog);
    for _ in 0..4 {
        tick(&ctx, &mut frame, &mut app);
    }
    screenshot(&ctx, &mut frame, &mut app, "export");
    click(&ctx, &mut frame, &mut app, "Cancel");
    assert!(!app.gui.export_dialog);
    for n in [256, 400, 512, 720, 1024] {
        app.gif_recorder.settings.resolution = n;
        app.resize_textures(&rs.device, &rs.queue, (n, n));
        tick(&ctx, &mut frame, &mut app);
        assert_eq!(app.egui_tex_id, Some(id));
        assert_eq!(app.color_tex.width(), n);
        rs.device.poll(wgpu::PollType::Wait).unwrap();
    }
    click(&ctx, &mut frame, &mut app, "Export GIF…");
    for _ in 0..4 {
        tick(&ctx, &mut frame, &mut app);
    }
    click(&ctx, &mut frame, &mut app, "Record GIF");
    assert!(!app.gui.export_dialog && app.gif_recorder.is_recording());
    let timeout = Instant::now();
    while app.gif_recorder.frame_count < 2 {
        assert!(timeout.elapsed() < Duration::from_secs(10));
        assert!(
            app.gif_recorder.is_recording(),
            "{:?}",
            app.gif_recorder.status
        );
        tick(&ctx, &mut frame, &mut app);
        std::thread::sleep(Duration::from_millis(4));
    }
    click(&ctx, &mut frame, &mut app, "Cancel");
    assert!(app.gif_recorder.not_recording());
    tick(&ctx, &mut frame, &mut app);
    assert_eq!(app.size.0, super::super::DEFAULT_RESOLUTION);
    assert_eq!(app.egui_tex_id, Some(id));
    // Export again after cancelling. Only the native file chooser is stubbed.
    app.gif_recorder.settings.resolution = 400;
    app.gif_recorder.settings.duration = 1.0;
    app.gif_recorder.settings.fps = 3;
    click(&ctx, &mut frame, &mut app, "Export GIF…");
    for _ in 0..4 {
        tick(&ctx, &mut frame, &mut app);
    }
    click(&ctx, &mut frame, &mut app, "Record GIF");
    let timeout = Instant::now();
    while app.gif_recorder.is_recording() {
        assert!(timeout.elapsed() < Duration::from_secs(30));
        tick(&ctx, &mut frame, &mut app);
        std::thread::sleep(Duration::from_millis(2));
    }
    let GifStatus::Complete(path) = &app.gif_recorder.status else {
        panic!("Recording failed: {:?}", app.gif_recorder.status);
    };
    assert!(app.sim.is_settled());
    let data = std::fs::read(path).unwrap();
    std::fs::remove_file(path).unwrap();
    let mut gif = gif::Decoder::new(data.as_slice()).unwrap();
    assert_eq!((gif.width(), gif.height()), (400, 400));
    let mut frames = Vec::new();
    for delay in [33, 34, 33] {
        let frame = gif.read_next_frame().unwrap().unwrap();
        assert_eq!(frame.delay, delay);
        frames.push(frame.buffer.to_vec());
    }
    assert!(gif.read_next_frame().unwrap().is_none());
    assert!(frames[0] != frames[2]);
    for _ in 0..4 {
        tick(&ctx, &mut frame, &mut app);
    }
    click(&ctx, &mut frame, &mut app, "Close");
    assert!(app.gif_recorder.not_recording());
    assert_eq!(app.size.0, super::super::DEFAULT_RESOLUTION);
    assert_eq!(app.egui_tex_id, Some(id));
    app.save(&mut store);
    assert_eq!(
        eframe::get_value::<Algorithm>(&store, "algorithm"),
        Some(Algorithm::GpuQuality)
    );
    assert_eq!(
        eframe::get_value::<super::super::gif_recorder::GifSettings>(&store, "gif_settings"),
        Some(app.gif_recorder.settings)
    );
    rs.device.poll(wgpu::PollType::Wait).unwrap();
}

// Optional diagnostic frames from a synthetic in-memory preset.
fn screenshot(ctx: &egui::Context, frame: &mut Frame, app: &mut ObamifyApp, name: &str) {
    let Some(dir) = std::env::var_os("OBAMIFY_UI_CHECK") else {
        return;
    };
    let rs = frame.wgpu_render_state.as_ref().unwrap().clone();

    let mut output = tick(ctx, frame, app);
    for _ in 0..15 {
        output.append(tick(ctx, frame, app));
    }
    let screen = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [1024, 1024],
        pixels_per_point: output.pixels_per_point,
    };
    let primitives = ctx.tessellate(output.shapes, output.pixels_per_point);
    let mut renderer = rs.renderer.write();
    let tex = rs.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: 1024,
            height: 1024,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: rs.target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    let mut encoder = rs.device.create_command_encoder(&Default::default());
    let commands =
        renderer.update_buffers(&rs.device, &rs.queue, &mut encoder, &primitives, &screen);
    rs.queue.submit(commands);
    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });
        renderer.render(&mut pass.forget_lifetime(), &primitives, &screen);
    }
    let read = rs.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 1024 * 1024 * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &read,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4096),
                rows_per_image: None,
            },
        },
        tex.size(),
    );
    rs.queue.submit([encoder.finish()]);
    read.slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.unwrap());
    rs.device.poll(wgpu::PollType::Wait).unwrap();
    let data = read.slice(..).get_mapped_range();
    image::save_buffer(
        std::path::PathBuf::from(dir).join(format!("{name}.png")),
        &data,
        1024,
        1024,
        image::ColorType::Rgba8,
    )
    .unwrap();
}
