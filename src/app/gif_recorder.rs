#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::{
    borrow::Cow,
    io::{self, Write},
    sync::mpsc::{self, Receiver, TryRecvError},
};

use color_quant::NeuQuant;

use crate::{ObamifyApp, app::SeedColor};

pub const GIF_RESOLUTIONS: [u32; 5] = [256, 400, 512, 720, 1024];
#[cfg(not(target_arch = "wasm32"))]
pub const GIF_MAX_MIB: usize = 256;
#[cfg(target_arch = "wasm32")]
pub const GIF_MAX_MIB: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GifSettings {
    pub resolution: u32,
    pub fps: u32,
    pub duration: f32,
    pub fit_motion: bool,
}

impl Default for GifSettings {
    fn default() -> Self {
        Self {
            resolution: 400,
            fps: 12,
            duration: 10.0,
            fit_motion: true,
        }
    }
}

impl GifSettings {
    pub fn normalized(mut self) -> Self {
        if !GIF_RESOLUTIONS.contains(&self.resolution) {
            self.resolution = Self::default().resolution;
        }
        self.fps = self.fps.clamp(1, 60);
        self.duration = if self.duration.is_finite() {
            self.duration.clamp(1.0, 30.0)
        } else {
            Self::default().duration
        };
        self
    }

    pub fn total_frames(self) -> u32 {
        (self.duration * self.fps as f32).round().max(1.0) as u32
    }

    // Round absolute timestamps, so 12 fps can use both 8 and 9 centisecond
    // delays and 24 fps can alternate between 2 and 3 simulation updates.
    fn interval(self, index: u32, rate: u32) -> u32 {
        let count = self.total_frames();
        let ticks = (self.duration * rate as f32).round() as u32;
        let timestamp = |i| (ticks * i + count / 2) / count;
        timestamp(index + 1) - timestamp(index)
    }

    pub fn steps_after(self, index: u32) -> u32 {
        if !self.fit_motion {
            return self.interval(index, 60);
        }
        // Sample a full motion cycle over the requested number of frames.
        // Leave the last frame for the exact destination, even for short exports.
        let intervals = self.total_frames().saturating_sub(1).max(1);
        let tick = |i| (960 * i + intervals / 2) / intervals;
        tick(index + 1) - tick(index)
    }

    fn delay(self, index: u32) -> u16 {
        self.interval(index, 100) as u16
    }

    fn stride(self) -> u32 {
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        (self.resolution * 4).div_ceil(align) * align
    }

    fn buffer_size(self) -> usize {
        (self.stride() * self.resolution) as usize
    }
}

#[derive(Clone, Debug)]
pub enum GifStatus {
    None,
    Recording,
    #[cfg(not(target_arch = "wasm32"))]
    Complete(PathBuf),
    #[cfg(target_arch = "wasm32")]
    Saving,
    #[cfg(target_arch = "wasm32")]
    Complete,
    Error(String),
}

// Limit compressed bytes, including the trailer. On failure discard the
// recording rather than offering an incomplete file as a successful export.
#[derive(Default)]
struct Output(Vec<u8>);

impl Write for Output {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if data.len() > GIF_MAX_MIB * 1024 * 1024 - self.0.len() {
            return Err(io::Error::other(format!(
                "GIF exceeds {GIF_MAX_MIB} MiB. Reduce resolution, frame rate or duration."
            )));
        }
        self.0.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct Compressor {
    settings: GifSettings,
    gif: gif::Encoder<Output>,
    palette: NeuQuant,
    indices: Vec<u8>,
    colors: egui::ahash::HashMap<[u8; 4], u8>,
}

impl Compressor {
    fn new(settings: GifSettings, rgba: &[u8]) -> Result<Self, String> {
        if rgba.is_empty() || rgba.len() % 4 != 0 {
            return Err("Missing or invalid GIF palette colors".into());
        }
        let palette = NeuQuant::new(1, 256, rgba);
        let side = settings.resolution as u16;
        let mut gif = gif::Encoder::new(Output::default(), side, side, &palette.color_map_rgb())
            .map_err(|e| e.to_string())?;
        gif.set_repeat(gif::Repeat::Infinite)
            .map_err(|e| e.to_string())?;
        // Every rendered cell keeps its source color. Quantize each distinct
        // seed only once, even when it covers thousands of output pixels.
        let mut colors = egui::ahash::HashMap::default();
        for p in rgba.chunks_exact(4) {
            colors
                .entry([p[0], p[1], p[2], p[3]])
                .or_insert_with(|| palette.index_of(p) as u8);
        }
        Ok(Self {
            settings,
            gif,
            palette,
            colors,
            indices: Vec::with_capacity((settings.resolution * settings.resolution) as usize),
        })
    }

    fn write_frame(&mut self, index: u32, rgba: &[u8]) -> Result<(), String> {
        let side = self.settings.resolution;
        if rgba.len() != self.settings.buffer_size() || index >= self.settings.total_frames() {
            return Err("Unexpected GIF frame dimensions or index".into());
        }
        self.indices.clear();
        for row in rgba.chunks_exact(self.settings.stride() as usize) {
            for p in row[..side as usize * 4].chunks_exact(4) {
                let key = [p[0], p[1], p[2], p[3]];
                let color = self
                    .colors
                    .get(&key)
                    .copied()
                    .unwrap_or_else(|| self.palette.index_of(p) as u8);
                self.indices.push(color);
            }
        }
        self.gif
            .write_frame(&gif::Frame {
                width: side as u16,
                height: side as u16,
                buffer: Cow::Borrowed(&self.indices),
                delay: self.settings.delay(index),
                ..Default::default()
            })
            .map_err(|e| e.to_string())
    }

    fn finish(self) -> Result<Vec<u8>, String> {
        self.gif
            .into_inner()
            .map(|bytes| bytes.0)
            .map_err(|e| e.to_string())
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct EncodedFrame {
    scratch: Vec<u8>,
    finished: Option<Vec<u8>>,
}

#[cfg(not(target_arch = "wasm32"))]
struct EncoderWorker {
    input: mpsc::SyncSender<Vec<u8>>,
    output: Receiver<Result<EncodedFrame, String>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl EncoderWorker {
    fn start(settings: GifSettings, colors: Vec<u8>) -> io::Result<Self> {
        let (input, frames) = mpsc::sync_channel::<Vec<u8>>(1);
        let (results, output) = mpsc::channel();
        std::thread::Builder::new()
            .name("gif-encoder".into())
            .spawn(move || {
                // Dropping either channel on cancel also discards pending work.
                let encode = || -> Result<(), String> {
                    let mut encoder = Compressor::new(settings, &colors)?;
                    for index in 0..settings.total_frames() {
                        let Ok(scratch) = frames.recv() else { break };
                        encoder.write_frame(index, &scratch)?;
                        if index + 1 == settings.total_frames() {
                            let finished = Some(encoder.finish()?);
                            let _ = results.send(Ok(EncodedFrame { scratch, finished }));
                            break;
                        }
                        if results
                            .send(Ok(EncodedFrame {
                                scratch,
                                finished: None,
                            }))
                            .is_err()
                        {
                            break;
                        }
                    }
                    Ok(())
                };
                if let Err(e) = encode() {
                    let _ = results.send(Err(e));
                }
            })?;
        Ok(Self { input, output })
    }
}

pub struct GifRecorder {
    pub id: u32,
    pub settings: GifSettings,
    pub status: GifStatus,
    pub frame_count: u32,
    buffer: Option<wgpu::Buffer>,
    mapping: Option<Receiver<Result<(), wgpu::BufferAsyncError>>>,
    scratch: Vec<u8>,
    finished: Option<Vec<u8>>,
    #[cfg(not(target_arch = "wasm32"))]
    worker: Option<EncoderWorker>,
    #[cfg(not(target_arch = "wasm32"))]
    encoding: bool,
    #[cfg(target_arch = "wasm32")]
    encoder: Option<Compressor>,
    #[cfg(target_arch = "wasm32")]
    save_result: Option<Receiver<GifStatus>>,
}

impl GifRecorder {
    pub fn new() -> Self {
        Self {
            id: 0,
            settings: GifSettings::default(),
            status: GifStatus::None,
            frame_count: 0,
            buffer: None,
            mapping: None,
            scratch: Vec::new(),
            finished: None,
            #[cfg(not(target_arch = "wasm32"))]
            worker: None,
            #[cfg(not(target_arch = "wasm32"))]
            encoding: false,
            #[cfg(target_arch = "wasm32")]
            encoder: None,
            #[cfg(target_arch = "wasm32")]
            save_result: None,
        }
    }

    pub fn is_recording(&self) -> bool {
        matches!(self.status, GifStatus::Recording)
    }

    pub fn not_recording(&self) -> bool {
        matches!(self.status, GifStatus::None)
    }

    pub fn init_encoder(
        &mut self,
        active_colors: &[SeedColor],
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.stop();
        self.settings = self.settings.normalized();
        if active_colors.is_empty() {
            return Err("Cannot record without any colors".into());
        }
        let colors = active_colors
            .iter()
            .flat_map(|s| s.rgba.map(|v| (v * 255.0).round() as u8))
            .collect::<Vec<_>>();
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.worker = Some(EncoderWorker::start(self.settings, colors)?);
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.encoder = Some(Compressor::new(self.settings, &colors)?);
        }
        self.status = GifStatus::Recording;
        Ok(())
    }

    pub fn no_inflight(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        if self.encoding {
            return false;
        }
        self.is_recording() && self.mapping.is_none() && !self.should_stop()
    }

    pub fn should_stop(&self) -> bool {
        self.frame_count >= self.settings.total_frames()
    }

    pub fn stop(&mut self) {
        *self = Self {
            id: self.id.wrapping_add(1),
            settings: self.settings,
            ..Self::new()
        };
    }

    pub fn try_write_frame(&mut self) -> Result<bool, Box<dyn std::error::Error>> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.encoding {
            let worker = self.worker.as_ref().ok_or("Missing GIF worker")?;
            let frame = match worker.output.try_recv() {
                Ok(result) => result?,
                Err(TryRecvError::Empty) => return Ok(false),
                Err(TryRecvError::Disconnected) => return Err("GIF encoder stopped".into()),
            };
            self.scratch = frame.scratch;
            self.finished = frame.finished;
            self.encoding = false;
            self.frame_count += 1;
            return Ok(true);
        }

        let Some(mapping) = &self.mapping else {
            return Ok(false);
        };
        let result = mapping.try_recv();
        if matches!(result, Err(TryRecvError::Empty)) {
            return Ok(false);
        }
        self.mapping = None;
        result
            .map_err(|_| "GIF readback was interrupted")?
            .map_err(|e| format!("GIF readback failed: {e}"))?;
        let buffer = self.buffer.as_ref().ok_or("Missing GIF readback buffer")?;
        self.scratch.clear();
        self.scratch
            .extend_from_slice(&buffer.slice(..).get_mapped_range());
        buffer.unmap();

        #[cfg(not(target_arch = "wasm32"))]
        {
            let worker = self.worker.as_ref().ok_or("Missing GIF worker")?;
            worker
                .input
                .try_send(std::mem::take(&mut self.scratch))
                .map_err(|_| "GIF encoder could not accept a frame")?;
            self.encoding = true;
            Ok(false)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let encoder = self.encoder.as_mut().ok_or("Missing GIF encoder")?;
            encoder.write_frame(self.frame_count, &self.scratch)?;
            self.frame_count += 1;
            if self.should_stop() {
                self.finished = Some(self.encoder.take().ok_or("Missing GIF encoder")?.finish()?);
            }
            Ok(true)
        }
    }

    pub fn finish(&mut self, name: String) -> bool {
        let Some(data) = self.finished.take() else {
            self.status = GifStatus::Error("GIF recording is incomplete".into());
            return true;
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let Some(path) = choose_gif_path(&name) else {
                return false;
            };
            self.status = save_file(path, &data);
        }
        #[cfg(target_arch = "wasm32")]
        {
            let (tx, rx) = mpsc::channel();
            self.save_result = Some(rx);
            self.status = GifStatus::Saving;
            wasm_bindgen_futures::spawn_local(async move {
                let handle = rfd::AsyncFileDialog::new()
                    .set_title("Recording complete!")
                    .set_file_name(format!("{name}.gif"))
                    .save_file()
                    .await;
                let status = match handle {
                    Some(handle) => match handle.write(&data).await {
                        Ok(()) => GifStatus::Complete,
                        Err(e) => GifStatus::Error(format!("Could not save GIF: {e}")),
                    },
                    // Complete also dismisses the web modal and restores the viewport.
                    None => GifStatus::Complete,
                };
                let _ = tx.send(status);
            });
        }
        true
    }

    #[cfg(target_arch = "wasm32")]
    pub fn poll_save(&mut self) {
        let Some(rx) = &self.save_result else { return };
        self.status = match rx.try_recv() {
            Ok(status) => status,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => GifStatus::Error("GIF save interrupted".into()),
        };
        self.save_result = None;
    }

    pub(crate) fn get_name(&self, name: String, reverse: bool) -> String {
        if reverse {
            format!("unobamify_{name}")
        } else {
            format!("obamify_{name}")
        }
    }

    fn capture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let side = self.settings.resolution;
        if !self.no_inflight() {
            return Err("Cannot queue a second GIF frame while a capture is pending".into());
        }
        if texture.width() != side
            || texture.height() != side
            || texture.format() != wgpu::TextureFormat::Rgba8Unorm
            || !texture.usage().contains(wgpu::TextureUsages::COPY_SRC)
        {
            return Err("GIF resolution or format does not match the render target".into());
        }
        let size = self.settings.buffer_size() as u64;
        let buffer = self.buffer.get_or_insert_with(|| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GIF readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        if buffer.size() != size {
            return Err("GIF settings changed while recording".into());
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Copy GIF frame"),
        });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.settings.stride()),
                    rows_per_image: Some(side),
                },
            },
            wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        let (tx, rx) = mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        self.mapping = Some(rx);
        Ok(())
    }
}

#[cfg(all(not(test), not(target_arch = "wasm32")))]
fn choose_gif_path(name: &str) -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_title("Save GIF")
        .add_filter("GIF", &["gif"])
        .set_file_name(format!("{name}.gif"))
        .save_file()
}

// Keep native UI tests off the desktop while exercising the real file writer.
#[cfg(all(test, not(target_arch = "wasm32")))]
fn choose_gif_path(_: &str) -> Option<PathBuf> {
    Some(std::env::temp_dir().join(format!("obamify-test-{}.gif", uuid::Uuid::new_v4())))
}

#[cfg(not(target_arch = "wasm32"))]
fn save_file(path: PathBuf, data: &[u8]) -> GifStatus {
    match std::fs::write(&path, data) {
        Ok(()) => GifStatus::Complete(path),
        Err(e) => GifStatus::Error(format!("Could not save {}: {e}", path.display())),
    }
}

impl ObamifyApp {
    pub fn get_color_image_data(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<(), Box<dyn std::error::Error>> {
        self.gif_recorder.capture(device, queue, &self.color_tex)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_are_bounded_and_timing_does_not_drift() {
        let bad = GifSettings {
            resolution: 0,
            fps: 0,
            duration: f32::NAN,
            fit_motion: false,
        }
        .normalized();
        assert_eq!(
            bad,
            GifSettings {
                fps: 1,
                fit_motion: false,
                ..GifSettings::default()
            }
        );
        let high = GifSettings {
            resolution: 1024,
            fps: 200,
            duration: 60.0,
            fit_motion: false,
        }
        .normalized();
        assert_eq!(high.total_frames(), 1800);
        for fps in 1..=60 {
            let s = GifSettings {
                fps,
                duration: 7.25,
                fit_motion: false,
                ..GifSettings::default()
            };
            let frames = 0..s.total_frames();
            assert!(frames.clone().all(|i| s.delay(i) > 0));
            assert_eq!(frames.clone().map(|i| s.delay(i) as u32).sum::<u32>(), 725);
            assert_eq!(frames.map(|i| s.steps_after(i)).sum::<u32>(), 435);
            let fit = GifSettings {
                fit_motion: true,
                ..s
            };
            assert_eq!(
                (0..fit.total_frames() - 1)
                    .map(|i| fit.steps_after(i))
                    .sum::<u32>(),
                960
            );
        }
    }

    #[test]
    fn map_errors_and_cancellation_do_not_poison_next_recording() {
        let mut r = GifRecorder::new();
        r.settings.resolution = 720;
        let (tx, rx) = mpsc::channel();
        r.mapping = Some(rx);
        tx.send(Err(wgpu::BufferAsyncError)).unwrap();
        assert!(r.try_write_frame().is_err());
        assert!(r.mapping.is_none());
        r.frame_count = r.settings.total_frames();
        r.finished = Some(vec![1, 2]);
        assert!(r.should_stop());
        r.stop();
        assert!(!r.should_stop());
        assert!(r.finished.is_none());
        assert_eq!(r.settings.resolution, 720);
        assert!(r.not_recording());
    }

    #[test]
    fn padded_frames_round_trip_with_expected_order_and_delay() {
        let s = GifSettings {
            resolution: 400,
            fps: 3,
            duration: 1.0,
            fit_motion: false,
        };
        let red = [255, 0, 0, 255];
        let blue = [0, 0, 255, 255];
        let samples = [red, blue].concat().repeat(128);
        let mut c = Compressor::new(s, &samples).unwrap();
        assert!(c.write_frame(0, &[1, 2]).is_err());
        let mut rgba = vec![0; s.buffer_size()];
        for (i, p) in [red, blue, red].into_iter().enumerate() {
            for row in rgba.chunks_exact_mut(s.stride() as usize) {
                for pixel in row[..400 * 4].chunks_exact_mut(4) {
                    pixel.copy_from_slice(&p);
                }
            }
            c.write_frame(i as u32, &rgba).unwrap();
        }
        let bytes = c.finish().unwrap();
        let mut decoder = gif::Decoder::new(bytes.as_slice()).unwrap();
        assert_eq!((decoder.width(), decoder.height()), (400, 400));
        let mut indices = Vec::new();
        for delay in [33, 34, 33] {
            let frame = decoder.read_next_frame().unwrap().unwrap();
            assert_eq!(frame.delay, delay);
            assert!(frame.buffer.iter().all(|p| *p == frame.buffer[0]));
            indices.push(frame.buffer[0]);
        }
        assert_ne!(indices[0], indices[1]);
        assert_eq!(indices[0], indices[2]);
        assert!(decoder.read_next_frame().unwrap().is_none());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn file_errors_are_reported() {
        // An empty path cannot create or overwrite a file.
        assert!(matches!(
            save_file(PathBuf::new(), &[]),
            GifStatus::Error(_)
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "requires a wgpu adapter"]
    fn gif_gpu_readback_reuses_buffer_and_keeps_distinct_frames() {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .unwrap();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let mut recorder = GifRecorder::new();
        recorder.settings = GifSettings {
            resolution: 400,
            fps: 2,
            duration: 1.0,
            fit_motion: false,
        };
        let colors = [
            SeedColor {
                rgba: [1.0, 0.0, 0.0, 1.0],
            },
            SeedColor {
                rgba: [0.0, 0.0, 1.0, 1.0],
            },
        ]
        .repeat(128);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Synthetic GIF frames"),
            size: wgpu::Extent3d {
                width: 400,
                height: 400,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        for _ in 0..2 {
            recorder.init_encoder(&colors).unwrap();
            let mut first_buffer = None;
            for rgba in [[255, 0, 0, 255], [0, 0, 255, 255]] {
                queue.write_texture(
                    texture.as_image_copy(),
                    &rgba.repeat(400 * 400),
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(1600),
                        rows_per_image: Some(400),
                    },
                    texture.size(),
                );
                recorder.capture(&device, &queue, &texture).unwrap();
                assert!(!recorder.no_inflight());
                if let Some(first) = &first_buffer {
                    assert_eq!(recorder.buffer.as_ref(), Some(first));
                } else {
                    first_buffer = recorder.buffer.clone();
                }
                device.poll(wgpu::PollType::Wait).unwrap();
                let start = std::time::Instant::now();
                while !recorder.try_write_frame().unwrap() {
                    assert!(start.elapsed().as_secs() < 5);
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            assert!(recorder.should_stop());
            let bytes = recorder.finished.take().unwrap();
            let mut options = gif::DecodeOptions::new();
            options.set_color_output(gif::ColorOutput::RGBA);
            let mut decoder = options.read_info(bytes.as_slice()).unwrap();
            let red = decoder.read_next_frame().unwrap().unwrap();
            assert!(red.buffer[0] > red.buffer[2]);
            let blue = decoder.read_next_frame().unwrap().unwrap();
            assert!(blue.buffer[2] > blue.buffer[0]);
            assert!(decoder.read_next_frame().unwrap().is_none());
            recorder.stop();
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_encoder_finishes_once_and_preserves_every_frame() {
        let s = GifSettings {
            resolution: 256,
            fps: 2,
            duration: 1.0,
            fit_motion: false,
        };
        let worker = EncoderWorker::start(s, [0, 128, 255, 255].repeat(256)).unwrap();
        for i in 0..2 {
            worker.input.send(vec![255; s.buffer_size()]).unwrap();
            let reply = worker
                .output
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap()
                .unwrap();
            assert_eq!(reply.finished.is_some(), i == 1);
            if let Some(bytes) = reply.finished {
                let mut decoder = gif::Decoder::new(bytes.as_slice()).unwrap();
                for _ in 0..2 {
                    assert_eq!(decoder.read_next_frame().unwrap().unwrap().delay, 50);
                }
                assert!(decoder.read_next_frame().unwrap().is_none());
            }
        }
    }
}
