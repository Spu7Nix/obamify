#[cfg(not(target_arch = "wasm32"))]
use super::DRAWING_ALPHA;

#[cfg(not(target_arch = "wasm32"))]
use super::GuiMode;
use super::ObamifyApp;
use super::gif_recorder::{GIF_MAX_MIB, GIF_RESOLUTIONS};
#[cfg(not(target_arch = "wasm32"))]
use crate::app::calculate;
use crate::app::calculate::ProgressMsg;
use crate::app::calculate::util::Algorithm;
use crate::app::calculate::util::CropScale;
use crate::app::calculate::util::GenerationSettings;
use crate::app::calculate::util::SourceImg;
use crate::app::gif_recorder::GifStatus;
use crate::app::preset::Preset;
use crate::app::preset::UnprocessedPreset;
use eframe::App;
use eframe::Frame;
use egui::Color32;
use egui::Modal;
use egui::TextureHandle;
use egui::Window;
use image::imageops;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::Ordering;
use uuid::Uuid;
mod options;

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "gui_tests.rs"]
mod tests;

#[derive(Default)]
struct GuiImageCache {
    source_preview: Option<egui::TextureHandle>,
    target_preview: Option<egui::TextureHandle>,
    overlap_preview: Option<egui::TextureHandle>,
    raw_target: Option<SourceImg>,
    crops: Option<(CropScale, CropScale)>,
}

pub(crate) struct GuiState {
    #[cfg(not(target_arch = "wasm32"))]
    pub last_mouse_pos: Option<(f32, f32)>,
    #[cfg(not(target_arch = "wasm32"))]
    pub drawing_color: [f32; 4],
    #[cfg(not(target_arch = "wasm32"))]
    mode: GuiMode,
    pub animate: bool,
    show_progress_modal: Option<Uuid>,
    last_progress: f32,
    pub algorithm: Algorithm,
    last_run: Option<String>,
    fallback: Option<String>,
    export_dialog: bool,
    steps_remaining: u32,
    #[cfg(target_arch = "wasm32")]
    pending_image: Option<std::sync::mpsc::Receiver<PendingImage>>,
    pub presets: Vec<Preset>,

    configuring_generation: Option<(SourceImg, GenerationSettings, GuiImageCache)>,
    saved_config: Option<(SourceImg, GenerationSettings)>,
    pub current_preset: usize,
    error_message: Option<String>,
}

impl GuiState {
    pub fn default(presets: Vec<Preset>, current_preset: usize) -> GuiState {
        GuiState {
            animate: true,
            presets,
            #[cfg(not(target_arch = "wasm32"))]
            mode: GuiMode::Transform,
            show_progress_modal: None,
            last_progress: 0.0,
            algorithm: Algorithm::MODES[0],
            last_run: None,
            fallback: None,
            export_dialog: false,
            steps_remaining: 0,
            #[cfg(target_arch = "wasm32")]
            pending_image: None,
            #[cfg(not(target_arch = "wasm32"))]
            last_mouse_pos: None,
            #[cfg(not(target_arch = "wasm32"))]
            drawing_color: [0.0, 0.0, 0.0, DRAWING_ALPHA],

            configuring_generation: None,
            saved_config: None,
            current_preset,
            error_message: None,
        }
    }

    fn show_progress_modal(&mut self, id: Uuid) {
        self.last_progress = 0.0;
        self.fallback = None;
        self.last_run = None;
        self.show_progress_modal = Some(id);
        #[cfg(target_arch = "wasm32")]
        hide_icons();
    }

    fn hide_progress_modal(&mut self) {
        self.show_progress_modal = None;
        #[cfg(target_arch = "wasm32")]
        show_icons();
    }

    fn show_error(&mut self, msg: String) {
        self.error_message = Some(msg);
    }

    fn hide_error(&mut self) {
        self.error_message = None;
    }
}

#[cfg(target_arch = "wasm32")]
fn show_icons() {
    use wasm_bindgen::JsCast;
    // show .bottom-left-icons class after processing
    if let Some(document) = web_sys::window().and_then(|w| w.document()) {
        if let Some(icons) = document.query_selector(".bottom-left-icons").ok().flatten() {
            let _ = icons
                .dyn_ref::<web_sys::HtmlElement>()
                .map(|e| e.style().set_property("display", "flex"));
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn hide_icons() {
    use wasm_bindgen::JsCast;
    // hide .bottom-left-icons class while processing
    if let Some(document) = web_sys::window().and_then(|w| w.document()) {
        if let Some(icons) = document.query_selector(".bottom-left-icons").ok().flatten() {
            let _ = icons
                .dyn_ref::<web_sys::HtmlElement>()
                .map(|e| e.style().set_property("display", "none"));
        }
    }
}

#[cfg(target_arch = "wasm32")]
type PendingImage = Box<dyn FnOnce(&mut ObamifyApp)>;

impl ObamifyApp {
    fn finish_job(&mut self) {
        self.job = None;
        self.preview_image = None;
        self.gui.hide_progress_modal();
    }

    fn poll_generation(&mut self, ctx: &egui::Context, rs: &egui_wgpu::RenderState) {
        let Some(job) = self.job.as_ref() else { return };
        for msg in job.drain() {
            match msg {
                ProgressMsg::Done(preset) => {
                    self.finish_job();
                    if !preset.is_valid() {
                        self.gui
                            .show_error("The solver returned an invalid assignment.".into());
                        break;
                    }
                    let index = self.gui.presets.len();
                    self.change_sim(&rs.device, &rs.queue, preset.clone(), index);
                    self.gui.presets.push(preset);
                    self.gui.animate = true;

                    #[cfg(not(target_arch = "wasm32"))]
                    if matches!(
                        self.gui.algorithm,
                        Algorithm::GpuFast | Algorithm::GpuQuality
                    ) && self.gui.fallback.is_none()
                    {
                        if let Some(adapter) = calculate::adapter_name() {
                            self.gui.last_run =
                                Some(format!("{} · {adapter}", self.gui.algorithm.label()));
                        }
                    } else if self.gui.fallback.is_none() {
                        self.gui.last_run = Some(self.gui.algorithm.label().to_string());
                    }
                    break;
                }
                ProgressMsg::Progress(p) => self.gui.last_progress = p.clamp(0.0, 1.0),
                ProgressMsg::Fallback(reason) => {
                    self.gui.fallback = Some(reason);
                    self.preview_image = None;
                }
                ProgressMsg::Error(err) => {
                    self.finish_job();
                    self.gui.show_error(err);
                    break;
                }
                ProgressMsg::Cancelled => {
                    self.gui.fallback = None;
                    self.finish_job();
                    break;
                }
                ProgressMsg::UpdatePreview {
                    width,
                    height,
                    data,
                } => {
                    let image =
                        egui::ColorImage::from_rgb([width as usize, height as usize], &data);
                    if let Some(preview) = &mut self.preview_image {
                        preview.set(image, egui::TextureOptions::NEAREST);
                    } else {
                        self.preview_image = Some(ctx.load_texture(
                            "assignment preview",
                            image,
                            egui::TextureOptions::NEAREST,
                        ));
                    }
                }
                ProgressMsg::UpdateAssignments(_) => {}
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn poll_drawing(&mut self) {
        let Some(rx) = &self.drawing_rx else { return };
        match rx.try_recv() {
            Ok(ProgressMsg::UpdateAssignments(ids)) if ids.len() == self.seeds.len() => {
                self.sim.set_assignments(ids, self.size.0);
                self.gui.animate = true;
            }
            Ok(ProgressMsg::Error(e)) => {
                self.stop_drawing();
                self.gui.show_error(e);
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.stop_drawing();
                self.gui
                    .show_error("The drawing worker stopped. Reset the canvas to restart.".into());
            }
            _ => (),
        }
    }

    fn update_canvas(
        &mut self,
        rs: &egui_wgpu::RenderState,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if self.job.is_some() {
            return Ok(());
        }
        if self.gif_recorder.is_recording() {
            #[cfg(not(target_arch = "wasm32"))]
            rs.device.poll(wgpu::PollType::Poll)?;
            if self.gif_recorder.try_write_frame()? {
                if self.gif_recorder.should_stop() {
                    let name = self.gif_recorder.get_name(self.sim.name(), self.reverse);
                    self.gui.animate = false;
                    if !self.gif_recorder.finish(name) {
                        self.stop_recording_gif(&rs.device, &rs.queue);
                    }
                    return Ok(());
                }
                self.gui.steps_remaining = self
                    .gif_recorder
                    .settings
                    .steps_after(self.gif_recorder.frame_count - 1);
            }
            if self.gif_recorder.no_inflight() {
                if self.gif_recorder.settings.fit_motion
                    && self.gif_recorder.frame_count + 1
                        == self.gif_recorder.settings.total_frames()
                {
                    self.sim.finish(&mut self.seeds);
                    self.gui.steps_remaining = 0;
                }
                // Yield during long intervals so a high-resolution, low-FPS export
                // remains cancellable. Never read a texture from before the step.
                for _ in 0..self.gui.steps_remaining.min(4) {
                    if self.sim.is_settled() {
                        self.gui.steps_remaining = 0;
                        break;
                    }
                    self.sim.update(&mut self.seeds, self.size.0);
                    self.gui.steps_remaining -= 1;
                }
                if self.gui.steps_remaining == 0 {
                    Self::upload_table(&rs.queue, &self.seed_tex, &self.seeds);
                    self.run_gpu(rs);
                    self.render_dirty = false;
                    self.get_color_image_data(&rs.device, &rs.queue)?;
                }
            }
        } else if self.gui.animate || self.render_dirty {
            if self.gui.animate {
                self.sim.update(&mut self.seeds, self.size.0);
                self.gui.animate = !self.sim.is_settled();
                Self::upload_table(&rs.queue, &self.seed_tex, &self.seeds);
            }
            self.run_gpu(rs);
            self.render_dirty = false;
        }
        Ok(())
    }

    fn toolbar(&mut self, ctx: &egui::Context, rs: &egui_wgpu::RenderState) {
        egui::TopBottomPanel::top("top")
            .frame(egui::Frame::side_top_panel(&ctx.style()).inner_margin(9))
            .show(ctx, |ui| {
                if self.job.is_some()
                    || self.gui.configuring_generation.is_some()
                    || self.gui.export_dialog
                    || !self.gif_recorder.not_recording()
                    || self.gui.error_message.is_some()
                {
                    ui.disable();
                }
                ui.spacing_mut().interact_size.y = 26.0;
                ui.horizontal_wrapped(|ui| {
                    #[cfg(not(target_arch = "wasm32"))]
                    if matches!(self.gui.mode, GuiMode::Draw) {
                        if ui.button("Back").clicked() {
                            self.stop_drawing();
                            self.gui.mode = GuiMode::Transform;
                            self.reset_sim(&rs.device, &rs.queue);
                            self.gui.animate = true;
                        }
                        if ui.button("Reset canvas").clicked() {
                            self.init_canvas(&rs.device, &rs.queue);
                        }
                        ui.weak("Keys 1–5 change brush color");
                        return;
                    }
                    if options::primary(ui, "New image…").clicked() {
                        if let Some((img, settings)) = &self.gui.saved_config {
                            self.gui.configuring_generation = Some((
                                img.clone(),
                                settings.clone_with_new_id(),
                                GuiImageCache::default(),
                            ));
                            #[cfg(target_arch = "wasm32")]
                            hide_icons();
                        } else {
                            prompt_image(ctx, "Choose source image", self, |name, img, app| {
                                let mut settings =
                                    GenerationSettings::default(Uuid::new_v4(), name);
                                settings.algorithm = app.gui.algorithm;
                                app.gui.configuring_generation = Some((
                                    ensure_reasonable_size(img),
                                    settings,
                                    GuiImageCache::default(),
                                ));
                                #[cfg(target_arch = "wasm32")]
                                hide_icons();
                            });
                        }
                    }
                    self.preset_menu(ui, rs);
                    ui.separator();
                    if ui.button("Replay").clicked() {
                        self.gui.animate = true;
                        self.sim.prepare_play(&mut self.seeds, self.reverse);
                    }
                    if ui.checkbox(&mut self.reverse, "Reverse").changed() {
                        self.gui.animate = true;
                        self.reset_sim(&rs.device, &rs.queue);
                    }
                    if ui.button("Export GIF…").clicked() {
                        self.gui.export_dialog = true;
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    if ui.button("Draw").clicked() {
                        self.gui.mode = GuiMode::Draw;
                        self.init_canvas(&rs.device, &rs.queue);
                    }
                });
                if let Some(reason) = &self.gui.fallback {
                    ui.colored_label(
                        ui.visuals().warn_fg_color,
                        "GPU unavailable · CPU Fast fallback",
                    )
                    .on_hover_text(reason);
                } else if let Some(label) = &self.gui.last_run {
                    ui.weak(format!("Last calculation · {label}"));
                }
            });
    }

    fn preset_menu(&mut self, ui: &mut egui::Ui, rs: &egui_wgpu::RenderState) {
        let mut select = None;
        let mut remove = None;
        egui::ComboBox::from_id_salt("presets")
            .width(150.0)
            .selected_text(self.sim.name())
            .show_ui(ui, |ui| {
                for (i, preset) in self.gui.presets.iter().enumerate() {
                    ui.horizontal(|ui| {
                        if ui
                            .selectable_label(i == self.gui.current_preset, &preset.inner.name)
                            .clicked()
                        {
                            select = Some(i);
                            ui.close();
                        }
                        if self.gui.presets.len() > 5
                            && ui
                                .small_button("×")
                                .on_hover_text("Delete preset")
                                .clicked()
                        {
                            remove = Some(i);
                        }
                    });
                }
            });
        if let Some(index) = remove {
            self.gui.presets.remove(index);
            match index.cmp(&self.gui.current_preset) {
                std::cmp::Ordering::Equal => select = Some(index.min(self.gui.presets.len() - 1)),
                std::cmp::Ordering::Less => self.gui.current_preset -= 1,
                std::cmp::Ordering::Greater => (),
            }
        }
        if let Some(index) = select {
            self.change_sim(
                &rs.device,
                &rs.queue,
                self.gui.presets[index].clone(),
                index,
            );
            self.gui.animate = true;
        }
    }
}

impl App for ObamifyApp {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, "presets", &self.gui.presets);
        eframe::set_value(storage, "gif_settings", &self.gif_recorder.settings);
        eframe::set_value(storage, "algorithm", &self.gui.algorithm);
    }
    fn update(&mut self, ctx: &egui::Context, frame: &mut Frame) {
        let Some(rs) = frame.wgpu_render_state() else {
            return;
        };

        let device = &rs.device;
        #[cfg(target_arch = "wasm32")]
        {
            self.gif_recorder.poll_save();
            if let Some(rx) = &self.gui.pending_image {
                match rx.try_recv() {
                    Ok(action) => {
                        self.gui.pending_image = None;
                        action(self);
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        self.gui.pending_image = None
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => (),
                }
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.poll_drawing();
        self.poll_generation(ctx, rs);

        self.toolbar(ctx, rs);
        if self.gui.export_dialog {
            self.export_options(ctx, rs);
        }
        if self.gui.configuring_generation.is_some() && self.gui.error_message.is_none() {
            self.configure_generation(ctx);
        }

        if let Some(progress_id) = self.gui.show_progress_modal {
            Window::new(progress_id.to_string())
                .title_bar(false)
                .collapsible(false)
                .movable(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_BOTTOM, [0.0, -12.0])
                .show(ctx, |ui| {
                    ui.set_min_width(280.0_f32.min(ui.available_width()));
                    let label = if self.gui.fallback.is_some() {
                        "CPU Fast · fallback"
                    } else {
                        self.gui.algorithm.label()
                    };
                    ui.label(format!("Matching cells · {label}"));
                    if let Some(reason) = &self.gui.fallback {
                        ui.small(reason);
                    }
                    ui.add(egui::ProgressBar::new(self.gui.last_progress).show_percentage());
                    if ui.button("Cancel").clicked() {
                        self.gui.fallback = None;
                        self.finish_job();
                    }
                });
        } else if !self.gif_recorder.not_recording() {
            Modal::new(format!("recording_progress_{}", self.gif_recorder.id).into()).show(
                ctx,
                |ui| {
                    match self.gif_recorder.status.clone() {
                        GifStatus::Recording => {
                            let total = self.gif_recorder.settings.total_frames();
                            ui.label(format!(
                                "Recording GIF · frame {} of {total}",
                                self.gif_recorder.frame_count
                            ));
                            ui.add(egui::ProgressBar::new(
                                self.gif_recorder.frame_count as f32 / total as f32,
                            ));
                            if ui.button("Cancel").clicked() {
                                self.stop_recording_gif(device, &rs.queue);
                                self.gui.animate = false;
                            }
                        }

                        GifStatus::Error(err) => {
                            ui.label(format!("Error: {}", err));
                            ui.horizontal(|ui| {
                                if ui.button("Close").clicked() {
                                    self.stop_recording_gif(device, &rs.queue);
                                }
                            });
                        }
                        #[cfg(not(target_arch = "wasm32"))]
                        GifStatus::Complete(path) => {
                            ui.label("GIF saved");
                            ui.horizontal(|ui| {
                                if ui.button("Show in folder").clicked() {
                                    opener::reveal(path).ok();
                                }
                                if ui.button("Close").clicked() {
                                    self.stop_recording_gif(device, &rs.queue);
                                }
                            });
                        }
                        #[cfg(target_arch = "wasm32")]
                        GifStatus::Saving => {
                            ui.label("Saving GIF…");
                        }
                        #[cfg(target_arch = "wasm32")]
                        GifStatus::Complete => {
                            // save opens dialog automatically
                            self.stop_recording_gif(device, &rs.queue);
                        }
                        GifStatus::None => unreachable!(),
                    }
                },
            );
        }
        if let Some(err) = &self.gui.error_message {
            let mut close = false;
            let response = Modal::new("error".into()).show(ctx, |ui| {
                ui.set_max_width(360.0);
                ui.heading("Unable to continue");
                ui.label(err);
                close = ui.button("Close").clicked();
            });
            if close || response.should_close() {
                self.gui.hide_error();
            }
        }
        let recording = self.gif_recorder.is_recording();
        if let Err(e) = self.update_canvas(rs) {
            self.gif_recorder.status = GifStatus::Error(e.to_string());
            self.gui.animate = false;
        }
        if recording && !self.gif_recorder.is_recording() {
            // The status was already painted before the final frame was processed.
            ctx.request_repaint();
        }
        self.ensure_registered_texture(
            rs,
            if self.size.0 < 512 {
                wgpu::FilterMode::Nearest
            } else {
                wgpu::FilterMode::Linear
            },
        );
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ctx, |ui| {
                ui.with_layout(
                    egui::Layout::centered_and_justified(egui::Direction::TopDown),
                    |ui| {
                        if let Some(id) = self
                            .preview_image
                            .as_ref()
                            .map(|t| t.id())
                            .or(self.egui_tex_id)
                        {
                            let full = ui.available_size();
                            let aspect = self.size.0 as f32 / self.size.1 as f32;
                            let desired = full.x.min(full.y) * egui::vec2(1.0, aspect);
                            ui.add(egui::Image::new((id, desired)).maintain_aspect_ratio(true));

                            #[cfg(not(target_arch = "wasm32"))]
                            if matches!(self.gui.mode, GuiMode::Draw) {
                                self.handle_drawing(ctx, &rs.queue, ui, aspect);
                            }
                        } else {
                            ui.colored_label(Color32::LIGHT_RED, "Texture not ready");
                        }
                    },
                );
            });
        #[cfg(not(target_arch = "wasm32"))]
        if matches!(self.gui.mode, GuiMode::Draw) {
            let number_keys = [
                egui::Key::Num1,
                egui::Key::Num2,
                egui::Key::Num3,
                egui::Key::Num4,
                egui::Key::Num5,
            ];

            // DBECEE,383232, 6B5E57,D49976

            let colors = [
                ("black", 0x000000),
                ("a", 0x86d9e3),
                ("b", 0x383232),
                ("c", 0xD49976),
                ("d", 0x793025),
            ];

            for (idx, (_name, color)) in colors.iter().enumerate() {
                if ctx.input(|i| i.key_pressed(number_keys[idx])) {
                    let hex = *color;
                    let r = ((hex >> 16) & 0xFF) as f32 / 255.0;
                    let g = ((hex >> 8) & 0xFF) as f32 / 255.0;
                    let b = (hex & 0xFF) as f32 / 255.0;
                    let a = 0.5;

                    self.gui.drawing_color = [r, g, b, a];
                }
            }
            // show selected drawing color
            egui::Area::new("drawing_color".into())
                .anchor(egui::Align2::LEFT_TOP, egui::vec2(10.0, 55.0))
                .show(ctx, |ui| {
                    let rect_size = 30.0;
                    let (rect, _resp) = ui.allocate_exact_size(
                        egui::vec2(rect_size, rect_size),
                        egui::Sense::hover(),
                    );
                    let color = egui::Color32::from_rgba_unmultiplied(
                        (self.gui.drawing_color[0] * 255.0) as u8,
                        (self.gui.drawing_color[1] * 255.0) as u8,
                        (self.gui.drawing_color[2] * 255.0) as u8,
                        255,
                    );
                    ui.painter().rect_filled(rect, 15.0, color);
                    if ui.is_rect_visible(rect) {
                        ui.painter().rect_stroke(
                            rect,
                            15.0,
                            (2.0, egui::Color32::WHITE),
                            egui::StrokeKind::Inside,
                        );
                    }

                    // Keep the picker visible while hovering either the main swatch or the picker area.
                    let spacing = 10.0;
                    let btn_size = rect_size / 2.0;
                    let gap = 4.0;

                    // Layout picker row next to the swatch, vertically centered.
                    let n_buttons = colors.len() as f32;
                    let picker_width = n_buttons * btn_size + (n_buttons - 1.0).max(0.0) * gap;
                    let picker_min =
                        rect.min + egui::vec2(rect_size + spacing, (rect_size - btn_size) * 0.5);
                    let picker_rect = egui::Rect::from_min_size(
                        rect.min,
                        egui::vec2(picker_width + rect_size + spacing, rect_size),
                    );

                    // Decide visibility purely from pointer position to avoid z-order flicker.
                    let pointer_pos = ctx.input(|i| i.pointer.hover_pos());
                    let show_picker = ui.is_rect_visible(rect)
                        && pointer_pos.is_some_and(|p| rect.contains(p) || picker_rect.contains(p));

                    // Global visibility animation driver
                    let base_t = ui
                        .ctx()
                        .animate_bool(egui::Id::new("color_picker_visible"), show_picker);

                    // Helpers
                    let saturate = |x: f32| x.clamp(0.0, 1.0);
                    let smoothstep = |x: f32| {
                        let x = saturate(x);
                        x * x * (3.0 - 2.0 * x)
                    };

                    // Start position = centered under the main swatch so buttons "emerge" from it
                    let start_pos = egui::pos2(
                        rect.min.x + (rect_size - btn_size) * 0.5,
                        rect.min.y + (rect_size - btn_size) * 0.5,
                    );

                    // Per-button stagger
                    let per_btn_delay = 0.08_f32;
                    // Ensure the last button still reaches t=1 when base_t=1
                    let total_stagger = (n_buttons - 1.0).max(0.0) * per_btn_delay;
                    let denom = (1.0 - total_stagger).max(1e-6);

                    for (idx, (_name, hex)) in colors.iter().enumerate() {
                        let rgba = {
                            let r = ((hex >> 16) & 0xFF) as f32 / 255.0;
                            let g = ((hex >> 8) & 0xFF) as f32 / 255.0;
                            let b = (hex & 0xFF) as f32 / 255.0;
                            let a = DRAWING_ALPHA;
                            [r, g, b, a]
                        };
                        let i = idx as f32;

                        // Staggered progress for each button; normalized so the last also reaches 1.0
                        let raw = (base_t - per_btn_delay * i) / denom;
                        let t_i = smoothstep(raw);

                        // Only draw while animating or visible to avoid early reveal
                        if t_i <= 0.001 {
                            continue;
                        }

                        // Target position to the right of the swatch
                        let end_pos = egui::pos2(picker_min.x + i * (btn_size + gap), picker_min.y);

                        // Interpolate from under the swatch to the target
                        let pos = egui::pos2(
                            egui::lerp(start_pos.x..=end_pos.x, t_i),
                            egui::lerp(start_pos.y..=end_pos.y, t_i),
                        );

                        egui::Area::new(egui::Id::new(format!("color_picker_btn_{idx}")))
                            .fixed_pos(pos)
                            .show(ctx, |ui| {
                                let (btn_rect, btn_resp) = ui.allocate_exact_size(
                                    egui::vec2(btn_size, btn_size),
                                    egui::Sense::click(),
                                );

                                // Fade with the slide
                                let a = (255.0 * t_i) as u8;
                                let color32 = egui::Color32::from_rgba_unmultiplied(
                                    (rgba[0] * 255.0) as u8,
                                    (rgba[1] * 255.0) as u8,
                                    (rgba[2] * 255.0) as u8,
                                    a,
                                );

                                ui.painter().rect_filled(btn_rect, 15.0 / 2.0, color32);
                                if ui.is_rect_visible(btn_rect) {
                                    ui.painter().rect_stroke(
                                        btn_rect,
                                        15.0 / 2.0,
                                        (
                                            2.0,
                                            egui::Color32::from_rgba_unmultiplied(255, 255, 255, a),
                                        ),
                                        egui::StrokeKind::Inside,
                                    );
                                }

                                if btn_resp.clicked() {
                                    self.gui.drawing_color = rgba;
                                }
                            });
                    }
                });
        }

        if self.job.is_none()
            && (self.gui.animate || (self.render_dirty && !self.gif_recorder.is_recording()))
        {
            ctx.request_repaint();
        } else if self.gif_recorder.is_recording() {
            ctx.request_repaint_after(std::time::Duration::from_millis(4));
        }
        #[cfg(target_arch = "wasm32")]
        if matches!(self.gif_recorder.status, GifStatus::Saving) {
            ctx.request_repaint_after(std::time::Duration::from_millis(100));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.drawing_rx.is_some() {
            self.frame_count.fetch_add(1, Ordering::Relaxed);
            if !self.gui.animate {
                ctx.request_repaint_after(std::time::Duration::from_millis(80));
            }
        }
    }
}

fn prompt_image(
    _ctx: &egui::Context,
    title: &'static str,
    app: &mut ObamifyApp,
    callback: impl FnOnce(String, image::RgbImage, &mut ObamifyApp) + 'static,
) {
    #[cfg(target_arch = "wasm32")]
    {
        let (tx, rx) = std::sync::mpsc::channel::<PendingImage>();
        app.gui.pending_image = Some(rx);
        let ctx = _ctx.clone();
        let id = app
            .gui
            .configuring_generation
            .as_ref()
            .map(|(_, s, _)| s.id);
        wasm_bindgen_futures::spawn_local(async move {
            if let Some(handle) = rfd::AsyncFileDialog::new()
                .set_title(title)
                .add_filter("image files", &["png", "jpg", "jpeg", "webp"])
                .pick_file()
                .await
            {
                let name = get_default_preset_name(handle.file_name());
                let image = image::load_from_memory(&handle.read().await);
                let _ = tx.send(Box::new(move |app| {
                    if id
                        != app
                            .gui
                            .configuring_generation
                            .as_ref()
                            .map(|(_, s, _)| s.id)
                    {
                        return;
                    }
                    match image {
                        Ok(img) => callback(name, img.to_rgb8(), app),
                        Err(err) => app.gui.show_error(format!("Failed to load image: {err}")),
                    }
                }));
            }
            ctx.request_repaint();
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(file) = rfd::FileDialog::new()
            .set_title(title)
            .add_filter("image files", &["png", "jpg", "jpeg", "webp"])
            .pick_file()
        {
            let name =
                get_default_preset_name(file.file_name().unwrap().to_string_lossy().to_string());

            match image::open(file) {
                Ok(img) => callback(name, img.to_rgb8(), app),
                Err(e) => app.gui.show_error(format!("failed to load image: {}", e)),
            }
        }
    }
}

fn ensure_reasonable_size(img: SourceImg) -> SourceImg {
    let max_side = if cfg!(target_arch = "wasm32") {
        512
    } else {
        2048
    };
    let (w, h) = img.dimensions();
    if w <= max_side && h <= max_side {
        return img;
    }
    let scale = (max_side as f32 / w as f32).min(max_side as f32 / h as f32);
    let new_w = (w as f32 * scale).round().max(1.0) as u32;
    let new_h = (h as f32 * scale).round().max(1.0) as u32;

    image::imageops::resize(&img, new_w, new_h, image::imageops::FilterType::Lanczos3)
}

fn image_overlap_preview(
    arg: &str,
    ui: &mut egui::Ui,
    settings: &GenerationSettings,
    cache: &mut GuiImageCache,
    source_img: &SourceImg,
    blend: f32,
) {
    let tex = if cache.overlap_preview.is_none()
        || cache.source_preview.is_none()
        || cache.target_preview.is_none()
    {
        let src_img = settings.source_crop_scale.apply(source_img, 64);
        let tgt_img = settings
            .target_crop_scale
            .apply(cache.raw_target.as_ref().unwrap(), 64);
        let blended = blend_rgb_images(&src_img, &tgt_img, blend);
        let p = ui.ctx().load_texture(
            arg,
            egui::ColorImage::from_rgb([64, 64], blended.as_raw()),
            egui::TextureOptions::LINEAR,
        );
        cache.overlap_preview = Some(p.clone());
        p
    } else {
        cache.overlap_preview.as_ref().unwrap().clone()
    };
    ui.add(egui::Image::from_texture(&tex));
}

fn image_crop_gui(
    name: &'static str,
    ui: &mut egui::Ui,
    img: &SourceImg,
    crop_scale: &mut CropScale,
    cache: &mut Option<TextureHandle>,
    side: f32,
) -> bool {
    let mut open_file_dialog = false;
    ui.vertical(|ui| {
        ui.set_width(side);
        ui.strong(name);
        ui.spacing_mut().slider_width = (side - 46.0).max(56.0);
        let tex = match &cache {
            None => {
                let p = ui.ctx().load_texture(
                    name,
                    egui::ColorImage::from_rgb([128, 128], crop_scale.apply(img, 128).as_raw()),
                    egui::TextureOptions::LINEAR,
                );
                *cache = Some(p.clone());
                p
            }
            Some(t) => t.clone(),
        };
        ui.add(egui::Image::from_texture(&tex).fit_to_exact_size(egui::vec2(side, side)));
        if ui
            .add_sized(
                [side, 24.0],
                egui::Button::new(format!("Change {}", name.to_lowercase())),
            )
            .clicked()
        {
            open_file_dialog = true;
        }
        // crop sliders
        ui.vertical(|ui| {
            let values = *crop_scale;
            let slider_w = ui.available_width().min(260.0);

            ui.add_sized(
                [slider_w, 20.0],
                egui::Slider::new(&mut crop_scale.scale, 1.0..=5.0)
                    .show_value(false)
                    .text("Zoom"),
            );
            ui.add_sized(
                [slider_w, 20.0],
                egui::Slider::new(&mut crop_scale.x, -1.0..=1.0)
                    .show_value(false)
                    .text("X"),
            );
            ui.add_sized(
                [slider_w, 20.0],
                egui::Slider::new(&mut crop_scale.y, -1.0..=1.0)
                    .show_value(false)
                    .text("Y"),
            );

            if values != *crop_scale {
                *cache = None; // force reload
            }
        });
    });

    open_file_dialog
}

fn get_default_preset_name(mut n: String) -> String {
    let mut name = {
        if let Some(dot) = n.rfind('.') {
            if dot > 0 {
                n.truncate(dot);
            }
        }
        if n.is_empty() {
            "untitled".to_owned()
        } else {
            n
        }
    };
    if name.chars().count() > 20 {
        name = name.chars().take(20).collect();
    }
    name
}

pub fn blend_rgb_images(a: &SourceImg, b: &SourceImg, alpha: f32) -> SourceImg {
    assert_eq!(
        a.dimensions(),
        b.dimensions(),
        "Images must have same dimensions"
    );

    let (w, h) = a.dimensions();
    let k = alpha.clamp(0.0, 1.0);
    let sigma = 1.5;
    let a_blur = imageops::blur(a, sigma);
    let b_blur = imageops::blur(b, sigma);

    let mut out = SourceImg::new(w, h);

    for y in 0..h {
        for x in 0..w {
            let pa = a.get_pixel(x, y);
            let pb = b.get_pixel(x, y);
            let ga = a_blur.get_pixel(x, y);
            let gb = b_blur.get_pixel(x, y);

            let l0 = 0.5 * (ga[0] as f32 + gb[0] as f32);
            let l1 = 0.5 * (ga[1] as f32 + gb[1] as f32);
            let l2 = 0.5 * (ga[2] as f32 + gb[2] as f32);

            let ha0 = pa[0] as f32 - ga[0] as f32;
            let ha1 = pa[1] as f32 - ga[1] as f32;
            let ha2 = pa[2] as f32 - ga[2] as f32;

            let hb0 = pb[0] as f32 - gb[0] as f32;
            let hb1 = pb[1] as f32 - gb[1] as f32;
            let hb2 = pb[2] as f32 - gb[2] as f32;

            let r0 = (l0 + k * (ha0 + hb0)).clamp(0.0, 255.0).round() as u8;
            let r1 = (l1 + k * (ha1 + hb1)).clamp(0.0, 255.0).round() as u8;
            let r2 = (l2 + k * (ha2 + hb2)).clamp(0.0, 255.0).round() as u8;

            out.put_pixel(x, y, image::Rgb([r0, r1, r2]));
        }
    }

    out
}
