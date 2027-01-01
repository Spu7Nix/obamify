use super::*;

pub(super) fn primary(ui: &mut egui::Ui, text: &str) -> egui::Response {
    ui.add(
        egui::Button::new(egui::RichText::new(text).strong().color(Color32::WHITE))
            .min_size(egui::vec2(104.0, 30.0))
            .fill(Color32::from_rgb(39, 94, 189)),
    )
}

fn dialog(ctx: &egui::Context, id: &str) -> Modal {
    Modal::new(egui::Id::new(id)).frame(
        egui::Frame::popup(&ctx.style())
            .inner_margin(16)
            .corner_radius(10),
    )
}

fn field(ui: &mut egui::Ui, label: &str) {
    ui.add_sized(
        [82.0, 24.0],
        egui::Label::new(egui::RichText::new(label).strong()).halign(egui::Align::Min),
    );
}

fn algorithm_controls(ui: &mut egui::Ui, settings: &mut GenerationSettings) {
    let wide = ui.available_width() > 380.0;
    ui.horizontal_wrapped(|ui| {
        field(ui, "Algorithm");
        egui::ComboBox::from_id_salt("algorithm")
            .width(166.0)
            .selected_text(settings.algorithm.label())
            .show_ui(ui, |ui| {
                for &mode in Algorithm::MODES {
                    ui.selectable_value(&mut settings.algorithm, mode, mode.label());
                }
            });
    });
    let text = match settings.algorithm {
        #[cfg(not(target_arch = "wasm32"))]
        Algorithm::GpuFast => "Quick matching on a supported Vulkan GPU.",
        #[cfg(not(target_arch = "wasm32"))]
        Algorithm::GpuQuality => "Refines the Fast result with 12,288 additional passes.",
        Algorithm::Draft => "Quick CPU preview. Fine textures may lose detail.",
        Algorithm::Genetic => "Original CPU matching. Large grids can take several minutes.",
        Algorithm::Optimal => "Exact matching can take hours or longer. Start at 64 × 64.",
    };
    if settings.algorithm == Algorithm::Optimal {
        ui.colored_label(ui.visuals().warn_fg_color, text);
    } else {
        ui.weak(text);
    }
    let max_side = if cfg!(target_arch = "wasm32") {
        256
    } else {
        512
    };
    ui.spacing_mut().slider_width = if wide { 198.0 } else { 115.0 };
    ui.horizontal_wrapped(|ui| {
        field(ui, "Grid size");
        ui.add(egui::Slider::new(&mut settings.sidelen, 64..=max_side));
        if wide {
            ui.weak(format!("{} cells", settings.sidelen.pow(2)));
        }
    });
    ui.horizontal_wrapped(|ui| {
        if wide {
            ui.add_space(90.0);
        }
        for side in [64, 128, 256, 512].into_iter().filter(|s| *s <= max_side) {
            ui.selectable_value(&mut settings.sidelen, side, format!("{side}²"));
        }
    });
    if settings.sidelen > 256 {
        ui.weak("Large grids require more CPU time for playback and export.");
    }
    ui.horizontal_wrapped(|ui| {
        field(ui, "Proximity");
        ui.add(egui::Slider::new(
            &mut settings.proximity_importance,
            0..=50,
        ))
        .on_hover_text("Higher values keep cells closer to their original position.");
    });
}

impl ObamifyApp {
    pub(super) fn configure_generation(&mut self, ctx: &egui::Context) {
        let Some((source, settings, cache)) = &mut self.gui.configuring_generation else {
            return;
        };
        let mut new_source = false;
        let mut new_target = false;
        let mut cancel = false;
        let mut start = false;
        let response = dialog(ctx, "generation").show(ctx, |ui| {
            let width = (ctx.screen_rect().width() - 60.0).clamp(265.0, 462.0);
            ui.set_width(width);
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 7.0);
            ui.heading("New transformation");
            ui.horizontal(|ui| {
                field(ui, "Name");
                ui.add(
                    egui::TextEdit::singleline(&mut settings.name)
                        .desired_width(ui.available_width()),
                );
            });
            ui.separator();
            egui::ScrollArea::vertical()
                .max_height((ctx.screen_rect().height() - 200.0).max(130.0))
                .show(ui, |ui| {
                    ui.set_width(width - 12.0);
                    if cache.raw_target.is_none() {
                        cache.raw_target = Some(settings.get_raw_target());
                    }
                    let crops = (settings.source_crop_scale, settings.target_crop_scale);
                    if cache.crops != Some(crops) {
                        cache.overlap_preview = None;
                        cache.crops = Some(crops);
                    }
                    ui.horizontal_top(|ui| {
                        let show_overlap = width >= 400.0;
                        let side =
                            ((ui.available_width() - if show_overlap { 96.0 } else { 10.0 }) / 2.0)
                                .clamp(112.0, 176.0);
                        new_source = image_crop_gui(
                            "Source",
                            ui,
                            source,
                            &mut settings.source_crop_scale,
                            &mut cache.source_preview,
                            side,
                        );
                        if show_overlap {
                            ui.allocate_ui_with_layout(
                                egui::vec2(80.0, side),
                                egui::Layout::top_down(egui::Align::Center),
                                |ui| {
                                    ui.set_width(80.0);
                                    ui.add_space(24.0 + (side - 64.0) / 2.0);
                                    image_overlap_preview(
                                        "overlap", ui, settings, cache, source, 0.5,
                                    );
                                    ui.weak("Overlay");
                                },
                            );
                        }
                        new_target = image_crop_gui(
                            "Target",
                            ui,
                            cache.raw_target.as_ref().unwrap(),
                            &mut settings.target_crop_scale,
                            &mut cache.target_preview,
                            side,
                        );
                    });
                    ui.separator();
                    algorithm_controls(ui, settings);
                });
            ui.separator();
            ui.horizontal(|ui| {
                start = primary(ui, "Generate").clicked();
                cancel = ui.button("Cancel").clicked();
            });
        });
        if new_source {
            prompt_image(ctx, "Choose source image", self, |_, img, app| {
                if let Some((src, settings, cache)) = &mut app.gui.configuring_generation {
                    *src = ensure_reasonable_size(img);
                    settings.source_crop_scale = CropScale::identity();
                    cache.source_preview = None;
                    cache.overlap_preview = None;
                }
            });
        } else if new_target {
            prompt_image(ctx, "Choose target image", self, |_, img, app| {
                if let Some((_, settings, cache)) = &mut app.gui.configuring_generation {
                    settings.set_raw_target(ensure_reasonable_size(img));
                    settings.target_crop_scale = CropScale::identity();
                    cache.target_preview = None;
                    cache.raw_target = None;
                    cache.overlap_preview = None;
                }
            });
        } else if start {
            let (img, mut settings, _) = self.gui.configuring_generation.take().unwrap();
            self.gui.show_progress_modal(settings.id);
            self.gui.saved_config = Some((img.clone(), settings.clone()));
            self.gui.algorithm = settings.algorithm;
            settings.proximity_importance =
                settings.proximity_importance * 128 / settings.sidelen as i64;
            let source = UnprocessedPreset {
                name: settings.name.clone(),
                width: img.width(),
                height: img.height(),
                source_img: img.into_raw(),
            };
            match super::super::job::Job::start(ctx, source, settings) {
                Ok(job) => self.job = Some(job),
                Err(err) => {
                    self.finish_job();
                    self.gui.show_error(err);
                }
            }
        } else if cancel || response.should_close() {
            self.gui.configuring_generation = None;
            #[cfg(target_arch = "wasm32")]
            show_icons();
        }
    }

    pub(super) fn export_options(&mut self, ctx: &egui::Context, rs: &egui_wgpu::RenderState) {
        let mut start = false;
        let mut close = false;
        let response = dialog(ctx, "gif_options").show(ctx, |ui| {
            ui.set_width((ctx.screen_rect().width() - 64.0).clamp(245.0, 356.0));
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
            ui.spacing_mut().slider_width = (ui.available_width() - 164.0).clamp(86.0, 165.0);
            ui.heading(if self.reverse {
                "Export reverse GIF"
            } else {
                "Export GIF"
            });
            ui.weak(self.sim.name());
            ui.separator();
            let settings = &mut self.gif_recorder.settings;
            ui.horizontal_wrapped(|ui| {
                field(ui, "Resolution");
                egui::ComboBox::from_id_salt("gif_resolution")
                    .selected_text(format!("{} × {}", settings.resolution, settings.resolution))
                    .width(140.0)
                    .show_ui(ui, |ui| {
                        for n in GIF_RESOLUTIONS {
                            ui.selectable_value(&mut settings.resolution, n, format!("{n} × {n}"));
                        }
                    });
            });
            ui.horizontal_wrapped(|ui| {
                field(ui, "Frame rate");
                ui.add(egui::Slider::new(&mut settings.fps, 1..=60).suffix(" fps"));
            });
            ui.horizontal_wrapped(|ui| {
                field(ui, "Duration");
                ui.add(
                    egui::Slider::new(&mut settings.duration, 1.0..=30.0)
                        .step_by(0.1)
                        .suffix(" s"),
                );
            });
            ui.checkbox(
                &mut settings.fit_motion,
                "Fit the full transformation into this duration",
            );
            if !settings.fit_motion {
                ui.weak("Normal speed. A short recording may end mid-motion.");
            }
            if settings.total_frames() == 1 {
                ui.weak("Only one frame. Increase the frame rate for motion.");
            }
            if settings.resolution.pow(2) < self.seed_count {
                ui.colored_label(
                    ui.visuals().warn_fg_color,
                    "Some cells will share a pixel. Choose a larger output for more detail.",
                );
            }
            if settings.fps > 50 {
                ui.weak("Some GIF viewers slow down frame rates above 50 FPS.");
            }
            ui.separator();
            ui.weak(format!(
                "{} frames · {} MiB limit",
                settings.total_frames(),
                GIF_MAX_MIB
            ));
            ui.horizontal(|ui| {
                start = primary(ui, "Record GIF").clicked();
                close = ui.button("Cancel").clicked();
            });
        });
        if start {
            self.gui.export_dialog = false;
            self.gui.steps_remaining = 0;
            let result = self.gif_recorder.init_encoder(&self.colors.read().unwrap());
            if let Err(e) = result {
                self.gui.show_error(e.to_string());
            } else {
                let n = self.gif_recorder.settings.resolution;
                self.gui.animate = false;
                self.resize_textures(&rs.device, &rs.queue, (n, n));
            }
        } else if close || response.should_close() {
            self.gui.export_dialog = false;
        }
    }
}
