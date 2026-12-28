use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

use eframe::{App, Frame};
use egui::{Align2, Color32, FontFamily, FontId, RichText, Stroke, TextureHandle};
use image::RgbImage;

use super::assets;
use super::calculate::util::{
    Algorithm, CropScale, JobInput, MAX_GRID, MAX_OPTIMAL_GRID, MAX_PROXIMITY, MIN_GRID,
    MIN_OPTIMAL_GRID, MIN_PROXIMITY, effective_proximity,
};
use super::calculate::{self, ProgressMsg};
use super::export::{ExportEncoder, ExportKind, MAX_EXPORT_FRAMES, SIM_HZ};
use super::preset::Preset;
use super::{
    ACCENT, ACCENT_DIM, BORDER, CARD_BG, CropPreviewCache, ExportModal, ExportState, GpuCanvas,
    JobHandle, KirillifyApp, LastGood, LoadedImage, OverlapCache, PANEL_BG, PREVIEW_RESOLUTION,
    TEXT_DIM, UiParams,
};

/// Debounce for slider changes: the algorithm restarts automatically a short
/// moment after the last change.
const RECOMPUTE_DEBOUNCE: f64 = 0.32;

/// Actions collected while drawing the UI and executed afterwards, so that UI
/// closures never need to call `&mut self` methods while borrowing fields.
pub(crate) enum UiAction {
    PickReference,
    PickBackground,
    UseBuiltinReference(usize),
    UseBuiltinBackground(usize),
    TogglePlay,
    RestartPreview,
    CancelJob,
    ResumeJob,
    StartExport(ExportKind),
    CancelExport,
    RevealExport(PathBuf),
    CloseExportModal,
    CloseError,
}

#[derive(Clone, Copy)]
enum Role {
    Reference,
    Background,
}

// ---------------------------------------------------------------------------
// Fonts & style
// ---------------------------------------------------------------------------

pub(crate) fn install_fonts(ctx: &egui::Context) {
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "pt_sans".to_owned(),
        Arc::new(egui::FontData::from_static(include_bytes!(
            "../../assets/fonts/PT_Sans-Web-Regular.ttf"
        ))),
    );
    fonts.font_data.insert(
        "pt_sans_bold".to_owned(),
        Arc::new(egui::FontData::from_static(include_bytes!(
            "../../assets/fonts/PT_Sans-Web-Bold.ttf"
        ))),
    );

    let proportional = fonts
        .families
        .entry(egui::FontFamily::Proportional)
        .or_default();
    proportional.insert(0, "pt_sans".to_owned());

    let mut bold_family = vec!["pt_sans_bold".to_owned()];
    bold_family.extend(proportional.iter().cloned());
    fonts
        .families
        .insert(egui::FontFamily::Name("bold".into()), bold_family);

    ctx.set_fonts(fonts);
}

pub(crate) fn install_style(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = PANEL_BG;
    visuals.window_fill = Color32::from_rgb(24, 24, 31);
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.extreme_bg_color = Color32::from_rgb(10, 10, 14);
    visuals.faint_bg_color = Color32::from_rgb(26, 26, 34);
    visuals.selection.bg_fill = Color32::from_rgb(88, 68, 160);
    visuals.selection.stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.hyperlink_color = ACCENT;
    visuals.window_corner_radius = egui::CornerRadius::same(14);

    visuals.widgets.noninteractive.bg_fill = CARD_BG;
    visuals.widgets.noninteractive.weak_bg_fill = CARD_BG;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.noninteractive.fg_stroke =
        Stroke::new(1.0_f32, Color32::from_rgb(228, 228, 238));

    visuals.widgets.inactive.bg_fill = Color32::from_rgb(38, 38, 50);
    visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(38, 38, 50);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(56, 56, 72));
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(232, 232, 240));
    visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(8);

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(54, 54, 72);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(54, 54, 72);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, ACCENT_DIM);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(8);

    visuals.widgets.active.bg_fill = Color32::from_rgb(72, 60, 116);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(72, 60, 116);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.active.corner_radius = egui::CornerRadius::same(8);

    visuals.widgets.open.bg_fill = Color32::from_rgb(46, 46, 62);
    visuals.widgets.open.weak_bg_fill = Color32::from_rgb(46, 46, 62);
    visuals.widgets.open.corner_radius = egui::CornerRadius::same(8);

    ctx.set_visuals(visuals);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.spacing.button_padding = egui::vec2(11.0, 5.0);
    style.spacing.slider_width = 96.0;
    style.spacing.interact_size.y = 26.0;
    style.text_styles.insert(
        egui::TextStyle::Body,
        FontId::new(15.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        egui::TextStyle::Button,
        FontId::new(15.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        egui::TextStyle::Small,
        FontId::new(12.5, FontFamily::Proportional),
    );
    ctx.set_style(style);
}

fn bold(size: f32, text: impl Into<String>) -> RichText {
    RichText::new(text)
        .family(FontFamily::Name("bold".into()))
        .size(size)
}

// ---------------------------------------------------------------------------
// Small drawing helpers
// ---------------------------------------------------------------------------

fn paint_spinner(
    painter: &egui::Painter,
    center: egui::Pos2,
    radius: f32,
    time: f32,
    color: Color32,
) {
    let segments = 16usize;
    let sweep = std::f32::consts::TAU * 0.72;
    let start = time * 4.0;
    let mut prev: Option<egui::Pos2> = None;
    for i in 0..=segments {
        let t = i as f32 / segments as f32;
        let ang = start + sweep * t;
        let p = center + egui::vec2(ang.cos(), ang.sin()) * radius;
        if let Some(prev) = prev {
            let alpha = (t * t * 255.0) as u8;
            painter.line_segment(
                [prev, p],
                Stroke::new(3.0_f32, color.gamma_multiply(alpha as f32 / 255.0)),
            );
        }
        prev = Some(p);
    }
    painter.circle_filled(center, 2.2, color);
}

fn crop_preview_texture(
    ctx: &egui::Context,
    tex_name: &str,
    image: &LoadedImage,
    crop: CropScale,
    size: u32,
    cache: &mut CropPreviewCache,
) -> TextureHandle {
    let key = (image.id, crop, size);
    if cache.key != Some(key) || cache.tex.is_none() {
        let cropped = crop.apply(&image.img, size);
        let color_image =
            egui::ColorImage::from_rgb([size as usize, size as usize], cropped.as_raw());
        match &mut cache.tex {
            Some(tex) => {
                tex.set(color_image, egui::TextureOptions::LINEAR);
            }
            None => {
                cache.tex = Some(ctx.load_texture(
                    format!("{tex_name}_tex_{}", image.id),
                    color_image,
                    egui::TextureOptions::LINEAR,
                ));
            }
        }
        cache.key = Some(key);
    }
    cache.tex.clone().expect("crop preview texture exists")
}

fn overlap_texture(
    ctx: &egui::Context,
    cache: &mut OverlapCache,
    reference: &LoadedImage,
    ref_crop: CropScale,
    background: &LoadedImage,
    bg_crop: CropScale,
) -> TextureHandle {
    const SIZE: u32 = 88;
    let key = (reference.id, ref_crop, background.id, bg_crop);
    if cache.key != Some(key) || cache.tex.is_none() {
        let a = ref_crop.apply(&reference.img, SIZE);
        let b = bg_crop.apply(&background.img, SIZE);
        let blended = blend_rgb_images(&a, &b, 0.5);
        let color_image =
            egui::ColorImage::from_rgb([SIZE as usize, SIZE as usize], blended.as_raw());
        match &mut cache.tex {
            Some(tex) => {
                tex.set(color_image, egui::TextureOptions::LINEAR);
            }
            None => {
                cache.tex = Some(ctx.load_texture(
                    "overlap_preview",
                    color_image,
                    egui::TextureOptions::LINEAR,
                ));
            }
        }
        cache.key = Some(key);
    }
    cache.tex.clone().expect("overlap texture exists")
}

/// Luminance-preserving blend of two images, copied from obamify.
fn blend_rgb_images(a: &RgbImage, b: &RgbImage, alpha: f32) -> RgbImage {
    assert_eq!(a.dimensions(), b.dimensions());
    let (w, h) = a.dimensions();
    let k = alpha.clamp(0.0, 1.0);
    let sigma = 1.5;
    let a_blur = image::imageops::blur(a, sigma);
    let b_blur = image::imageops::blur(b, sigma);

    let mut out = RgbImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let pa = a.get_pixel(x, y);
            let pb = b.get_pixel(x, y);
            let ga = a_blur.get_pixel(x, y);
            let gb = b_blur.get_pixel(x, y);

            let mut rgb = [0u8; 3];
            for c in 0..3 {
                let l = 0.5 * (ga[c] as f32 + gb[c] as f32);
                let ha = pa[c] as f32 - ga[c] as f32;
                let hb = pb[c] as f32 - gb[c] as f32;
                rgb[c] = (l + k * (ha + hb)).clamp(0.0, 255.0).round() as u8;
            }
            out.put_pixel(x, y, image::Rgb(rgb));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// App logic
// ---------------------------------------------------------------------------

impl KirillifyApp {
    fn current_params(&self) -> UiParams {
        UiParams {
            resolution: self.resolution,
            proximity: self.proximity,
            algorithm: self.algorithm,
            focus_subject: self.focus_subject,
            ref_crop: self.ref_crop,
            bg_crop: self.bg_crop,
        }
    }

    fn apply_params(&mut self, p: UiParams) {
        self.resolution = p.resolution;
        self.proximity = p.proximity;
        self.algorithm = p.algorithm;
        self.focus_subject = p.focus_subject;
        self.ref_crop = p.ref_crop;
        self.bg_crop = p.bg_crop;
        self.ref_preview.key = None;
        self.bg_preview.key = None;
        self.overlap_preview.key = None;
    }

    /// Marks the current result as outdated and schedules an automatic
    /// recalculation (immediately for uploads, debounced for sliders).
    fn on_settings_edited(&mut self, now: f64, immediate: bool) {
        if !self.both_images_loaded() || self.export.is_some() {
            return;
        }
        self.dirty = true;
        self.paused = false;
        self.overlap_preview.key = None;
        self.recompute_deadline = Some(if immediate {
            now
        } else {
            now + RECOMPUTE_DEBOUNCE
        });
    }

    fn load_reference(
        &mut self,
        name: String,
        img: Arc<RgbImage>,
        builtin: Option<&'static str>,
        now: f64,
        immediate: bool,
    ) {
        self.reference = Some(LoadedImage {
            id: self.next_image_id(),
            name,
            img,
            builtin,
        });
        self.ref_crop.reset();
        self.ref_preview.key = None;
        self.overlap_preview.key = None;
        if self.both_images_loaded() {
            self.on_settings_edited(now, immediate);
        }
    }

    fn load_background(
        &mut self,
        name: String,
        img: Arc<RgbImage>,
        builtin: Option<&'static str>,
        now: f64,
        immediate: bool,
    ) {
        self.background = Some(LoadedImage {
            id: self.next_image_id(),
            name,
            img,
            builtin,
        });
        self.bg_crop.reset();
        self.bg_preview.key = None;
        self.overlap_preview.key = None;
        if self.both_images_loaded() {
            self.on_settings_edited(now, immediate);
        }
    }

    fn pick_reference(&mut self, now: f64) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Выберите референс")
            .add_filter("Изображения", &["png", "jpg", "jpeg", "webp", "bmp"])
            .pick_file()
        {
            match assets::load_image_file(&path) {
                Ok(img) => {
                    let name = assets::display_name_from_path(&path);
                    self.load_reference(name, Arc::new(img), None, now, true);
                }
                Err(err) => self.error_message = Some(err),
            }
        }
    }

    fn pick_background(&mut self, now: f64) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Выберите фон")
            .add_filter("Изображения", &["png", "jpg", "jpeg", "webp", "bmp"])
            .pick_file()
        {
            match assets::load_image_file(&path) {
                Ok(img) => {
                    let name = assets::display_name_from_path(&path);
                    self.load_background(name, Arc::new(img), None, now, true);
                }
                Err(err) => self.error_message = Some(err),
            }
        }
    }

    /// Reads messages from the worker thread and applies a finished result.
    fn poll_job(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut finished: Option<Result<Preset, String>> = None;
        let mut interrupted = false;

        if let Some(job) = &self.job {
            loop {
                match job.rx.try_recv() {
                    Ok(ProgressMsg::Progress(p)) => self.last_progress = p,
                    Ok(ProgressMsg::UpdatePreview {
                        width,
                        height,
                        data,
                    }) => {
                        self.preview_image = image::ImageBuffer::from_vec(width, height, data);
                    }
                    Ok(ProgressMsg::Done(preset)) => {
                        finished = Some(Ok(preset));
                        break;
                    }
                    Ok(ProgressMsg::Error(err)) => {
                        finished = Some(Err(err));
                        break;
                    }
                    Ok(ProgressMsg::Cancelled) => {
                        interrupted = true;
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        interrupted = true;
                        break;
                    }
                }
            }
        }

        if let Some(result) = finished {
            self.job = None;
            match result {
                Ok(preset) => {
                    if !self.dirty && !self.paused {
                        self.apply_result(device, queue, preset, true);
                    }
                    // Otherwise the result is already outdated: a new run is
                    // scheduled and will replace the preview shortly.
                }
                Err(err) => {
                    self.preview_image = None;
                    self.dirty = false;
                    self.recompute_deadline = None;
                    self.paused = true;
                    self.restore_preview(device, queue, false);
                    self.error_message = Some(err);
                }
            }
        } else if interrupted && self.job.is_some() {
            self.job = None;
            self.preview_image = None;
            self.dirty = false;
            self.recompute_deadline = None;
            self.paused = true;
            self.restore_preview(device, queue, false);
            self.error_message = Some("Расчёт был прерван".to_owned());
        }
    }

    /// Starts the worker thread when both images are present and the settings
    /// changed since the last result.
    fn maybe_start_job(&mut self, now: f64, device: &wgpu::Device) {
        if self.export.is_some() || !self.both_images_loaded() || !self.dirty || self.paused {
            return;
        }
        let Some(deadline) = self.recompute_deadline else {
            return;
        };
        if now < deadline {
            return;
        }
        if let Some(job) = self.job.take() {
            job.cancel.store(true, Ordering::Relaxed);
        }
        self.start_job(device);
    }

    fn start_job(&mut self, device: &wgpu::Device) {
        let (Some(reference), Some(background)) =
            (self.reference.as_ref(), self.background.as_ref())
        else {
            return;
        };
        let sidelen = self.resolution;
        let input = JobInput {
            reference_id: reference.id,
            reference: Arc::clone(&reference.img),
            background: Arc::clone(&background.img),
            target_crop: self.ref_crop,
            source_crop: self.bg_crop,
            sidelen,
            proximity_importance: effective_proximity(self.proximity, sidelen),
            algorithm: self.algorithm,
            focus_subject: self.focus_subject,
        };

        let (tx, rx) = mpsc::sync_channel::<ProgressMsg>(4);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_worker = Arc::clone(&cancel);
        std::thread::spawn(move || {
            let mut sink = tx;
            let result = calculate::process(&input, &mut sink, &cancel_worker);
            if let Err(err) = result {
                let _ = sink.send(ProgressMsg::Error(err.to_string()));
            }
        });

        self.job = Some(JobHandle { rx, cancel });
        self.preview_image = None;
        self.last_progress = 0.0;
        self.preview.playing = false;
        self.recompute_deadline = None;
        // This job is computing the current settings; any edit made from now
        // on marks the result as outdated again via `on_settings_edited`.
        self.dirty = false;
        self.resize_canvas(device, (sidelen, sidelen));
    }

    /// Stops the current worker (if any) and returns to the last good result.
    fn cancel_computation(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if let Some(job) = self.job.take() {
            job.cancel.store(true, Ordering::Relaxed);
        }
        self.preview_image = None;
        self.last_progress = 0.0;
        self.dirty = false;
        self.recompute_deadline = None;

        if let Some((preset, params)) = self
            .last_good
            .as_ref()
            .map(|g| (g.preset.clone(), g.params))
        {
            self.apply_params(params);
            self.apply_result(device, queue, preset, true);
            self.preview.restart(false);
        } else {
            self.paused = true;
        }
    }

    /// Shows a finished (not outdated) computation result and restarts the
    /// animation preview.
    fn apply_result(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: Preset,
        save_good: bool,
    ) {
        let params = self.current_params();
        self.job = None;
        self.preview_image = None;
        self.resize_canvas(device, (PREVIEW_RESOLUTION, PREVIEW_RESOLUTION));
        self.gpu.change_sim(device, queue, preset.clone());
        self.preview.restart(true);
        self.last_settle_steps = None;
        self.last_progress = 0.0;
        self.dirty = false;
        self.paused = false;
        self.recompute_deadline = None;
        if save_good {
            self.last_good = Some(LastGood { preset, params });
        }
    }

    /// Restores the GPU state and the animation from `last_good`, if there is
    /// one. Used after exports, errors and cancellations.
    fn restore_preview(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, autoplay: bool) {
        self.export_readback = None;
        self.preview_image = None;
        if let Some(preset) = self.last_good.as_ref().map(|g| g.preset.clone()) {
            self.resize_canvas(device, (PREVIEW_RESOLUTION, PREVIEW_RESOLUTION));
            self.gpu.change_sim(device, queue, preset);
            self.preview.restart(autoplay);
        }
    }

    fn restart_preview(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if let Some(preset) = self.last_good.as_ref().map(|g| g.preset.clone()) {
            self.gpu.change_sim(device, queue, preset);
            self.preview.restart(true);
        }
    }

    fn toggle_play(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if self.preview.playing {
            self.preview.playing = false;
        } else if self.preview.finished {
            self.restart_preview(device, queue);
        } else {
            self.preview.playing = true;
        }
    }

    /// Advances the preview animation according to the playback speed.
    fn advance_preview(&mut self, ctx: &egui::Context, device: &wgpu::Device, queue: &wgpu::Queue) {
        if !self.preview.playing || self.last_good.is_none() {
            return;
        }
        let dt = ctx.input(|i| i.stable_dt).clamp(0.0, 0.1);

        if self.preview.finished {
            if self.looping {
                self.preview.hold_time += dt;
                if self.preview.hold_time >= 1.0 {
                    self.change_sim_from_last_good(device, queue);
                    self.preview.restart(true);
                }
            } else {
                self.preview.playing = false;
            }
            return;
        }

        self.preview.step_accum += dt * SIM_HZ * self.playback_speed;
        let mut steps = self.preview.step_accum.floor() as u32;
        self.preview.step_accum -= steps as f32;
        // Never simulate huge amounts in one frame after a lag spike.
        steps = steps.min(120);

        for _ in 0..steps {
            self.gpu.sim.update(&mut self.gpu.seeds, self.gpu.size.0);
            self.preview.steps_done += 1;
            if self.preview.steps_done > 20
                && self.gpu.sim.is_settled(&self.gpu.seeds, self.gpu.size.0)
            {
                self.preview.finished = true;
                self.preview.hold_time = 0.0;
                self.last_settle_steps = Some(self.preview.steps_done);
                if !self.looping {
                    self.preview.playing = false;
                }
                break;
            }
        }
    }

    /// Resizes the GPU canvas. The egui texture registration has to be renewed
    /// afterwards because the underlying wgpu texture is replaced.
    fn resize_canvas(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        self.gpu.resize_textures(device, size, false);
        self.tex_dirty = true;
    }

    fn change_sim_from_last_good(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if let Some(preset) = self.last_good.as_ref().map(|g| g.preset.clone()) {
            self.gpu.change_sim(device, queue, preset);
        }
    }

    /// Updates the GPU canvas content for this frame: either the algorithm
    /// preview, the morph animation, or the frames of an active export.
    fn step_gpu(&mut self, rs: &egui_wgpu::RenderState, ctx: &egui::Context) {
        if self.export.is_some() {
            self.step_export(rs);
            return;
        }

        if self.preview_image.is_some() || self.job.is_some() {
            // Algorithm preview mode: show intermediate results from the worker.
            if let Some(img) = &self.preview_image {
                self.gpu.upload_preview_image(&rs.queue, img);
            }
            return;
        }

        if self.last_good.is_none() {
            return;
        }

        // Animation preview mode.
        self.advance_preview(ctx, &rs.device, &rs.queue);
        if self.preview_image.is_some() || self.job.is_some() {
            return;
        }
        self.gpu.upload_seeds(&rs.queue);
        self.gpu.run_gpu(&rs.device, &rs.queue);
    }

    // -----------------------------------------------------------------------
    // Export
    // -----------------------------------------------------------------------

    fn start_export(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, kind: ExportKind) {
        if self.last_good.is_none() {
            return;
        }
        let (Some(reference), Some(background)) =
            (self.reference.as_ref(), self.background.as_ref())
        else {
            return;
        };

        let base = format!(
            "kirillify_{}_na_{}",
            assets::sanitize_file_name(&reference.name),
            assets::sanitize_file_name(&background.name)
        );
        let Some(mut path) = rfd::FileDialog::new()
            .set_title(format!("Сохранить {}", kind.label()))
            .add_filter(kind.label(), &[kind.extension()])
            .set_file_name(format!("{base}.{}", kind.extension()))
            .save_file()
        else {
            return;
        };
        if path.extension().is_none() {
            path.set_extension(kind.extension());
        }

        self.begin_export(kind, path, device, queue);
    }

    /// Prepares the GPU canvas and encoder for an export to `path`. The actual
    /// recording happens incrementally in `step_export` while the UI stays
    /// responsive and shows progress.
    fn begin_export(
        &mut self,
        kind: ExportKind,
        path: PathBuf,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) {
        let Some(preset) = self.last_good.as_ref().map(|g| g.preset.clone()) else {
            return;
        };
        let speed = self.playback_speed;
        let encoder = match ExportEncoder::new(kind, &self.gpu.colors, speed) {
            Ok(enc) => enc,
            Err(err) => {
                self.export_modal = Some(ExportModal::Error(err));
                return;
            }
        };

        let steps_per_frame = kind.steps_per_frame(speed).max(0.01);
        let settle_hint = self.last_settle_steps.unwrap_or(700).max(60);
        let hold_frames = kind.hold_frames(speed);
        let estimated_frames =
            ((settle_hint as f32 / steps_per_frame).ceil() as u32 + hold_frames + 2)
                .clamp(20, MAX_EXPORT_FRAMES);

        self.preview_image = None;
        self.export_readback = None;
        self.preview.playing = false;
        self.export = Some(ExportState {
            kind,
            path,
            encoder,
            speed,
            frame_index: 0,
            step_accum: 0.0,
            hold_frames_left: hold_frames,
            holding: false,
            total_steps: 0,
            estimated_frames,
        });
        self.resize_canvas(device, (kind.resolution(), kind.resolution()));
        self.gpu.change_sim(device, queue, preset);
    }

    fn cancel_export(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.export = None;
        self.export_readback = None;
        self.restore_preview(device, queue, true);
    }

    fn step_export(&mut self, rs: &egui_wgpu::RenderState) {
        let device = &rs.device;
        let queue = &rs.queue;

        // 1) Finish a pending readback and feed it to the encoder.
        if let Some(rb) = self.export_readback.take() {
            if let Some(rgba) = GpuCanvas::poll_readback(&rb) {
                self.handle_export_frame(&rgba, device, queue);
                if self.export.is_none() {
                    return;
                }
            } else {
                self.export_readback = Some(rb);
            }
        }

        // 2) Render the current simulation state and start the next readback.
        if self.export.is_some() && self.export_readback.is_none() {
            self.gpu.run_gpu(device, queue);
            self.export_readback = Some(self.gpu.begin_readback(device, queue));
        }
    }

    fn handle_export_frame(&mut self, rgba: &[u8], device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut encode_error: Option<String> = None;
        let mut done = false;

        {
            let export = self.export.as_mut().expect("export is active");
            if let Err(err) = export.encoder.add_frame(rgba) {
                encode_error = Some(err);
            } else {
                export.frame_index += 1;
                let kind = export.kind;
                let speed = export.speed;
                let size_limit_hit = export.encoder.size_limit_hit();

                if size_limit_hit || export.frame_index >= MAX_EXPORT_FRAMES {
                    done = true;
                } else if export.holding {
                    if export.hold_frames_left <= 1 {
                        done = true;
                    } else {
                        export.hold_frames_left -= 1;
                    }
                } else {
                    export.step_accum += kind.steps_per_frame(speed);
                    let total_steps = export.step_accum.floor();
                    let steps = (total_steps as u32).min(60);
                    export.step_accum -= steps as f32;

                    for _ in 0..steps {
                        self.gpu.sim.update(&mut self.gpu.seeds, self.gpu.size.0);
                        export.total_steps += 1;
                        if export.total_steps > 20
                            && self.gpu.sim.is_settled(&self.gpu.seeds, self.gpu.size.0)
                        {
                            export.holding = true;
                            export.hold_frames_left = kind.hold_frames(speed);
                            break;
                        }
                    }
                }

                if !done {
                    self.gpu.upload_seeds(queue);
                }
            }
        }

        if let Some(err) = encode_error {
            self.export = None;
            self.export_readback = None;
            self.restore_preview(device, queue, true);
            self.export_modal = Some(ExportModal::Error(err));
            return;
        }

        if done {
            let export = self.export.take().expect("export is active");
            let path = export.path;
            let result = export.encoder.finish(&path);
            self.export_readback = None;
            self.restore_preview(device, queue, true);
            self.export_modal = Some(match result {
                Ok(()) => ExportModal::Done(path),
                Err(err) => ExportModal::Error(err),
            });
        }
    }

    fn run_actions(
        &mut self,
        actions: Vec<UiAction>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        now: f64,
    ) {
        for action in actions {
            match action {
                UiAction::PickReference => self.pick_reference(now),
                UiAction::PickBackground => self.pick_background(now),
                UiAction::UseBuiltinReference(i) => {
                    if let Some(entry) = self.builtin_refs.get(i) {
                        let name = entry.name.to_owned();
                        let img = Arc::clone(&entry.img);
                        self.load_reference(name, img, Some(entry.name), now, true);
                    }
                }
                UiAction::UseBuiltinBackground(i) => {
                    if let Some(entry) = self.builtin_bgs.get(i) {
                        let name = entry.name.to_owned();
                        let img = Arc::clone(&entry.img);
                        self.load_background(name, img, Some(entry.name), now, true);
                    }
                }
                UiAction::TogglePlay => self.toggle_play(device, queue),
                UiAction::RestartPreview => self.restart_preview(device, queue),
                UiAction::CancelJob => self.cancel_computation(device, queue),
                UiAction::ResumeJob => {
                    self.paused = false;
                    self.on_settings_edited(now, true);
                }
                UiAction::StartExport(kind) => self.start_export(device, queue, kind),
                UiAction::CancelExport => self.cancel_export(device, queue),
                UiAction::RevealExport(path) => {
                    let _ = opener::reveal(&path);
                }
                UiAction::CloseExportModal => self.export_modal = None,
                UiAction::CloseError => self.error_message = None,
            }
        }
    }

    // -----------------------------------------------------------------------
    // UI panels
    // -----------------------------------------------------------------------

    fn top_bar_ui(&mut self, ctx: &egui::Context, actions: &mut Vec<UiAction>) {
        let exporting = self.export.is_some();
        egui::TopBottomPanel::top("top_bar")
            .frame(
                egui::Frame::new()
                    .fill(PANEL_BG)
                    .inner_margin(egui::Margin::symmetric(14, 9)),
            )
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.label(bold(21.0, "kirillify").color(ACCENT));
                    ui.separator();

                    if ui
                        .add_enabled(!exporting, egui::Button::new("Загрузить референс"))
                        .on_hover_text(
                            "Фото, в которое будем превращать (например, портрет Кирилла)",
                        )
                        .clicked()
                    {
                        actions.push(UiAction::PickReference);
                    }
                    if ui
                        .add_enabled(!exporting, egui::Button::new("Загрузить фон"))
                        .on_hover_text("Картинка, которую будем превращать в референс")
                        .clicked()
                    {
                        actions.push(UiAction::PickBackground);
                    }

                    if !self.both_images_loaded() {
                        return;
                    }
                    ui.separator();

                    let anim_ready = self.last_good.is_some()
                        && self.preview_image.is_none()
                        && self.job.is_none()
                        && !exporting;

                    let play_label = if self.preview.playing {
                        "Пауза"
                    } else {
                        "Играть"
                    };
                    if ui
                        .add_enabled(anim_ready, egui::Button::new(play_label))
                        .on_hover_text("Запустить или остановить предпросмотр")
                        .clicked()
                    {
                        actions.push(UiAction::TogglePlay);
                    }
                    if ui
                        .add_enabled(anim_ready, egui::Button::new("Заново"))
                        .on_hover_text("Проиграть превращение с начала")
                        .clicked()
                    {
                        actions.push(UiAction::RestartPreview);
                    }
                    let loop_changed = ui
                        .add_enabled(anim_ready, egui::Checkbox::new(&mut self.looping, "повтор"))
                        .on_hover_text("Повторять предпросмотр по кругу")
                        .changed();
                    if loop_changed && self.looping && self.preview.finished {
                        self.preview.hold_time = 0.0;
                        self.preview.playing = true;
                    }

                    ui.separator();
                    ui.label(RichText::new("скорость").color(TEXT_DIM));
                    ui.add_enabled_ui(anim_ready, |ui| {
                        ui.spacing_mut().slider_width = 110.0;
                        ui.add(
                            egui::Slider::new(&mut self.playback_speed, 0.25..=4.0)
                                .logarithmic(true)
                                .show_value(false),
                        )
                        .on_hover_text("Скорость предпросмотра и экспорта");
                    });
                    ui.label(format!("{:.2}×", self.playback_speed));

                    ui.separator();
                    let export_ready = self.last_good.is_some()
                        && self.preview_image.is_none()
                        && self.job.is_none()
                        && !self.paused
                        && !exporting;
                    if ui
                        .add_enabled(export_ready, egui::Button::new(bold(15.0, "Экспорт GIF")))
                        .on_hover_text("Сохранить анимацию в GIF (360×360)")
                        .on_disabled_hover_text("Дождитесь окончания расчёта")
                        .clicked()
                    {
                        actions.push(UiAction::StartExport(ExportKind::Gif));
                    }
                    if ui
                        .add_enabled(export_ready, egui::Button::new(bold(15.0, "Экспорт MP4")))
                        .on_hover_text("Сохранить видео в MP4 (720×720, H.264)")
                        .on_disabled_hover_text("Дождитесь окончания расчёта")
                        .clicked()
                    {
                        actions.push(UiAction::StartExport(ExportKind::Mp4));
                    }
                });
            });
    }

    #[allow(clippy::too_many_arguments)]
    fn crop_section(
        ui: &mut egui::Ui,
        title: &str,
        tex_name: &str,
        image: &LoadedImage,
        builtin_names: &[String],
        crop: &mut CropScale,
        cache: &mut CropPreviewCache,
        actions: &mut Vec<UiAction>,
        make_action: impl Fn(usize) -> UiAction,
    ) -> bool {
        let mut changed = false;

        ui.horizontal(|ui| {
            ui.label(bold(13.0, title).color(TEXT_DIM));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let selected = match image.builtin {
                    Some(name) => format!("встроенный: {name}"),
                    None => "встроенный".to_owned(),
                };
                egui::ComboBox::from_id_salt(format!("{tex_name}_builtin_combo"))
                    .width(150.0)
                    .selected_text(selected)
                    .show_ui(ui, |ui| {
                        for (i, name) in builtin_names.iter().enumerate() {
                            if ui.button(name).clicked() {
                                actions.push(make_action(i));
                                ui.close();
                            }
                        }
                    })
                    .response
                    .on_hover_text("Выбрать картинку из папки pics");
            });
        });

        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 10.0;
            let tex = crop_preview_texture(ui.ctx(), tex_name, image, *crop, 112, cache);
            ui.add(
                egui::Image::new((tex.id(), egui::vec2(112.0, 112.0)))
                    .corner_radius(12.0)
                    .fit_to_exact_size(egui::vec2(112.0, 112.0)),
            );

            ui.vertical(|ui| {
                ui.add_space(2.0);
                ui.label(bold(14.5, assets::truncate_name(&image.name, 20)))
                    .on_hover_text(&image.name);
                ui.add_space(2.0);
                let mut reset = false;
                changed |= ui
                    .add(
                        egui::Slider::new(&mut crop.scale, 1.0..=5.0)
                            .show_value(false)
                            .text("масштаб"),
                    )
                    .on_hover_text("Приблизить или отдалить кадр")
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut crop.x, -1.0..=1.0)
                            .show_value(false)
                            .text("сдвиг X"),
                    )
                    .on_hover_text("Сдвинуть кадр по горизонтали")
                    .changed();
                changed |= ui
                    .add(
                        egui::Slider::new(&mut crop.y, -1.0..=1.0)
                            .show_value(false)
                            .text("сдвиг Y"),
                    )
                    .on_hover_text("Сдвинуть кадр по вертикали")
                    .changed();
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!crop.is_identity(), egui::Button::new("Сбросить обрезку"))
                        .clicked()
                    {
                        reset = true;
                    }
                    if reset {
                        crop.reset();
                        changed = true;
                    }
                });
            });
        });

        changed
    }

    fn side_panel_ui(&mut self, ctx: &egui::Context, actions: &mut Vec<UiAction>, now: f64) {
        let exporting = self.export.is_some();
        let mut changed = false;

        egui::SidePanel::left("settings_panel")
            .resizable(false)
            .exact_width(352.0)
            .frame(
                egui::Frame::new()
                    .fill(PANEL_BG)
                    .inner_margin(egui::Margin::symmetric(14, 12)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.add_enabled_ui(!exporting, |ui| {
                            let (Some(reference), Some(background)) =
                                (self.reference.as_ref(), self.background.as_ref())
                            else {
                                return;
                            };

                            let ref_builtin_names: Vec<String> = self
                                .builtin_refs
                                .iter()
                                .map(|e| e.name.to_owned())
                                .collect();
                            changed |= Self::crop_section(
                                ui,
                                "РЕФЕРЕНС",
                                "ref",
                                reference,
                                &ref_builtin_names,
                                &mut self.ref_crop,
                                &mut self.ref_preview,
                                actions,
                                UiAction::UseBuiltinReference,
                            );

                            ui.add_space(4.0);
                            ui.separator();
                            ui.add_space(4.0);

                            let bg_builtin_names: Vec<String> = self
                                .builtin_bgs
                                .iter()
                                .map(|e| e.name.to_owned())
                                .collect();
                            changed |= Self::crop_section(
                                ui,
                                "ФОН",
                                "bg",
                                background,
                                &bg_builtin_names,
                                &mut self.bg_crop,
                                &mut self.bg_preview,
                                actions,
                                UiAction::UseBuiltinBackground,
                            );

                            ui.add_space(4.0);
                            ui.separator();
                            ui.add_space(4.0);

                            ui.label(bold(13.0, "НАСТРОЙКИ").color(TEXT_DIM));
                            ui.add_space(2.0);
                            let grid_range = if self.algorithm == Algorithm::Optimal {
                                MIN_OPTIMAL_GRID..=MAX_OPTIMAL_GRID
                            } else {
                                MIN_GRID..=MAX_GRID
                            };
                            changed |= ui
                                .add(
                                    egui::Slider::new(&mut self.resolution, grid_range)
                                        .step_by(8.0)
                                        .text("разрешение"),
                                )
                                .on_hover_text(
                                    "Сколько ячеек по стороне у картинки. Больше — детальнее и медленнее.",
                                )
                                .changed();
                            changed |= ui
                                .add(
                                    egui::Slider::new(
                                        &mut self.proximity,
                                        MIN_PROXIMITY..=MAX_PROXIMITY,
                                    )
                                    .text("сохранение фона"),
                                )
                                .on_hover_text(
                                    "Насколько далеко могут разлетаться пиксели. Больше — движение компактнее, картинка мягче и ближе к исходному фону. Меньше — пиксели подбираются в первую очередь по цвету, сходство с референсом сильнее.",
                                )
                                .changed();

                            ui.horizontal(|ui| {
                                ui.label("алгоритм");
                                let before = self.algorithm;
                                egui::ComboBox::from_id_salt("algorithm_combo")
                                    .width(150.0)
                                    .selected_text(self.algorithm.label())
                                    .show_ui(ui, |ui| {
                                        if ui.button("быстрый").clicked() {
                                            self.algorithm = Algorithm::Genetic;
                                            ui.close();
                                        }
                                        if ui.button("оптимальный").clicked() {
                                            self.algorithm = Algorithm::Optimal;
                                            ui.close();
                                        }
                                    });
                                if before != self.algorithm {
                                    if self.algorithm == Algorithm::Optimal {
                                        self.resolution = MAX_OPTIMAL_GRID;
                                    }
                                    changed = true;
                                }
                            });
                            ui.label(
                                RichText::new(
                                    "Быстрый ищет удачное расположение пикселей перестановками, оптимальный — точный, но медленный.",
                                )
                                .size(12.0)
                                .color(TEXT_DIM),
                            );
                            if self.algorithm == Algorithm::Optimal {
                                ui.label(
                                    RichText::new(
                                        "Оптимальный алгоритм работает до 64×64; на максимуме расчёт может занять примерно полминуты.",
                                    )
                                    .size(12.5)
                                    .color(Color32::from_rgb(255, 190, 90)),
                                );
                            }

                            ui.add_space(2.0);
                            let focus_changed = ui
                                .checkbox(&mut self.focus_subject, "только лицо и тело")
                                .on_hover_text(
                                    "Нейросеть находит главный объект на референсе (обычно человека) и переносит только его: фон референса не воспроизводится. Выключи, чтобы превращать картинку в референс целиком.",
                                )
                                .changed();
                            if focus_changed {
                                changed = true;
                            }
                            ui.label(
                                RichText::new(if self.focus_subject {
                                    "На референсе выделяется главный объект — обычно это человек. Остальное остаётся от фона."
                                } else {
                                    "Переносится весь референс целиком, включая его фон."
                                })
                                .size(12.0)
                                .color(TEXT_DIM),
                            );

                            ui.add_space(4.0);
                            ui.separator();
                            ui.add_space(2.0);

                            let tex = overlap_texture(
                                ui.ctx(),
                                &mut self.overlap_preview,
                                reference,
                                self.ref_crop,
                                background,
                                self.bg_crop,
                            );
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::Image::new((tex.id(), egui::vec2(88.0, 88.0)))
                                        .corner_radius(10.0)
                                        .fit_to_exact_size(egui::vec2(88.0, 88.0)),
                                );
                                ui.vertical(|ui| {
                                    ui.add_space(4.0);
                                    ui.label(bold(13.0, "СОВМЕЩЕНИЕ 50/50").color(TEXT_DIM));
                                    ui.label(
                                        RichText::new(
                                            "Смесь референса и фона. Если на фото лица — совмести глаза, чтобы обрезка получилась удачной.",
                                        )
                                        .size(12.5)
                                        .color(TEXT_DIM),
                                    );
                                });
                            });
                        });
                    });
            });

        if changed {
            self.on_settings_edited(now, false);
        }
    }

    fn onboarding_card(
        &mut self,
        ui: &mut egui::Ui,
        role: Role,
        card_width: f32,
        actions: &mut Vec<UiAction>,
    ) {
        egui::Frame::new()
            .fill(CARD_BG)
            .stroke(Stroke::new(1.0_f32, BORDER))
            .corner_radius(18.0)
            .inner_margin(egui::Margin::same(16))
            .show(ui, |ui| {
                ui.vertical(|ui| {
                ui.set_width(card_width - 32.0);

                let (title, subtitle, button_text, action) = match role {
                    Role::Reference => (
                        "Референс",
                        "На кого превращаем. Лучше всего подойдут портреты, где хорошо видно лицо.",
                        "Загрузить референс",
                        UiAction::PickReference,
                    ),
                    Role::Background => (
                        "Фон",
                        "Картинка, из пикселей которой соберём референс. Чем контрастнее и цветастее — тем интереснее.",
                        "Загрузить фон",
                        UiAction::PickBackground,
                    ),
                };

                ui.label(bold(20.0, title));
                ui.label(RichText::new(subtitle).color(TEXT_DIM).size(13.5));
                ui.add_space(8.0);

                let loaded = match role {
                    Role::Reference => self.reference.as_ref(),
                    Role::Background => self.background.as_ref(),
                };

                if let Some(image) = loaded {
                    let tex = match role {
                        Role::Reference => crop_preview_texture(
                            ui.ctx(),
                            "ref_card",
                            image,
                            self.ref_crop,
                            104,
                            &mut self.ref_preview,
                        ),
                        Role::Background => crop_preview_texture(
                            ui.ctx(),
                            "bg_card",
                            image,
                            self.bg_crop,
                            104,
                            &mut self.bg_preview,
                        ),
                    };
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::Image::new((tex.id(), egui::vec2(104.0, 104.0)))
                                .corner_radius(12.0)
                                .fit_to_exact_size(egui::vec2(104.0, 104.0)),
                        );
                        ui.vertical(|ui| {
                            ui.add_space(6.0);
                            ui.label(bold(15.0, assets::truncate_name(&image.name, 22)));
                            ui.label(RichText::new("выбрано — можно заменить").color(ACCENT).size(13.0));
                        });
                    });
                } else {
                    let (rect, _) = ui.allocate_exact_size(
                        egui::vec2(ui.available_width(), 104.0),
                        egui::Sense::hover(),
                    );
                    let painter = ui.painter_at(rect);
                    painter.rect_filled(rect, 12.0, Color32::from_rgb(17, 17, 23));
                    painter.rect_stroke(
                        rect,
                        12.0,
                        Stroke::new(1.0_f32, BORDER),
                        egui::StrokeKind::Inside,
                    );
                    painter.text(
                        rect.center(),
                        Align2::CENTER_CENTER,
                        "пока ничего не выбрано",
                        FontId::new(14.0, FontFamily::Proportional),
                        TEXT_DIM,
                    );
                }

                ui.add_space(8.0);
                let btn = egui::Button::new(bold(15.5, button_text))
                    .fill(ACCENT_DIM)
                    .stroke(Stroke::new(1.0_f32, ACCENT))
                    .min_size(egui::vec2(ui.available_width(), 36.0));
                if ui.add(btn).clicked() {
                    actions.push(action);
                }

                ui.add_space(10.0);
                ui.label(RichText::new("или выбери встроенный:").color(TEXT_DIM).size(12.5));
                ui.add_space(2.0);
                ui.horizontal_wrapped(|ui| {
                    let is_reference = matches!(role, Role::Reference);
                    let builtins = if is_reference {
                        &self.builtin_refs
                    } else {
                        &self.builtin_bgs
                    };
                    let selected_builtin = if is_reference {
                        self.reference.as_ref().and_then(|i| i.builtin)
                    } else {
                        self.background.as_ref().and_then(|i| i.builtin)
                    };
                    for (i, entry) in builtins.iter().enumerate() {
                        let selected = selected_builtin == Some(entry.name);
                        let resp = ui
                            .add(
                                egui::Image::new(&entry.thumb)
                                    .fit_to_exact_size(egui::vec2(58.0, 58.0))
                                    .corner_radius(9.0)
                                    .sense(egui::Sense::click()),
                            )
                            .on_hover_text(entry.name);
                        if selected {
                            ui.painter().rect_stroke(
                                resp.rect.expand(2.0),
                                10.0,
                                Stroke::new(2.0_f32, ACCENT),
                                egui::StrokeKind::Outside,
                            );
                        }
                        if resp.clicked() {
                            actions.push(if is_reference {
                                UiAction::UseBuiltinReference(i)
                            } else {
                                UiAction::UseBuiltinBackground(i)
                            });
                        }
                    }
                });
                });
            });
    }

    fn onboarding_ui(&mut self, ui: &mut egui::Ui, actions: &mut Vec<UiAction>) {
        let avail = ui.available_size();
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.with_layout(egui::Layout::top_down(egui::Align::Center), |ui| {
                    ui.add_space((avail.y * 0.03).clamp(6.0, 36.0));
                    ui.label(
                        bold(30.0, "Преврати любую картинку в Кирилла")
                            .color(Color32::from_rgb(240, 240, 248)),
                    );
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(
                            "Загрузи референс и фон — алгоритм запустится сам, как только будут готовы обе фотографии.",
                        )
                        .color(TEXT_DIM)
                        .size(15.5),
                    );
                    ui.add_space(20.0);

                    let wide = avail.x >= 780.0;
                    let card_w = if wide {
                        ((avail.x - 44.0) / 2.0).clamp(330.0, 440.0)
                    } else {
                        (avail.x - 8.0).clamp(280.0, 520.0)
                    };
                    if wide {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 18.0;
                            self.onboarding_card(ui, Role::Reference, card_w, actions);
                            self.onboarding_card(ui, Role::Background, card_w, actions);
                        });
                    } else {
                        self.onboarding_card(ui, Role::Reference, card_w, actions);
                        ui.add_space(14.0);
                        self.onboarding_card(ui, Role::Background, card_w, actions);
                    }
                    ui.add_space(16.0);
                });
            });
    }

    fn central_ui(&mut self, ctx: &egui::Context, actions: &mut Vec<UiAction>) {
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(11, 11, 15))
                    .inner_margin(egui::Margin::same(16)),
            )
            .show(ctx, |ui| {
                if !self.both_images_loaded() {
                    self.onboarding_ui(ui, actions);
                    return;
                }

                let exporting = self.export.is_some();
                let algo_mode = self.job.is_some() || self.preview_image.is_some();
                let anim_mode = self.last_good.is_some() && !algo_mode;
                // While waiting for the first intermediate image there is
                // nothing to show yet, so use the placeholder instead of the
                // freshly allocated (black) color texture.
                let waiting_for_preview = self.job.is_some() && self.preview_image.is_none();
                let has_tex = self.egui_tex_id.is_some()
                    && !waiting_for_preview
                    && (self.preview_image.is_some() || anim_mode);

                let avail = ui.available_size();
                let strip_h = 46.0;
                let side = avail.x.min(avail.y - strip_h - 6.0).max(180.0).floor();

                ui.vertical_centered(|ui| {
                    if has_tex {
                        let id = self.egui_tex_id.expect("texture is registered");
                        let resp = ui.add(
                            egui::Image::new((id, egui::vec2(side, side)))
                                .corner_radius(18.0)
                                .fit_to_exact_size(egui::vec2(side, side)),
                        );
                        ui.painter().rect_stroke(
                            resp.rect,
                            18.0,
                            Stroke::new(1.0_f32, BORDER),
                            egui::StrokeKind::Inside,
                        );
                    } else {
                        let (rect, _) =
                            ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::hover());
                        let painter = ui.painter_at(rect);
                        painter.rect_filled(rect, 18.0, CARD_BG);
                        painter.rect_stroke(
                            rect,
                            18.0,
                            Stroke::new(1.0_f32, BORDER),
                            egui::StrokeKind::Inside,
                        );
                        if self.paused {
                            painter.text(
                                rect.center(),
                                Align2::CENTER_CENTER,
                                "Расчёт отменён",
                                FontId::new(20.0, FontFamily::Proportional),
                                Color32::from_rgb(224, 224, 234),
                            );
                        } else {
                            let time = ui.input(|i| i.time) as f32;
                            paint_spinner(
                                &painter,
                                rect.center() - egui::vec2(0.0, 18.0),
                                15.0,
                                time,
                                ACCENT,
                            );
                            painter.text(
                                rect.center() + egui::vec2(0.0, 22.0),
                                Align2::CENTER_CENTER,
                                "Вычисляем…",
                                FontId::new(19.0, FontFamily::Proportional),
                                TEXT_DIM,
                            );
                        }
                    }

                    ui.add_space(10.0);
                    ui.allocate_ui_with_layout(
                        egui::vec2(side, strip_h),
                        egui::Layout::left_to_right(egui::Align::Center),
                        |ui| {
                            if exporting {
                                if let Some(export) = &self.export {
                                    ui.label(
                                        RichText::new(format!(
                                            "Экспорт {}… кадр {}",
                                            export.kind.label(),
                                            export.frame_index + 1
                                        ))
                                        .color(TEXT_DIM),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.button("Отменить экспорт").clicked()
                                            {
                                                actions.push(UiAction::CancelExport);
                                            }
                                        },
                                    );
                                }
                            } else if self.job.is_some() {
                                let progress = if self.last_progress <= 0.0 {
                                    0.02
                                } else {
                                    self.last_progress.clamp(0.0, 1.0)
                                };
                                ui.add(
                                    egui::ProgressBar::new(progress)
                                        .animate(true)
                                        .show_percentage()
                                        .desired_width((side - 122.0).max(120.0)),
                                );
                                if ui
                                    .button("Отменить")
                                    .on_hover_text(
                                        "Остановить расчёт и вернуться к предыдущему результату",
                                    )
                                    .clicked()
                                {
                                    actions.push(UiAction::CancelJob);
                                }
                            } else if self.paused {
                                if ui.button("Запустить снова").clicked() {
                                    actions.push(UiAction::ResumeJob);
                                }
                                ui.label(
                                    RichText::new(
                                        "Расчёт остановлен. Измени настройки или запусти ещё раз.",
                                    )
                                    .color(TEXT_DIM)
                                    .size(13.0),
                                );
                            } else if let Some(good) = &self.last_good {
                                let p = good.params;
                                let ref_name = self
                                    .reference
                                    .as_ref()
                                    .map(|i| i.name.clone())
                                    .unwrap_or_default();
                                let bg_name = self
                                    .background
                                    .as_ref()
                                    .map(|i| i.name.clone())
                                    .unwrap_or_default();
                                let caption = format!(
                                    "{} · {} · {}×{} · алгоритм: {}",
                                    ref_name,
                                    bg_name,
                                    p.resolution,
                                    p.resolution,
                                    p.algorithm.label()
                                );
                                ui.label(RichText::new(caption).color(TEXT_DIM).size(13.0));
                                if self.dirty {
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            ui.label(
                                                RichText::new("обновляем…")
                                                    .color(ACCENT)
                                                    .size(13.0),
                                            );
                                        },
                                    );
                                }
                            }
                        },
                    );
                });
            });
    }

    fn modals_ui(&mut self, ctx: &egui::Context, actions: &mut Vec<UiAction>) {
        if let Some(export) = &self.export {
            let progress = if export.holding {
                0.99
            } else {
                ((export.frame_index as f32 + 1.0) / export.estimated_frames.max(1) as f32)
                    .min(0.97)
            };
            let title = format!("Экспорт {}", export.kind.label());
            let frames_text = format!(
                "{} из ~{} кадров",
                export.frame_index + 1,
                export.estimated_frames
            );
            let mut cancel = false;
            egui::Modal::new(egui::Id::new("export_progress_modal")).show(ctx, |ui| {
                ui.set_width(320.0);
                ui.label(bold(18.0, title));
                ui.add_space(8.0);
                ui.add(
                    egui::ProgressBar::new(progress)
                        .animate(true)
                        .show_percentage(),
                );
                ui.add_space(2.0);
                ui.label(RichText::new(frames_text).color(TEXT_DIM).size(12.5));
                ui.add_space(10.0);
                if ui.button("Отмена").clicked() {
                    cancel = true;
                }
            });
            if cancel {
                actions.push(UiAction::CancelExport);
            }
        }

        if let Some(modal) = &self.export_modal {
            let mut close = false;
            let mut reveal: Option<PathBuf> = None;
            egui::Modal::new(egui::Id::new("export_result_modal")).show(ctx, |ui| {
                ui.set_width(360.0);
                match modal {
                    ExportModal::Done(path) => {
                        ui.label(bold(19.0, "Готово!"));
                        ui.add_space(4.0);
                        ui.label("Файл сохранён:");
                        ui.add(
                            egui::Label::new(
                                RichText::new(path.display().to_string())
                                    .color(TEXT_DIM)
                                    .size(12.5),
                            )
                            .wrap(),
                        );
                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            if ui.button("Открыть папку").clicked() {
                                reveal = Some(path.clone());
                            }
                            if ui.button("Закрыть").clicked() {
                                close = true;
                            }
                        });
                    }
                    ExportModal::Error(err) => {
                        ui.label(bold(19.0, "Не удалось экспортировать"));
                        ui.add_space(4.0);
                        ui.add(
                            egui::Label::new(RichText::new(err.as_str()).color(TEXT_DIM)).wrap(),
                        );
                        ui.add_space(10.0);
                        if ui.button("Закрыть").clicked() {
                            close = true;
                        }
                    }
                }
            });
            if let Some(p) = reveal {
                actions.push(UiAction::RevealExport(p));
            }
            if close {
                actions.push(UiAction::CloseExportModal);
            }
        }

        if let Some(err) = &self.error_message {
            let mut close = false;
            egui::Window::new("Ошибка")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.set_max_width(420.0);
                    ui.label(err.as_str());
                    ui.add_space(6.0);
                    if ui.button("Закрыть").clicked() {
                        close = true;
                    }
                });
            if close {
                actions.push(UiAction::CloseError);
            }
        }
    }
}

impl App for KirillifyApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut Frame) {
        let Some(rs) = frame.wgpu_render_state() else {
            return;
        };
        let device = &rs.device;
        let queue = &rs.queue;
        let now = ctx.input(|i| i.time);

        // Worker messages and automatic (re)computation.
        self.poll_job(device, queue);
        self.maybe_start_job(now, device);

        // Render the canvas content for this frame.
        self.step_gpu(rs, ctx);

        // Register the color texture with egui (re-register after resizes).
        let want_filter = if self.gpu.size.0 < 512 {
            wgpu::FilterMode::Nearest
        } else {
            wgpu::FilterMode::Linear
        };
        self.ensure_registered_texture(rs, want_filter);

        let mut actions: Vec<UiAction> = Vec::new();
        self.top_bar_ui(ctx, &mut actions);
        if self.both_images_loaded() {
            self.side_panel_ui(ctx, &mut actions, now);
        }
        self.central_ui(ctx, &mut actions);
        self.modals_ui(ctx, &mut actions);
        self.run_actions(actions, device, queue, now);

        // Keep repainting: the preview animates, the worker streams progress
        // and readbacks complete asynchronously.
        ctx.request_repaint();
    }
}
