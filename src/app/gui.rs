use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

use eframe::{App, Frame};
use egui::{Align, Align2, Color32, FontFamily, FontId, Layout, RichText, Stroke, TextureHandle};
use image::RgbImage;

use super::assets;
use super::calculate::util::{
    Algorithm, CropScale, ImageTransform, JobInput, MAX_GRID, MAX_OPTIMAL_GRID, MAX_PROXIMITY,
    MIN_GRID, MIN_OPTIMAL_GRID, MIN_PROXIMITY, effective_proximity,
};
use super::calculate::{self, ProgressMsg};
use super::export::{
    ExportEncoder, ExportKind, GIF_SIZE_OPTIONS, MAX_EXPORT_FRAMES, MP4_SIZE_OPTIONS, SIM_HZ,
};
use super::preset::Preset;
use super::{
    ACCENT, ACCENT_SOFT, BG, BORDER, BuiltinEntry, CARD_BG, CropPreviewCache, CropPreviewKey,
    ExportModal, ExportState, GpuCanvas, HAIRLINE, INPUT_BG, JobHandle, KirillifyApp, LastGood,
    LoadedImage, ON_ACCENT, OverlapCache, OverlapKey, PANEL_BG, PREVIEW_RESOLUTION, TEXT, TEXT_DIM,
    TEXT_FAINT, UiParams, ViewMode,
};

/// Debounce for slider changes: the algorithm restarts automatically a short
/// moment after the last change.
const RECOMPUTE_DEBOUNCE: f64 = 0.32;
const SIDEBAR_WIDTH: f32 = 408.0;
const OVERLAP_TEX_SIZE: u32 = 896;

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Slot {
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
    let mut v = egui::Visuals::dark();
    v.panel_fill = PANEL_BG;
    v.window_fill = CARD_BG;
    v.window_stroke = Stroke::new(1.0_f32, BORDER);
    v.window_corner_radius = egui::CornerRadius::same(16);
    v.menu_corner_radius = egui::CornerRadius::same(10);
    v.extreme_bg_color = INPUT_BG;
    v.faint_bg_color = Color32::from_rgb(32, 28, 25);
    v.selection.bg_fill = Color32::from_rgb(96, 55, 33);
    v.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    v.hyperlink_color = ACCENT;
    v.code_bg_color = INPUT_BG;

    let w = &mut v.widgets;
    w.noninteractive.bg_fill = CARD_BG;
    w.noninteractive.weak_bg_fill = CARD_BG;
    w.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    w.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT);
    w.noninteractive.corner_radius = egui::CornerRadius::same(10);

    w.inactive.bg_fill = Color32::from_rgb(38, 34, 30);
    w.inactive.weak_bg_fill = Color32::from_rgb(38, 34, 30);
    w.inactive.bg_stroke = Stroke::new(1.0_f32, HAIRLINE);
    w.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT);
    w.inactive.corner_radius = egui::CornerRadius::same(9);

    w.hovered.bg_fill = Color32::from_rgb(52, 45, 39);
    w.hovered.weak_bg_fill = Color32::from_rgb(52, 45, 39);
    w.hovered.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(122, 86, 62));
    w.hovered.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    w.hovered.corner_radius = egui::CornerRadius::same(9);

    w.active.bg_fill = Color32::from_rgb(66, 52, 42);
    w.active.weak_bg_fill = Color32::from_rgb(66, 52, 42);
    w.active.bg_stroke = Stroke::new(1.0_f32, ACCENT);
    w.active.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    w.active.corner_radius = egui::CornerRadius::same(9);

    w.open.bg_fill = Color32::from_rgb(46, 40, 35);
    w.open.weak_bg_fill = Color32::from_rgb(46, 40, 35);
    w.open.corner_radius = egui::CornerRadius::same(9);

    ctx.set_visuals(v);

    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = egui::vec2(8.0, 8.0);
    style.spacing.button_padding = egui::vec2(12.0, 6.0);
    style.spacing.slider_width = 110.0;
    style.spacing.slider_rail_height = 5.0;
    style.spacing.interact_size.y = 28.0;
    style.spacing.combo_width = 140.0;
    style.spacing.scroll = egui::style::ScrollStyle::thin();
    style.text_styles.insert(
        egui::TextStyle::Body,
        FontId::new(14.5, FontFamily::Proportional),
    );
    style.text_styles.insert(
        egui::TextStyle::Button,
        FontId::new(14.0, FontFamily::Proportional),
    );
    style.text_styles.insert(
        egui::TextStyle::Small,
        FontId::new(12.5, FontFamily::Proportional),
    );
    style.text_styles.insert(
        egui::TextStyle::Heading,
        FontId::new(24.0, FontFamily::Name("bold".into())),
    );
    ctx.set_style(style);
}

// ---------------------------------------------------------------------------
// Small UI helpers
// ---------------------------------------------------------------------------

fn bold(size: f32, text: impl Into<String>) -> RichText {
    RichText::new(text)
        .family(FontFamily::Name("bold".into()))
        .size(size)
}

fn dim(size: f32, text: impl Into<String>) -> RichText {
    RichText::new(text).size(size).color(TEXT_DIM)
}

fn faint(size: f32, text: impl Into<String>) -> RichText {
    RichText::new(text).size(size).color(TEXT_FAINT)
}

fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(CARD_BG)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(16.0)
        .inner_margin(egui::Margin::same(16))
}

fn modal_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(CARD_BG)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(16.0)
        .inner_margin(egui::Margin::same(20))
}

/// Darker rail, orange trailing fill and compact pale handle.
fn style_slider(ui: &mut egui::Ui) {
    ui.spacing_mut().interact_size.y = 20.0;
    ui.spacing_mut().slider_rail_height = 5.0;
    let w = &mut ui.visuals_mut().widgets;
    w.inactive.bg_fill = Color32::from_rgb(62, 55, 48);
    w.inactive.fg_stroke = Stroke::new(1.8_f32, Color32::from_rgb(236, 228, 216));
    w.hovered.bg_fill = Color32::from_rgb(78, 68, 58);
    w.hovered.fg_stroke = Stroke::new(1.8_f32, Color32::WHITE);
    w.active.bg_fill = ACCENT;
    w.active.fg_stroke = Stroke::new(1.8_f32, ACCENT);
}

/// Primary action button: persimmon fill, dark bold label, hand-made hover.
fn accent_button(
    ui: &mut egui::Ui,
    label: impl Into<String>,
    min_size: egui::Vec2,
    enabled: bool,
) -> egui::Response {
    let hover = Color32::from_rgb(255, 140, 88);
    let pressed = Color32::from_rgb(212, 97, 45);
    let (fill, text_color) = if enabled {
        (ACCENT, ON_ACCENT)
    } else {
        (
            Color32::from_rgb(56, 47, 40),
            Color32::from_rgb(132, 121, 108),
        )
    };
    let hover_fill = if enabled { hover } else { fill };
    let pressed_fill = if enabled { pressed } else { fill };
    let label = label.into();
    ui.scope(|ui| {
        let widgets = &mut ui.style_mut().visuals.widgets;
        for (state, color) in [
            (&mut widgets.inactive, fill),
            (&mut widgets.hovered, hover_fill),
            (&mut widgets.active, pressed_fill),
        ] {
            state.bg_fill = color;
            state.weak_bg_fill = color;
            state.bg_stroke = Stroke::NONE;
            state.fg_stroke = Stroke::new(1.0_f32, text_color);
        }
        ui.add_enabled(
            enabled,
            egui::Button::new(bold(14.5, label).color(text_color)).min_size(min_size),
        )
    })
    .inner
}

/// Two-state pill switch, centred inside `total_width`. Returns the newly
/// clicked index.
fn segmented(
    ui: &mut egui::Ui,
    total_width: f32,
    labels: &[&str],
    selected: usize,
) -> Option<usize> {
    let seg_w = 118.0;
    let gap = 2.0;
    let pad = 3.0;
    let height = 32.0;
    let control_w = labels.len() as f32 * seg_w + (labels.len() - 1) as f32 * gap + pad * 2.0;
    let (row_rect, _) =
        ui.allocate_exact_size(egui::vec2(total_width, height), egui::Sense::hover());
    let rect = egui::Rect::from_center_size(row_rect.center(), egui::vec2(control_w, height));
    let painter = ui.painter_at(row_rect);
    painter.rect_filled(rect, 11.0, INPUT_BG);
    painter.rect_stroke(
        rect,
        11.0,
        Stroke::new(1.0_f32, BORDER),
        egui::StrokeKind::Inside,
    );

    let mut clicked = None;
    for (i, label) in labels.iter().enumerate() {
        let x = rect.left() + pad + i as f32 * (seg_w + gap);
        let seg_rect = egui::Rect::from_min_size(
            egui::pos2(x, rect.top() + pad),
            egui::vec2(seg_w, height - pad * 2.0),
        );
        let id = ui.id().with(("segmented", i));
        let resp = ui.interact(seg_rect, id, egui::Sense::click());
        let is_selected = i == selected;
        let fill = if is_selected {
            ACCENT_SOFT
        } else if resp.hovered() {
            Color32::from_rgb(34, 30, 26)
        } else {
            Color32::TRANSPARENT
        };
        if fill != Color32::TRANSPARENT {
            painter.rect_filled(seg_rect, 8.0, fill);
        }
        let color = if is_selected {
            ACCENT
        } else if resp.hovered() {
            TEXT
        } else {
            TEXT_DIM
        };
        let family = if is_selected {
            FontFamily::Name("bold".into())
        } else {
            FontFamily::Proportional
        };
        painter.text(
            seg_rect.center(),
            Align2::CENTER_CENTER,
            *label,
            FontId::new(13.5, family),
            color,
        );
        if resp.clicked() && !is_selected {
            clicked = Some(i);
        }
    }
    clicked
}

fn chip_button(ui: &mut egui::Ui, label: &str, selected: bool) -> egui::Response {
    let fill = if selected { ACCENT_SOFT } else { INPUT_BG };
    let stroke = if selected {
        Stroke::new(1.0_f32, ACCENT)
    } else {
        Stroke::new(1.0_f32, HAIRLINE)
    };
    let color = if selected { ACCENT } else { TEXT_DIM };
    ui.scope(|ui| {
        ui.spacing_mut().button_padding = egui::vec2(8.0, 3.0);
        ui.add(
            egui::Button::new(bold(12.5, label).color(color))
                .fill(fill)
                .stroke(stroke)
                .min_size(egui::vec2(0.0, 24.0)),
        )
    })
    .inner
}

/// Label on the left, current value on the right.
fn setting_header(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(13.5).color(TEXT));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(RichText::new(value).size(13.0).color(TEXT_DIM));
        });
    });
}

fn full_slider_f32(
    ui: &mut egui::Ui,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    step: f64,
) -> bool {
    let width = (ui.available_width() - 4.0).max(40.0);
    ui.scope(|ui| {
        style_slider(ui);
        ui.spacing_mut().slider_width = width;
        ui.add(
            egui::Slider::new(value, range)
                .step_by(step)
                .show_value(false),
        )
    })
    .inner
    .changed()
}

fn full_slider_i64(
    ui: &mut egui::Ui,
    value: &mut i64,
    range: std::ops::RangeInclusive<i64>,
    step: f64,
) -> bool {
    let width = (ui.available_width() - 4.0).max(40.0);
    ui.scope(|ui| {
        style_slider(ui);
        ui.spacing_mut().slider_width = width;
        ui.add(
            egui::Slider::new(value, range)
                .step_by(step)
                .show_value(false),
        )
    })
    .inner
    .changed()
}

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

/// Thin rounded progress bar (e.g. animation playback progress).
fn paint_bar(ui: &mut egui::Ui, width: f32, height: f32, fraction: f32) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
    let painter = ui.painter();
    let radius = egui::CornerRadius::same((height * 0.5) as u8);
    painter.rect_filled(rect, radius, Color32::from_rgb(46, 40, 35));
    let frac = fraction.clamp(0.0, 1.0);
    if frac > 0.0 {
        let mut fill_rect = rect;
        fill_rect.set_width((rect.width() * frac).max(height * 0.6));
        painter.rect_filled(fill_rect, radius, ACCENT);
    }
}

// ---------------------------------------------------------------------------
// Texture caches
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn crop_preview_texture(
    ctx: &egui::Context,
    tex_name: &str,
    image_id: u64,
    transform_bits: u32,
    transformed: &RgbImage,
    crop: CropScale,
    size: u32,
    cache: &mut CropPreviewCache,
) -> TextureHandle {
    let key: CropPreviewKey = (
        image_id,
        transform_bits,
        crop.x.to_bits(),
        crop.y.to_bits(),
        crop.scale.to_bits(),
        size,
    );
    if cache.key != Some(key) || cache.tex.is_none() {
        let cropped = crop.apply(transformed, size);
        let color_image =
            egui::ColorImage::from_rgb([size as usize, size as usize], cropped.as_raw());
        match &mut cache.tex {
            Some(tex) => {
                tex.set(color_image, egui::TextureOptions::LINEAR);
            }
            None => {
                cache.tex = Some(ctx.load_texture(
                    format!("{tex_name}_tex_{image_id}"),
                    color_image,
                    egui::TextureOptions::LINEAR,
                ));
            }
        }
        cache.key = Some(key);
    }
    cache.tex.clone().expect("crop preview texture exists")
}

/// Big crossfade of both cropped pictures: `blend_permille` 0 = only the
/// background, 1000 = only the reference.
#[allow(clippy::too_many_arguments)]
fn overlap_texture(
    ctx: &egui::Context,
    cache: &mut OverlapCache,
    reference: &RgbImage,
    reference_id: u64,
    reference_transform: u32,
    reference_crop: CropScale,
    background: &RgbImage,
    background_id: u64,
    background_transform: u32,
    background_crop: CropScale,
    blend_permille: u16,
) -> TextureHandle {
    let key = OverlapKey {
        size: OVERLAP_TEX_SIZE,
        blend_permille,
        ref_id: reference_id,
        ref_t: reference_transform,
        ref_x: reference_crop.x.to_bits(),
        ref_y: reference_crop.y.to_bits(),
        ref_s: reference_crop.scale.to_bits(),
        bg_id: background_id,
        bg_t: background_transform,
        bg_x: background_crop.x.to_bits(),
        bg_y: background_crop.y.to_bits(),
        bg_s: background_crop.scale.to_bits(),
    };
    if cache.key != Some(key) || cache.tex.is_none() {
        let a = reference_crop.apply(reference, OVERLAP_TEX_SIZE);
        let b = background_crop.apply(background, OVERLAP_TEX_SIZE);
        let t = blend_permille as f32 / 1000.0;
        let data: Vec<u8> = if t <= 0.001 {
            b.into_raw()
        } else if t >= 0.999 {
            a.into_raw()
        } else {
            let inv = 1.0 - t;
            a.as_raw()
                .iter()
                .zip(b.as_raw().iter())
                .map(|(&ca, &cb)| (inv * cb as f32 + t * ca as f32).round() as u8)
                .collect()
        };
        let color_image = egui::ColorImage::from_rgb(
            [OVERLAP_TEX_SIZE as usize, OVERLAP_TEX_SIZE as usize],
            &data,
        );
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
            variant: self.variant,
            ref_crop: self.ref_crop,
            bg_crop: self.bg_crop,
            ref_transform: self.ref_transform,
            bg_transform: self.bg_transform,
        }
    }

    fn apply_params(&mut self, p: UiParams) {
        self.resolution = p.resolution;
        self.proximity = p.proximity;
        self.algorithm = p.algorithm;
        self.focus_subject = p.focus_subject;
        self.variant = p.variant;
        self.ref_crop = p.ref_crop;
        self.bg_crop = p.bg_crop;
        self.ref_transform = p.ref_transform;
        self.bg_transform = p.bg_transform;
        self.ref_preview.key = None;
        self.bg_preview.key = None;
    }

    /// Marks the current result as outdated and schedules an automatic
    /// recalculation (immediately for uploads, debounced for sliders).
    fn on_settings_edited(&mut self, now: f64, immediate: bool) {
        if !self.both_images_loaded() || self.export.is_some() {
            return;
        }
        self.dirty = true;
        self.paused = false;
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
        self.ref_transform = ImageTransform::identity();
        self.ref_preview.key = None;
        self.overlap_preview.key = None;
        self.view_mode = ViewMode::Result;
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
        self.bg_transform = ImageTransform::identity();
        self.bg_preview.key = None;
        self.overlap_preview.key = None;
        self.view_mode = ViewMode::Result;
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
                        self.gpu_content_dirty = true;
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
        let reference_transformed =
            self.ref_transformed
                .get(reference.id, &reference.img, self.ref_transform);
        let background_transformed =
            self.bg_transformed
                .get(background.id, &background.img, self.bg_transform);
        let input = JobInput {
            reference_id: reference.id,
            reference_transform: self.ref_transform.to_bits(),
            reference: reference_transformed,
            background: background_transformed,
            target_crop: self.ref_crop,
            source_crop: self.bg_crop,
            sidelen,
            proximity_importance: effective_proximity(self.proximity, sidelen),
            algorithm: self.algorithm,
            focus_subject: self.focus_subject,
            variant: self.variant,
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
            self.gpu_content_dirty = true;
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
    /// Returns `true` when the simulation state (and therefore the GPU canvas)
    /// changed and needs to be re-rendered.
    fn advance_preview(
        &mut self,
        ctx: &egui::Context,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> bool {
        if !self.preview.playing || self.last_good.is_none() {
            return false;
        }
        let dt = ctx.input(|i| i.stable_dt).clamp(0.0, 0.1);

        if self.preview.finished {
            if self.looping {
                self.preview.hold_time += dt;
                if self.preview.hold_time >= 1.0 {
                    self.change_sim_from_last_good(device, queue);
                    self.preview.restart(true);
                    return true;
                }
            } else {
                self.preview.playing = false;
            }
            return false;
        }

        self.preview.step_accum += dt * SIM_HZ * self.playback_speed;
        let mut steps = self.preview.step_accum.floor() as u32;
        self.preview.step_accum -= steps as f32;
        if steps == 0 {
            return false;
        }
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
        true
    }

    /// Resizes the GPU canvas. The egui texture registration has to be renewed
    /// afterwards because the underlying wgpu texture is replaced.
    fn resize_canvas(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        self.gpu.resize_textures(device, size, false);
        self.tex_dirty = true;
        self.gpu_content_dirty = true;
    }

    fn change_sim_from_last_good(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if let Some(preset) = self.last_good.as_ref().map(|g| g.preset.clone()) {
            self.gpu.change_sim(device, queue, preset);
            self.gpu_content_dirty = true;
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
            if self.gpu_content_dirty
                && let Some(img) = &self.preview_image
            {
                self.gpu.upload_preview_image(&rs.queue, img);
                self.gpu_content_dirty = false;
            }
            return;
        }

        if self.last_good.is_none() {
            return;
        }

        // Animation preview mode. Only re-render when something moved: while
        // paused or holding the last frame this saves a lot of GPU/CPU work.
        let stepped = self.advance_preview(ctx, &rs.device, &rs.queue);
        if self.preview_image.is_some() || self.job.is_some() {
            return;
        }
        if stepped || self.gpu_content_dirty {
            self.gpu.upload_seeds(&rs.queue);
            self.gpu.run_gpu(&rs.device, &rs.queue);
            self.gpu_content_dirty = false;
        }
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
        let size = match kind {
            ExportKind::Gif => self.gif_size,
            ExportKind::Mp4 => self.mp4_size,
        };
        let speed = self.playback_speed;
        let encoder = match ExportEncoder::new(kind, &self.gpu.colors, speed, size) {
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
            size,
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
        self.resize_canvas(device, (size, size));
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
    // Top bar
    // -----------------------------------------------------------------------

    fn top_bar_ui(&mut self, ctx: &egui::Context, actions: &mut Vec<UiAction>) {
        let exporting = self.export.is_some();
        let both_loaded = self.both_images_loaded();

        egui::TopBottomPanel::top("top_bar")
            .frame(
                egui::Frame::new()
                    .fill(PANEL_BG)
                    .inner_margin(egui::Margin::symmetric(18, 11)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;

                    // Wordmark
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 1.0;
                        ui.label(bold(20.0, "kirillify").color(TEXT));
                        ui.label(bold(20.0, ".").color(ACCENT));
                    });
                    ui.add_space(10.0);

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

                    if !both_loaded {
                        return;
                    }

                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let export_ready = self.last_good.is_some()
                            && self.preview_image.is_none()
                            && self.job.is_none()
                            && !self.paused
                            && !exporting;

                        if ui
                            .add_enabled(export_ready, egui::Button::new("Экспорт MP4"))
                            .on_hover_text(format!(
                                "Сохранить видео MP4 ({}×{}, H.264)",
                                self.mp4_size, self.mp4_size
                            ))
                            .on_disabled_hover_text("Дождитесь окончания расчёта")
                            .clicked()
                        {
                            actions.push(UiAction::StartExport(ExportKind::Mp4));
                        }

                        let gif_resp =
                            accent_button(ui, "Экспорт GIF", egui::vec2(0.0, 0.0), export_ready)
                                .on_hover_text(format!(
                                    "Сохранить анимацию в GIF ({}×{})",
                                    self.gif_size, self.gif_size
                                ))
                                .on_disabled_hover_text("Дождитесь окончания расчёта");
                        if gif_resp.clicked() {
                            actions.push(UiAction::StartExport(ExportKind::Gif));
                        }
                    });
                });
            });
    }

    // -----------------------------------------------------------------------
    // Sidebar
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn crop_card(
        ui: &mut egui::Ui,
        tex_name: &str,
        title: &str,
        image: &LoadedImage,
        builtins: &[BuiltinEntry],
        transformed: &Arc<RgbImage>,
        crop: &mut CropScale,
        transform: &mut ImageTransform,
        cache: &mut CropPreviewCache,
        actions: &mut Vec<UiAction>,
        slot: Slot,
    ) -> bool {
        let mut changed = false;
        let preview_size = 152u32;
        let tex = crop_preview_texture(
            ui.ctx(),
            tex_name,
            image.id,
            transform.to_bits(),
            transformed,
            *crop,
            preview_size,
            cache,
        );

        card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical(|ui| {
                // Header: title + reset + built-in picker
                ui.horizontal(|ui| {
                    ui.label(bold(15.0, title).color(TEXT));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        let selected = match image.builtin {
                            Some(name) => format!("встроенный: {name}"),
                            None => "из галереи".to_owned(),
                        };
                        egui::ComboBox::from_id_salt(format!("{tex_name}_builtin_combo"))
                            .width(142.0)
                            .selected_text(RichText::new(selected).size(13.0))
                            .show_ui(ui, |ui| {
                                for (i, entry) in builtins.iter().enumerate() {
                                    if ui.button(entry.name).clicked() {
                                        actions.push(match slot {
                                            Slot::Reference => UiAction::UseBuiltinReference(i),
                                            Slot::Background => UiAction::UseBuiltinBackground(i),
                                        });
                                        ui.close();
                                    }
                                }
                            });
                        let can_reset = !crop.is_identity() || !transform.is_identity();
                        let reset = ui.add_enabled(
                            can_reset,
                            egui::Button::new(RichText::new("Сбросить").size(12.5)).frame(false),
                        );
                        if reset
                            .on_hover_text(
                                "Вернуть исходный кадр: сбросить обрезку, поворот и отражение",
                            )
                            .clicked()
                        {
                            crop.reset();
                            *transform = ImageTransform::identity();
                            changed = true;
                        }
                    });
                });

                ui.add_space(2.0);

                // Preview + crop sliders
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 12.0;
                    ui.add(
                        egui::Image::new((tex.id(), egui::vec2(152.0, 152.0)))
                            .corner_radius(12.0)
                            .fit_to_exact_size(egui::vec2(152.0, 152.0)),
                    );
                    ui.vertical(|ui| {
                        ui.add_space(2.0);
                        ui.label(bold(14.5, assets::truncate_name(&image.name, 22)).color(TEXT))
                            .on_hover_text(&image.name);
                        ui.add_space(4.0);
                        ui.scope(|ui| {
                            style_slider(ui);
                            ui.spacing_mut().slider_width = 88.0;
                            ui.spacing_mut().item_spacing.y = 6.0;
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
                        });
                    });
                });

                ui.add_space(4.0);

                // Rotation and mirroring
                ui.scope(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.spacing_mut().button_padding = egui::vec2(7.0, 4.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add(egui::Button::new(RichText::new("Влево").size(13.0)))
                            .on_hover_text("Повернуть на 90° против часовой")
                            .clicked()
                        {
                            transform.rotate_left();
                            changed = true;
                        }
                        if ui
                            .add(egui::Button::new(RichText::new("Вправо").size(13.0)))
                            .on_hover_text("Повернуть на 90° по часовой")
                            .clicked()
                        {
                            transform.rotate_right();
                            changed = true;
                        }
                        if ui
                            .add(egui::Button::new(RichText::new("Отразить гор.").size(13.0)))
                            .on_hover_text("Отразить зеркально по горизонтали")
                            .clicked()
                        {
                            transform.flip_horizontal();
                            changed = true;
                        }
                        if ui
                            .add(egui::Button::new(
                                RichText::new("Отразить верт.").size(13.0),
                            ))
                            .on_hover_text("Отразить зеркально по вертикали")
                            .clicked()
                        {
                            transform.flip_vertical();
                            changed = true;
                        }
                    });
                });
            });
        });

        changed
    }

    /// Settings card. Returns `(needs_recompute, animation_changed)`.
    fn settings_card(&mut self, ui: &mut egui::Ui) -> (bool, bool) {
        let mut changed = false;
        let mut anim_changed = false;

        card_frame().show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 6.0;
                ui.label(bold(15.0, "Настройки").color(TEXT));
                ui.add_space(2.0);

                // Resolution
                setting_header(
                    ui,
                    "Разрешение",
                    &format!("{}×{}", self.resolution, self.resolution),
                );
                let grid_range = if self.algorithm == Algorithm::Optimal {
                    MIN_OPTIMAL_GRID..=MAX_OPTIMAL_GRID
                } else {
                    MIN_GRID..=MAX_GRID
                };
                changed |= ui
                    .scope(|ui| {
                        style_slider(ui);
                        ui.spacing_mut().slider_width = (ui.available_width() - 4.0).max(40.0);
                        ui.add(
                            egui::Slider::new(&mut self.resolution, grid_range)
                                .step_by(16.0)
                                .show_value(false),
                        )
                    })
                    .inner
                    .on_hover_text(
                        "Сколько ячеек по стороне у картинки. 128–256 хватает для большинства фото; 512–1024 — для крупного экспорта.",
                    )
                    .changed();
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let presets: &[u32] = if self.algorithm == Algorithm::Optimal {
                        &[32, 40, 48, 56, 64]
                    } else {
                        &[128, 256, 512, 1024]
                    };
                    for &preset in presets {
                        let selected = self.resolution == preset;
                        if chip_button(ui, &preset.to_string(), selected).clicked() && !selected {
                            self.resolution = preset;
                            changed = true;
                        }
                    }
                });
                ui.label(faint(
                    11.5,
                    "128–256 хватает для большинства фото; 512–1024 — для крупного экспорта.",
                ));

                ui.add_space(2.0);

                // Background preservation
                setting_header(ui, "Сохранение фона", &self.proximity.to_string());
                changed |= full_slider_i64(
                    ui,
                    &mut self.proximity,
                    MIN_PROXIMITY..=MAX_PROXIMITY,
                    1.0,
                );
                ui.label(faint(
                    11.5,
                    "Больше — фон спокойнее и ближе к исходному. Меньше — сильнее сходство с референсом.",
                ));

                ui.add_space(2.0);

                // Algorithm
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Алгоритм").size(13.5).color(TEXT));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let before = self.algorithm;
                        egui::ComboBox::from_id_salt("algorithm_combo")
                            .width(142.0)
                            .selected_text(RichText::new(self.algorithm.label()).size(13.0))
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
                });
                if self.algorithm == Algorithm::Optimal {
                    ui.label(
                        RichText::new(
                            "Оптимальный алгоритм считает до 64×64 и на максимуме занимает около 30 секунд.",
                        )
                        .size(11.5)
                        .color(Color32::from_rgb(240, 160, 96)),
                    );
                }

                ui.add_space(2.0);

                // Subject focus
                let focus_changed = ui
                    .checkbox(&mut self.focus_subject, "Только лицо и тело")
                    .on_hover_text(
                        "Нейросеть находит главный объект на референсе (обычно человека) и переносит только его: фон референса не воспроизводится.",
                    )
                    .changed();
                if focus_changed {
                    changed = true;
                }
                ui.label(faint(
                    11.5,
                    if self.focus_subject {
                        "Нейросеть выделяет на референсе главный объект — обычно человека."
                    } else {
                        "Переносится весь референс целиком, включая его фон."
                    },
                ));

                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if ui
                        .add(egui::Button::new("Другой вариант"))
                        .on_hover_text(
                            "Перемешать иначе: тот же референс и фон, но другая раскладка пикселей",
                        )
                        .clicked()
                    {
                        self.variant = self.variant.wrapping_add(1);
                        changed = true;
                    }
                    ui.label(faint(11.5, "другая раскладка пикселей"));
                });

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(4.0);

                // Animation physics
                ui.label(bold(13.0, "Анимация").color(TEXT_DIM));
                ui.add_space(2.0);
                let dst_force = self.gpu.anim.dst_force;
                let cohesion = self.gpu.anim.cohesion;
                setting_header(
                    ui,
                    "Темп перестроения",
                    &format!("{:.2}×", dst_force / 0.13),
                );
                let dst_changed = full_slider_f32(ui, &mut self.gpu.anim.dst_force, 0.06..=0.30, 0.005);
                ui.label(faint(
                    11.5,
                    "Как быстро пиксели разгоняются к своим местам. На результат не влияет.",
                ));
                ui.add_space(2.0);
                setting_header(ui, "Сплочённость", &format!("{cohesion:.1}"));
                let coh_changed = full_slider_f32(ui, &mut self.gpu.anim.cohesion, 0.0..=1.6, 0.05);
                if dst_changed || coh_changed {
                    anim_changed = true;
                }

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(4.0);

                // Export preferences
                ui.label(bold(13.0, "Экспорт").color(TEXT_DIM));
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.label(RichText::new("GIF").size(13.5).color(TEXT));
                    egui::ComboBox::from_id_salt("gif_size_combo")
                        .width(104.0)
                        .selected_text(
                            RichText::new(format!("{}×{}", self.gif_size, self.gif_size))
                                .size(13.0),
                        )
                        .show_ui(ui, |ui| {
                            for &size in &GIF_SIZE_OPTIONS {
                                if ui.button(format!("{size}×{size}")).clicked() {
                                    self.gif_size = size;
                                    ui.close();
                                }
                            }
                        });
                    ui.add_space(6.0);
                    ui.label(RichText::new("MP4").size(13.5).color(TEXT));
                    egui::ComboBox::from_id_salt("mp4_size_combo")
                        .width(104.0)
                        .selected_text(
                            RichText::new(format!("{}×{}", self.mp4_size, self.mp4_size))
                                .size(13.0),
                        )
                        .show_ui(ui, |ui| {
                            for &size in &MP4_SIZE_OPTIONS {
                                if ui.button(format!("{size}×{size}")).clicked() {
                                    self.mp4_size = size;
                                    ui.close();
                                }
                            }
                        });
                });
                ui.label(faint(
                    11.5,
                    "Экспорт идёт с той же скоростью, что выбрана в предпросмотре.",
                ));
            });
        });

        (changed, anim_changed)
    }

    fn side_panel_ui(&mut self, ctx: &egui::Context, actions: &mut Vec<UiAction>, now: f64) {
        let exporting = self.export.is_some();
        let mut changed = false;
        let mut anim_changed = false;

        egui::SidePanel::left("sidebar")
            .resizable(false)
            .exact_width(SIDEBAR_WIDTH)
            .frame(
                egui::Frame::new()
                    .fill(PANEL_BG)
                    .inner_margin(egui::Margin::symmetric(14, 14)),
            )
            .show(ctx, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.add_enabled_ui(!exporting, |ui| {
                            ui.spacing_mut().item_spacing.y = 10.0;

                            if let Some(reference) = self.reference.as_ref() {
                                let ref_t = self.ref_transformed.get(
                                    reference.id,
                                    &reference.img,
                                    self.ref_transform,
                                );
                                changed |= Self::crop_card(
                                    ui,
                                    "ref",
                                    "Референс",
                                    reference,
                                    &self.builtin_refs,
                                    &ref_t,
                                    &mut self.ref_crop,
                                    &mut self.ref_transform,
                                    &mut self.ref_preview,
                                    actions,
                                    Slot::Reference,
                                );
                            }

                            if let Some(background) = self.background.as_ref() {
                                let bg_t = self.bg_transformed.get(
                                    background.id,
                                    &background.img,
                                    self.bg_transform,
                                );
                                changed |= Self::crop_card(
                                    ui,
                                    "bg",
                                    "Фон",
                                    background,
                                    &self.builtin_bgs,
                                    &bg_t,
                                    &mut self.bg_crop,
                                    &mut self.bg_transform,
                                    &mut self.bg_preview,
                                    actions,
                                    Slot::Background,
                                );
                            }

                            let (settings_changed, physics_changed) = self.settings_card(ui);
                            changed |= settings_changed;
                            anim_changed |= physics_changed;
                        });
                    });
            });

        if anim_changed {
            let anim = self.gpu.anim;
            self.gpu.set_dynamics(anim);
        }
        if changed {
            self.on_settings_edited(now, false);
        }
    }

    // -----------------------------------------------------------------------
    // Central canvas
    // -----------------------------------------------------------------------

    fn result_canvas_ui(&mut self, ui: &mut egui::Ui, side: f32) {
        let algo_mode = self.job.is_some() || self.preview_image.is_some();
        let anim_mode = self.last_good.is_some() && !algo_mode;
        // While waiting for the first intermediate image there is nothing to
        // show yet, so use the placeholder instead of the fresh black texture.
        let waiting_for_preview = self.job.is_some() && self.preview_image.is_none();
        let show_tex = self.egui_tex_id.is_some()
            && !waiting_for_preview
            && (self.preview_image.is_some() || anim_mode);

        if show_tex {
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
            let (rect, _) = ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::hover());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 18.0, CARD_BG);
            painter.rect_stroke(
                rect,
                18.0,
                Stroke::new(1.0_f32, BORDER),
                egui::StrokeKind::Inside,
            );
            if self.paused && self.last_good.is_none() && self.job.is_none() {
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "Расчёт отменён",
                    FontId::new(19.0, FontFamily::Proportional),
                    TEXT_DIM,
                );
            } else {
                let time = ui.input(|i| i.time) as f32;
                paint_spinner(
                    &painter,
                    rect.center() - egui::vec2(0.0, 18.0),
                    14.0,
                    time,
                    ACCENT,
                );
                let label = if self.last_good.is_some() {
                    "Пересчитываем…"
                } else {
                    "Вычисляем…"
                };
                painter.text(
                    rect.center() + egui::vec2(0.0, 22.0),
                    Align2::CENTER_CENTER,
                    label,
                    FontId::new(17.0, FontFamily::Proportional),
                    TEXT_DIM,
                );
            }
        }
    }

    fn overlap_canvas_ui(&mut self, ui: &mut egui::Ui, side: f32) {
        let (Some(reference), Some(background)) =
            (self.reference.as_ref(), self.background.as_ref())
        else {
            return;
        };
        let ref_id = reference.id;
        let bg_id = background.id;
        let ref_t = self
            .ref_transformed
            .get(ref_id, &reference.img, self.ref_transform);
        let bg_t = self
            .bg_transformed
            .get(bg_id, &background.img, self.bg_transform);
        let blend_permille = (self.overlap_blend.clamp(0.0, 1.0) * 1000.0).round() as u16;
        let tex = overlap_texture(
            ui.ctx(),
            &mut self.overlap_preview,
            &ref_t,
            ref_id,
            self.ref_transform.to_bits(),
            self.ref_crop,
            &bg_t,
            bg_id,
            self.bg_transform.to_bits(),
            self.bg_crop,
            blend_permille,
        );
        let resp = ui.add(
            egui::Image::new((tex.id(), egui::vec2(side, side)))
                .corner_radius(18.0)
                .fit_to_exact_size(egui::vec2(side, side)),
        );
        ui.painter().rect_stroke(
            resp.rect,
            18.0,
            Stroke::new(1.0_f32, BORDER),
            egui::StrokeKind::Inside,
        );
    }

    fn canvas_strip_ui(&mut self, ui: &mut egui::Ui, side: f32, actions: &mut Vec<UiAction>) {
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

        // ----- Row 1: controls for the active view -------------------------
        match self.view_mode {
            ViewMode::Overlap => {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    ui.label(RichText::new("Смешивание").size(13.5).color(TEXT_DIM));
                    let slider_w = (side - 310.0).clamp(120.0, 300.0);
                    ui.scope(|ui| {
                        style_slider(ui);
                        ui.spacing_mut().slider_width = slider_w;
                        ui.add(
                            egui::Slider::new(&mut self.overlap_blend, 0.0..=1.0).show_value(false),
                        )
                        .on_hover_text("0% — только фон, 100% — только референс");
                    });
                    ui.label(
                        RichText::new(format!("{:.0}%", self.overlap_blend * 100.0))
                            .size(13.5)
                            .color(TEXT)
                            .family(FontFamily::Monospace),
                    );
                    let is_half = (self.overlap_blend - 0.5).abs() < 0.01;
                    if ui
                        .add_enabled(!is_half, egui::Button::new("50 / 50"))
                        .on_hover_text("Вернуть равное смешение")
                        .clicked()
                    {
                        self.overlap_blend = 0.5;
                    }
                    if self.job.is_some() && ui.available_width() > 90.0 {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(faint(12.5, "идёт расчёт…"));
                        });
                    }
                });
            }
            ViewMode::Result => {
                if self.job.is_some() {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        let progress = if self.last_progress <= 0.0 {
                            0.02
                        } else {
                            self.last_progress.clamp(0.0, 1.0)
                        };
                        paint_bar(ui, (side - 118.0).max(120.0), 8.0, progress);
                        ui.label(
                            RichText::new(format!("{:.0}%", progress * 100.0))
                                .size(13.5)
                                .color(TEXT)
                                .family(FontFamily::Monospace),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .button("Отменить")
                                .on_hover_text(
                                    "Остановить расчёт и вернуться к предыдущему результату",
                                )
                                .clicked()
                            {
                                actions.push(UiAction::CancelJob);
                            }
                        });
                    });
                } else if self.paused && self.last_good.is_none() {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        if ui.button("Запустить снова").clicked() {
                            actions.push(UiAction::ResumeJob);
                        }
                        ui.label(dim(
                            13.0,
                            "Расчёт остановлен — измени настройки или запусти ещё раз.",
                        ));
                    });
                } else if self.last_good.is_some() {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let play_label = if self.preview.playing {
                            "Пауза"
                        } else {
                            "Играть"
                        };
                        if ui
                            .add(egui::Button::new(play_label).min_size(egui::vec2(84.0, 28.0)))
                            .on_hover_text("Запустить или остановить предпросмотр")
                            .clicked()
                        {
                            actions.push(UiAction::TogglePlay);
                        }
                        if ui
                            .add(egui::Button::new("Заново").min_size(egui::vec2(76.0, 28.0)))
                            .on_hover_text("Проиграть превращение с начала")
                            .clicked()
                        {
                            actions.push(UiAction::RestartPreview);
                        }
                        let loop_changed = ui
                            .checkbox(&mut self.looping, "повтор")
                            .on_hover_text("Повторять предпросмотр по кругу")
                            .changed();
                        if loop_changed && self.looping && self.preview.finished {
                            self.preview.hold_time = 0.0;
                            self.preview.playing = true;
                        }
                        ui.add_space(2.0);
                        ui.label(RichText::new("Скорость").size(13.0).color(TEXT_DIM));
                        ui.scope(|ui| {
                            style_slider(ui);
                            ui.spacing_mut().slider_width = 92.0;
                            ui.add(
                                egui::Slider::new(&mut self.playback_speed, 0.25..=4.0)
                                    .logarithmic(true)
                                    .show_value(false),
                            )
                            .on_hover_text("Скорость предпросмотра и экспорта");
                        });
                        ui.label(
                            RichText::new(format!("{:.2}×", self.playback_speed))
                                .size(13.5)
                                .color(TEXT),
                        );

                        if side >= 580.0 {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                let expected = self.last_settle_steps.unwrap_or(680).max(1) as f32;
                                let fraction = if self.preview.finished {
                                    1.0
                                } else {
                                    self.preview.steps_done as f32 / expected
                                };
                                paint_bar(ui, 112.0, 6.0, fraction);
                            });
                        }
                    });
                } else {
                    ui.add_space(4.0);
                    ui.label(faint(13.0, "Подготовка…"));
                }
            }
        }

        ui.add_space(6.0);

        // ----- Row 2: caption + status -------------------------------------
        ui.horizontal(|ui| {
            let caption = match self.view_mode {
                ViewMode::Result => format!(
                    "{} · {} · {}×{} · {}",
                    ref_name,
                    bg_name,
                    self.resolution,
                    self.resolution,
                    self.algorithm.label()
                ),
                ViewMode::Overlap => format!("Совмещение · {ref_name} + {bg_name}"),
            };
            ui.label(faint(12.5, caption));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if self.view_mode == ViewMode::Result && self.dirty && self.job.is_none() {
                    ui.label(RichText::new("обновляем…").size(12.5).color(ACCENT));
                } else if self.view_mode == ViewMode::Overlap && self.dirty {
                    ui.label(
                        RichText::new("настройки изменены")
                            .size(12.5)
                            .color(TEXT_FAINT),
                    );
                }
            });
        });
    }

    fn central_ui(&mut self, ctx: &egui::Context, actions: &mut Vec<UiAction>) {
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BG)
                    .inner_margin(egui::Margin::symmetric(18, 14)),
            )
            .show(ctx, |ui| {
                if !self.both_images_loaded() {
                    self.onboarding_ui(ui, actions);
                    return;
                }

                let avail = ui.available_size();
                let switch_h = 34.0;
                let strip_h = 84.0;
                let side = (avail.x.min(avail.y - switch_h - strip_h - 18.0))
                    .max(220.0)
                    .floor();

                ui.vertical_centered(|ui| {
                    let selected = match self.view_mode {
                        ViewMode::Result => 0,
                        ViewMode::Overlap => 1,
                    };
                    if let Some(clicked) =
                        segmented(ui, side, &["Результат", "Совмещение"], selected)
                    {
                        self.view_mode = if clicked == 0 {
                            ViewMode::Result
                        } else {
                            ViewMode::Overlap
                        };
                    }
                    ui.add_space(8.0);

                    match self.view_mode {
                        ViewMode::Result => self.result_canvas_ui(ui, side),
                        ViewMode::Overlap => self.overlap_canvas_ui(ui, side),
                    }

                    ui.add_space(8.0);
                    ui.allocate_ui_with_layout(
                        egui::vec2(side, strip_h),
                        Layout::top_down(Align::Min),
                        |ui| {
                            self.canvas_strip_ui(ui, side, actions);
                        },
                    );
                });
            });
    }

    // -----------------------------------------------------------------------
    // Onboarding
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn onboarding_card(
        ui: &mut egui::Ui,
        title: &str,
        description: &str,
        button_label: &str,
        loaded: Option<&(TextureHandle, String, Option<&'static str>)>,
        builtins: &[BuiltinEntry],
        card_width: f32,
        emphasize_button: bool,
        actions: &mut Vec<UiAction>,
        pick_action: UiAction,
        builtin_is_reference: bool,
    ) {
        egui::Frame::new()
            .fill(CARD_BG)
            .stroke(Stroke::new(1.0_f32, BORDER))
            .corner_radius(18.0)
            .inner_margin(egui::Margin::same(20))
            .show(ui, |ui| {
                ui.vertical(|ui| {
                    ui.set_width(card_width - 40.0);

                    ui.horizontal(|ui| {
                        ui.label(bold(18.0, title).color(TEXT));
                        if loaded.is_some() {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(RichText::new("выбрано").size(12.5).color(ACCENT));
                            });
                        }
                    });
                    ui.add_space(2.0);
                    ui.label(dim(13.5, description));
                    ui.add_space(10.0);

                    if let Some((tex, name, _)) = loaded {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 12.0;
                            ui.add(
                                egui::Image::new((tex.id(), egui::vec2(124.0, 124.0)))
                                    .corner_radius(12.0)
                                    .fit_to_exact_size(egui::vec2(124.0, 124.0)),
                            );
                            ui.vertical(|ui| {
                                ui.add_space(8.0);
                                ui.label(bold(15.0, assets::truncate_name(name, 22)).color(TEXT))
                                    .on_hover_text(name);
                                ui.label(dim(13.0, "можно заменить в любой момент"));
                            });
                        });
                    } else {
                        let (rect, _) = ui.allocate_exact_size(
                            egui::vec2(ui.available_width(), 124.0),
                            egui::Sense::hover(),
                        );
                        let painter = ui.painter_at(rect);
                        painter.rect_filled(rect, 12.0, INPUT_BG);
                        painter.rect_stroke(
                            rect,
                            12.0,
                            Stroke::new(1.0_f32, HAIRLINE),
                            egui::StrokeKind::Inside,
                        );
                        painter.text(
                            rect.center(),
                            Align2::CENTER_CENTER,
                            "PNG, JPG или WebP",
                            FontId::new(13.5, FontFamily::Proportional),
                            TEXT_FAINT,
                        );
                    }

                    ui.add_space(12.0);
                    let btn_size = egui::vec2(ui.available_width(), 40.0);
                    let clicked = if emphasize_button {
                        accent_button(ui, button_label, btn_size, true).clicked()
                    } else {
                        ui.add(
                            egui::Button::new(RichText::new(button_label).size(14.5))
                                .min_size(btn_size),
                        )
                        .clicked()
                    };
                    if clicked {
                        actions.push(pick_action);
                    }

                    ui.add_space(14.0);
                    ui.label(faint(12.5, "Или выбери из встроенных"));
                    ui.add_space(2.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let selected_builtin = loaded.and_then(|(_, _, b)| *b);
                        for (i, entry) in builtins.iter().enumerate() {
                            let selected = selected_builtin == Some(entry.name);
                            let resp = ui
                                .add(
                                    egui::Image::new(&entry.thumb)
                                        .fit_to_exact_size(egui::vec2(60.0, 60.0))
                                        .corner_radius(10.0)
                                        .sense(egui::Sense::click()),
                                )
                                .on_hover_text(entry.name);
                            if selected {
                                ui.painter().rect_stroke(
                                    resp.rect.expand(2.0),
                                    11.0,
                                    Stroke::new(2.0_f32, ACCENT),
                                    egui::StrokeKind::Outside,
                                );
                            }
                            if resp.clicked() {
                                actions.push(if builtin_is_reference {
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

        // Precompute preview textures for already selected pictures.
        let ref_loaded: Option<(TextureHandle, String, Option<&'static str>)> =
            if let Some(img) = self.reference.as_ref() {
                let t = self
                    .ref_transformed
                    .get(img.id, &img.img, self.ref_transform);
                let tex = crop_preview_texture(
                    ui.ctx(),
                    "ref_card",
                    img.id,
                    self.ref_transform.to_bits(),
                    &t,
                    self.ref_crop,
                    124,
                    &mut self.ref_preview,
                );
                Some((tex, img.name.clone(), img.builtin))
            } else {
                None
            };
        let bg_loaded: Option<(TextureHandle, String, Option<&'static str>)> =
            if let Some(img) = self.background.as_ref() {
                let t = self.bg_transformed.get(img.id, &img.img, self.bg_transform);
                let tex = crop_preview_texture(
                    ui.ctx(),
                    "bg_card",
                    img.id,
                    self.bg_transform.to_bits(),
                    &t,
                    self.bg_crop,
                    124,
                    &mut self.bg_preview,
                );
                Some((tex, img.name.clone(), img.builtin))
            } else {
                None
            };

        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.with_layout(Layout::top_down(Align::Center), |ui| {
                    ui.add_space((avail.y * 0.05).clamp(12.0, 52.0));
                    ui.label(bold(32.0, "Преврати любую картинку в Кирилла").color(TEXT));
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new(
                            "Загрузи референс — на кого превращаем, и фон — из чего собираем.\nКак только обе картинки будут готовы, превращение запустится само.",
                        )
                        .size(15.0)
                        .color(TEXT_DIM),
                    );
                    ui.add_space(26.0);

                    let wide = avail.x >= 860.0;
                    let card_w = if wide {
                        ((avail.x - 24.0) / 2.0).clamp(360.0, 460.0)
                    } else {
                        (avail.x - 8.0).clamp(300.0, 520.0)
                    };
                    if wide {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 20.0;
                            Self::onboarding_card(
                                ui,
                                "Референс",
                                "На кого превращаем. Лучше всего подойдут портреты, где хорошо видно лицо.",
                                "Загрузить референс",
                                ref_loaded.as_ref(),
                                &self.builtin_refs,
                                card_w,
                                ref_loaded.is_none(),
                                actions,
                                UiAction::PickReference,
                                true,
                            );
                            Self::onboarding_card(
                                ui,
                                "Фон",
                                "Картинка, из пикселей которой соберём референс. Чем контрастнее и цветастее — тем интереснее.",
                                "Загрузить фон",
                                bg_loaded.as_ref(),
                                &self.builtin_bgs,
                                card_w,
                                bg_loaded.is_none(),
                                actions,
                                UiAction::PickBackground,
                                false,
                            );
                        });
                    } else {
                        Self::onboarding_card(
                            ui,
                            "Референс",
                            "На кого превращаем. Лучше всего подойдут портреты, где хорошо видно лицо.",
                            "Загрузить референс",
                            ref_loaded.as_ref(),
                            &self.builtin_refs,
                            card_w,
                            ref_loaded.is_none(),
                            actions,
                            UiAction::PickReference,
                            true,
                        );
                        ui.add_space(14.0);
                        Self::onboarding_card(
                            ui,
                            "Фон",
                            "Картинка, из пикселей которой соберём референс. Чем контрастнее и цветастее — тем интереснее.",
                            "Загрузить фон",
                            bg_loaded.as_ref(),
                            &self.builtin_bgs,
                            card_w,
                            bg_loaded.is_none(),
                            actions,
                            UiAction::PickBackground,
                            false,
                        );
                    }
                    ui.add_space(20.0);
                });
            });
    }

    // -----------------------------------------------------------------------
    // Modals
    // -----------------------------------------------------------------------

    fn modals_ui(&mut self, ctx: &egui::Context, actions: &mut Vec<UiAction>) {
        if let Some(export) = &self.export {
            let progress = if export.holding {
                0.99
            } else {
                ((export.frame_index as f32 + 1.0) / export.estimated_frames.max(1) as f32)
                    .min(0.97)
            };
            let title = format!(
                "Экспорт {} · {}×{}",
                export.kind.label(),
                export.size,
                export.size
            );
            let frames_text = format!(
                "{} из ~{} кадров",
                export.frame_index + 1,
                export.estimated_frames
            );
            let mut cancel = false;
            egui::Modal::new(egui::Id::new("export_progress_modal"))
                .frame(modal_frame())
                .show(ctx, |ui| {
                    ui.set_width(330.0);
                    ui.label(bold(17.0, title).color(TEXT));
                    ui.add_space(12.0);
                    paint_bar(ui, 330.0, 8.0, progress);
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label(faint(12.5, frames_text));
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.label(
                                RichText::new(format!("{:.0}%", progress * 100.0))
                                    .size(12.5)
                                    .color(TEXT_DIM),
                            );
                        });
                    });
                    ui.add_space(12.0);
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
            egui::Modal::new(egui::Id::new("export_result_modal"))
                .frame(modal_frame())
                .show(ctx, |ui| {
                    ui.set_width(380.0);
                    match modal {
                        ExportModal::Done(path) => {
                            ui.label(bold(19.0, "Готово").color(TEXT));
                            ui.add_space(6.0);
                            ui.label(dim(13.5, "Файл сохранён:"));
                            ui.add_space(4.0);
                            egui::Frame::new()
                                .fill(INPUT_BG)
                                .stroke(Stroke::new(1.0_f32, HAIRLINE))
                                .corner_radius(10.0)
                                .inner_margin(egui::Margin::same(10))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(path.display().to_string())
                                                .size(12.5)
                                                .color(TEXT_DIM)
                                                .family(FontFamily::Monospace),
                                        )
                                        .wrap(),
                                    );
                                });
                            ui.add_space(14.0);
                            ui.horizontal(|ui| {
                                if ui.button("Закрыть").clicked() {
                                    close = true;
                                }
                                let open_resp =
                                    accent_button(ui, "Открыть папку", egui::vec2(0.0, 0.0), true);
                                if open_resp.clicked() {
                                    reveal = Some(path.clone());
                                }
                            });
                        }
                        ExportModal::Error(err) => {
                            ui.label(bold(19.0, "Не удалось экспортировать").color(TEXT));
                            ui.add_space(8.0);
                            ui.add(egui::Label::new(dim(13.5, err.as_str())).wrap());
                            ui.add_space(14.0);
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
            egui::Modal::new(egui::Id::new("error_modal"))
                .frame(modal_frame())
                .show(ctx, |ui| {
                    ui.set_width(380.0);
                    ui.label(bold(17.0, "Ошибка").color(TEXT));
                    ui.add_space(8.0);
                    ui.add(egui::Label::new(dim(13.5, err.as_str())).wrap());
                    ui.add_space(14.0);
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

        // While something is animating or computing, keep repainting every
        // frame. When everything is idle, egui wakes us up on input events.
        let keep_repainting = self.job.is_some()
            || self.export.is_some()
            || self.preview.playing
            || self.dirty
            || self.export_modal.is_some()
            || self.error_message.is_some();
        if keep_repainting {
            ctx.request_repaint();
        }
    }
}
