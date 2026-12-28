use std::sync::Arc;

use image::imageops;

use crate::app::calculate::ProgressMsg;

pub type SourceImg = image::RgbImage;

/// Receives progress messages from a running calculation.
pub trait ProgressSink {
    fn send(&mut self, msg: ProgressMsg);
}

impl ProgressSink for std::sync::mpsc::SyncSender<ProgressMsg> {
    fn send(&mut self, msg: ProgressMsg) {
        let _ = std::sync::mpsc::SyncSender::send(self, msg);
    }
}

pub const MIN_GRID: u32 = 64;
pub const MAX_GRID: u32 = 1024;
pub const DEFAULT_GRID: u32 = 192;

/// The exact (Hungarian) algorithm is O(n^3), so it is only offered for small
/// grids. 64x64 already takes tens of seconds.
pub const MIN_OPTIMAL_GRID: u32 = 32;
pub const MAX_OPTIMAL_GRID: u32 = 64;

pub const MIN_PROXIMITY: i64 = 0;
pub const MAX_PROXIMITY: i64 = 50;
pub const DEFAULT_PROXIMITY: i64 = 13;

/// Describes how an image is cropped to a square before it is turned into the
/// pixel grid used by the algorithm.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CropScale {
    /// -1: all the way left, 0: center, 1: all the way right
    pub x: f32,
    /// -1: all the way up, 0: center, 1: all the way down
    pub y: f32,
    /// 1: the largest centered square, >1: zoom in
    pub scale: f32,
}

impl Default for CropScale {
    fn default() -> Self {
        Self::identity()
    }
}

impl CropScale {
    pub const fn identity() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            scale: 1.0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::identity();
    }

    pub fn is_identity(&self) -> bool {
        (self.x.abs() < 1e-4) && (self.y.abs() < 1e-4) && (self.scale - 1.0).abs() < 1e-4
    }

    /// Crops the image to a square according to these settings and resizes it
    /// to `sidelen x sidelen` pixels.
    pub fn apply(&self, img: &SourceImg, sidelen: u32) -> SourceImg {
        let (w, h) = img.dimensions();

        let s = self.scale.max(1.0);

        let base_side = w.min(h) as f32;
        let mut crop_side = (base_side / s).floor().max(1.0);
        crop_side = crop_side.min(w as f32).min(h as f32);

        let max_x_off = (w as f32 - crop_side).max(0.0);
        let max_y_off = (h as f32 - crop_side).max(0.0);

        let xn = (self.x.clamp(-1.0, 1.0) + 1.0) * 0.5;
        let yn = (self.y.clamp(-1.0, 1.0) + 1.0) * 0.5;

        let x0 = (xn * max_x_off).floor() as u32;
        let y0 = (yn * max_y_off).floor() as u32;
        let cs = crop_side as u32;
        let cropped = imageops::crop_imm(img, x0, y0, cs, cs).to_image();

        if cs == sidelen {
            cropped
        } else {
            imageops::resize(&cropped, sidelen, sidelen, imageops::FilterType::Lanczos3)
        }
    }
}

/// Rotation (90° clockwise steps) and mirroring of a picture. The flips are
/// applied first, then the rotation; the button actions use the dihedral
/// group rules so they always act on the picture as currently displayed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageTransform {
    pub rotate: u8,
    pub flip_h: bool,
    pub flip_v: bool,
}

impl Default for ImageTransform {
    fn default() -> Self {
        Self::identity()
    }
}

impl ImageTransform {
    pub const fn identity() -> Self {
        Self {
            rotate: 0,
            flip_h: false,
            flip_v: false,
        }
    }

    pub fn is_identity(&self) -> bool {
        self.rotate == 0 && !self.flip_h && !self.flip_v
    }

    pub fn to_bits(self) -> u32 {
        (self.rotate as u32 & 3) | ((self.flip_h as u32) << 2) | ((self.flip_v as u32) << 3)
    }

    pub fn rotate_left(&mut self) {
        self.rotate = (self.rotate + 3) & 3;
    }

    pub fn rotate_right(&mut self) {
        self.rotate = (self.rotate + 1) & 3;
    }

    pub fn flip_horizontal(&mut self) {
        self.rotate = (4 - self.rotate) & 3;
        self.flip_h = !self.flip_h;
    }

    pub fn flip_vertical(&mut self) {
        self.rotate = (4 - self.rotate) & 3;
        self.flip_v = !self.flip_v;
    }

    pub fn apply(&self, img: &SourceImg) -> SourceImg {
        if self.is_identity() {
            return img.clone();
        }
        let mut out = img.clone();
        if self.flip_h {
            out = imageops::flip_horizontal(&out);
        }
        if self.flip_v {
            out = imageops::flip_vertical(&out);
        }
        match self.rotate & 3 {
            1 => imageops::rotate90(&out),
            2 => imageops::rotate180(&out),
            3 => imageops::rotate270(&out),
            _ => out,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    Genetic,
    Optimal,
}

impl Algorithm {
    pub fn label(self) -> &'static str {
        match self {
            Algorithm::Genetic => "быстрый",
            Algorithm::Optimal => "оптимальный",
        }
    }
}

/// Full description of one kirillification run. Everything needed to compute
/// the result is in here, so it can be sent to a worker thread.
pub struct JobInput {
    pub reference_id: u64,
    /// Bits of the reference transform, part of the subject-mask cache key.
    pub reference_transform: u32,
    /// Already transformed reference image.
    pub reference: Arc<SourceImg>,
    /// Already transformed background image.
    pub background: Arc<SourceImg>,
    pub target_crop: CropScale,
    pub source_crop: CropScale,
    pub sidelen: u32,
    pub proximity_importance: i64,
    pub algorithm: Algorithm,
    /// When true only the main subject (face/body) of the reference is
    /// recreated from the background pixels.
    pub focus_subject: bool,
    /// Layout variant: a different seed produces a different arrangement.
    pub variant: u64,
}

/// The proximity slider is calibrated for a 128x128 grid; scale it so the
/// transformation looks similar at other resolutions.
pub fn effective_proximity(ui_value: i64, sidelen: u32) -> i64 {
    ((ui_value as f32) / (sidelen as f32 / 128.0)).round() as i64
}
