//! Finds the main subject (face / body / salient object) of the reference
//! image so that the transformation focuses on it instead of reproducing the
//! whole reference photo with all of its background.
//!
//! Inference is done locally with the pure-Rust `tract` engine and the small
//! U^2-Netp salient-object-detection model (Apache-2.0, ~4.6 MB).

use std::io::Cursor;
use std::sync::{Arc, Mutex, OnceLock};

use image::RgbImage;
use tract_onnx::prelude::*;

use crate::app::calculate::util::CropScale;

/// U^2-Netp works on 320x320 inputs and produces a mask of the same size.
pub const MASK_SIZE: usize = 320;

const MODEL_BYTES: &[u8] = include_bytes!("../../assets/models/u2netp.onnx");

static PLAN: OnceLock<Mutex<Option<Arc<TypedRunnableModel>>>> = OnceLock::new();

fn model() -> Result<Arc<TypedRunnableModel>, String> {
    let cell = PLAN.get_or_init(|| Mutex::new(None));
    let mut guard = cell
        .lock()
        .map_err(|_| "Не удалось запустить модель выделения объекта".to_owned())?;
    if let Some(plan) = guard.as_ref() {
        return Ok(Arc::clone(plan));
    }
    let plan = tract_onnx::onnx()
        .model_for_read(&mut Cursor::new(MODEL_BYTES))
        .and_then(|m| m.with_input_fact(0, f32::fact([1, 3, MASK_SIZE, MASK_SIZE]).into()))
        .and_then(|m| m.into_optimized())
        .and_then(|m| m.into_runnable())
        .map_err(|e| format!("Не удалось загрузить модель выделения объекта: {e}"))?;
    *guard = Some(Arc::clone(&plan));
    Ok(plan)
}

/// Soft mask of the main subject, `MASK_SIZE * MASK_SIZE` values in `0..=1`,
/// row-major.
#[derive(Clone)]
pub struct SubjectMask {
    pub data: Vec<f32>,
}

pub fn sample(subject: &SubjectMask, u: f32, v: f32) -> f32 {
    let size = MASK_SIZE;
    let x = (u.clamp(0.0, 1.0) * (size - 1) as f32).clamp(0.0, (size - 1) as f32);
    let y = (v.clamp(0.0, 1.0) * (size - 1) as f32).clamp(0.0, (size - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(size - 1);
    let y1 = (y0 + 1).min(size - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let p00 = subject.data[y0 * size + x0];
    let p10 = subject.data[y0 * size + x1];
    let p01 = subject.data[y1 * size + x0];
    let p11 = subject.data[y1 * size + x1];
    let top = p00 + (p10 - p00) * fx;
    let bottom = p01 + (p11 - p01) * fx;
    top + (bottom - top) * fy
}

/// Runs U^2-Netp on the cropped reference image.
pub fn detect_subject(reference: &RgbImage, crop: CropScale) -> Result<SubjectMask, String> {
    let cropped = crop.apply(reference, MASK_SIZE as u32);
    let raw = cropped.as_raw();
    let pixels = MASK_SIZE * MASK_SIZE;

    // Preprocessing as in the original U^2-Net / rembg implementation:
    // divide by the maximum value, then per-channel mean/std normalization.
    let max_value = raw.iter().copied().max().unwrap_or(1).max(1) as f32;
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    let mut input = vec![0f32; 3 * pixels];
    for i in 0..pixels {
        for c in 0..3 {
            let v = raw[i * 3 + c] as f32 / max_value;
            input[c * pixels + i] = (v - mean[c]) / std[c];
        }
    }

    let plan = model()?;
    let tensor: Tensor = tract_ndarray::Array4::from_shape_vec((1, 3, MASK_SIZE, MASK_SIZE), input)
        .map_err(|e| format!("Ошибка подготовки входа модели: {e}"))?
        .into();
    let outputs = plan
        .run(tvec!(tensor.into()))
        .map_err(|e| format!("Ошибка модели выделения объекта: {e}"))?;
    let output = outputs[0]
        .to_plain_array_view::<f32>()
        .map_err(|e| format!("Ошибка модели выделения объекта: {e}"))?;
    let flat: Vec<f32> = output.iter().copied().collect();
    if flat.len() != pixels {
        return Err(format!(
            "Модель вернула неожиданный размер маски: {}",
            flat.len()
        ));
    }

    // Normalize to 0..=1.
    let mut min_v = f32::MAX;
    let mut max_v = f32::MIN;
    for &v in &flat {
        if v.is_finite() {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
    }
    let range = (max_v - min_v).max(1e-6);
    let data = flat
        .into_iter()
        .map(|v| {
            if v.is_finite() {
                ((v - min_v) / range).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    Ok(SubjectMask { data })
}

/// Per-cell importance weights for a `sidelen x sidelen` grid.
///
/// Cells inside the detected subject get high weights (up to 255), cells in
/// the background get zero, so only the subject is reconstructed from the
/// background pixels. Returns `None` when no clear subject was found.
pub fn weights_for_grid(subject: &SubjectMask, sidelen: u32) -> Option<Vec<u8>> {
    let mut weights = vec![0u8; (sidelen * sidelen) as usize];
    let mut sum = 0u64;
    for y in 0..sidelen {
        let v = (y as f32 + 0.5) / sidelen as f32;
        for x in 0..sidelen {
            let u = (x as f32 + 0.5) / sidelen as f32;
            let m = sample(subject, u, v);
            // Cut off low-confidence haze and saturate inside the subject.
            let t = ((m - 0.06) / 0.55).clamp(0.0, 1.0);
            let smooth = t * t * (3.0 - 2.0 * t);
            let w = (smooth * 255.0).round() as u8;
            weights[(y * sidelen + x) as usize] = w;
            sum += w as u64;
        }
    }
    let max_sum = (sidelen * sidelen) as u64 * 255;
    // If the model found essentially nothing, fall back to the full image.
    if sum * 100 < max_sum * 2 {
        None
    } else {
        Some(weights)
    }
}

type MaskKey = (u64, u32, u32, u32, u32);

static MASK_CACHE: OnceLock<Mutex<Option<(MaskKey, SubjectMask)>>> = OnceLock::new();
/// Only one neural-network inference may run at a time: cancelled worker
/// threads finishing an inference would otherwise multiply memory usage.
static INFER_LOCK: Mutex<()> = Mutex::new(());

fn cached_mask(key: MaskKey) -> Option<SubjectMask> {
    let cell = MASK_CACHE.get_or_init(|| Mutex::new(None));
    let guard = cell.lock().ok()?;
    guard
        .as_ref()
        .filter(|(k, _)| *k == key)
        .map(|(_, mask)| mask.clone())
}

/// Weights for the target grid of a job. The (slow) neural network inference is
/// cached per reference image, transform and crop, so changing resolution or
/// proximity reuses the mask.
pub fn weights_for_job(
    reference_id: u64,
    transform_bits: u32,
    reference: &RgbImage,
    crop: CropScale,
    sidelen: u32,
) -> Vec<u8> {
    let key: MaskKey = (
        reference_id,
        transform_bits,
        crop.x.to_bits(),
        crop.y.to_bits(),
        crop.scale.to_bits(),
    );
    let mut mask = cached_mask(key);
    if mask.is_none() {
        // Serialize inferences and re-check the cache after acquiring the lock:
        // a previous worker may have computed exactly this mask meanwhile.
        let _guard = INFER_LOCK.lock().ok();
        mask = cached_mask(key);
        if mask.is_none()
            && let Ok(new_mask) = detect_subject(reference, crop)
        {
            if let Some(cell) = MASK_CACHE.get()
                && let Ok(mut guard) = cell.lock()
            {
                *guard = Some((key, new_mask.clone()));
            }
            mask = Some(new_mask);
        }
    }
    let fallback = || vec![255u8; (sidelen * sidelen) as usize];
    match mask {
        Some(mask) => weights_for_grid(&mask, sidelen).unwrap_or_else(fallback),
        None => fallback(),
    }
}
