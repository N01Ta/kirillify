use std::path::Path;

use image::RgbImage;

/// Uploaded images are downscaled to at most this many pixels per side.
/// The morphing grid itself never exceeds 256 cells, so 1024 px leaves enough
/// room for zooming into a face.
pub const MAX_IMAGE_SIDE: u32 = 1024;

pub struct BuiltinPic {
    pub name: &'static str,
    pub bytes: &'static [u8],
}

pub const BUILTIN_REFERENCES: &[BuiltinPic] = &[
    BuiltinPic {
        name: "pic1",
        bytes: include_bytes!("../../pics/references/pic1.jpg"),
    },
    BuiltinPic {
        name: "pic2",
        bytes: include_bytes!("../../pics/references/pic2.jpg"),
    },
    BuiltinPic {
        name: "pic3",
        bytes: include_bytes!("../../pics/references/pic3.jpg"),
    },
    BuiltinPic {
        name: "pic4",
        bytes: include_bytes!("../../pics/references/pic4.jpg"),
    },
    BuiltinPic {
        name: "pic5",
        bytes: include_bytes!("../../pics/references/pic5.jpg"),
    },
];

pub const BUILTIN_BACKGROUNDS: &[BuiltinPic] = &[
    BuiltinPic {
        name: "back1",
        bytes: include_bytes!("../../pics/background/back1.png"),
    },
    BuiltinPic {
        name: "back2",
        bytes: include_bytes!("../../pics/background/back2.png"),
    },
    BuiltinPic {
        name: "back3",
        bytes: include_bytes!("../../pics/background/back3.jpg"),
    },
];

pub fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage, String> {
    let img = image::load_from_memory(bytes)
        .map_err(|e| format!("Не удалось открыть изображение: {e}"))?;
    Ok(limit_size(img.to_rgb8()))
}

pub fn load_image_file(path: &Path) -> Result<RgbImage, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Не удалось прочитать файл: {e}"))?;
    decode_image_bytes(&bytes)
}

pub fn limit_size(img: RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    if w <= MAX_IMAGE_SIDE && h <= MAX_IMAGE_SIDE {
        return img;
    }
    let scale = (MAX_IMAGE_SIDE as f32 / w as f32).min(MAX_IMAGE_SIDE as f32 / h as f32);
    let nw = ((w as f32 * scale).round() as u32).max(1);
    let nh = ((h as f32 * scale).round() as u32).max(1);
    image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Lanczos3)
}

/// File name without its extension, trimmed to a sane length.
pub fn display_name_from_path(path: &Path) -> String {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    truncate_name(&stem, 24)
}

pub fn truncate_name(name: &str, max_chars: usize) -> String {
    if name.is_empty() {
        return "без названия".to_owned();
    }
    if name.chars().count() > max_chars {
        name.chars().take(max_chars).collect::<String>() + "…"
    } else {
        name.to_owned()
    }
}

/// Makes a string safe to use as a part of a file name.
pub fn sanitize_file_name(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
            out.push(c);
        } else if !c.is_whitespace() {
            // keep cyrillic and other letters, they are valid in file names
            if c.is_alphanumeric() {
                out.push(c);
            }
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "kirillify".to_owned()
    } else {
        trimmed
    }
}
