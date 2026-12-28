/// The result of a kirillification run: the square background grid plus the
/// assignment of every background pixel to its destination cell.
#[derive(Clone)]
pub struct Preset {
    pub inner: UnprocessedPreset,
    /// `assignments[dst_idx] = src_idx` (both indices are in the square grid).
    pub assignments: Vec<usize>,
}

#[derive(Clone)]
pub struct UnprocessedPreset {
    pub width: u32,
    pub height: u32,
    /// RGB bytes, `width * height * 3`.
    pub source_img: Vec<u8>,
}
