use std::io::Cursor;
use std::path::Path;

use color_quant::NeuQuant;
use mp4::{AvcConfig, Bytes, MediaConfig, Mp4Config, Mp4Sample, Mp4Writer, TrackConfig, TrackType};
use openh264::encoder::{
    BitRate, Complexity, Encoder, EncoderConfig, FrameRate, FrameType, IntraFramePeriod, Level,
    Profile, RateControlMode, SpsPpsStrategy, VuiConfig,
};
use openh264::formats::{RgbaSliceU8, YUVBuffer};
use openh264::{OpenH264API, nal_units};

use crate::app::SeedColor;

/// The morph simulation assumes 60 steps per second of animation.
pub const SIM_HZ: f32 = 60.0;

pub const GIF_RESOLUTION: u32 = 360;
pub const GIF_SIZE_OPTIONS: [u32; 4] = [320, 360, 400, 480];
pub const GIF_NOMINAL_FPS: f32 = 8.0;
pub const GIF_MAX_SIZE: usize = 14 * 1024 * 1024;

pub const MP4_RESOLUTION: u32 = 720;
pub const MP4_SIZE_OPTIONS: [u32; 3] = [540, 720, 1080];
pub const MP4_FPS: u32 = 30;
pub const MP4_BITRATE_BPS: u32 = 4_000_000;
const MP4_TIMESCALE: u32 = 30_000;
const MP4_SAMPLE_DURATION: u32 = MP4_TIMESCALE / MP4_FPS;

/// Hard upper bound for exported animations (so a stalled simulation can never
/// keep an export running forever). Slow-motion MP4s at 0.25x need ~1400 frames.
pub const MAX_EXPORT_FRAMES: u32 = 2000;

/// How long the final frame is held before the export ends, in seconds.
const END_HOLD_SECONDS: f32 = 0.45;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExportKind {
    Gif,
    Mp4,
}

impl ExportKind {
    pub fn extension(self) -> &'static str {
        match self {
            ExportKind::Gif => "gif",
            ExportKind::Mp4 => "mp4",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ExportKind::Gif => "GIF",
            ExportKind::Mp4 => "MP4",
        }
    }

    /// GIF frame delay in hundredths of a second for the requested playback
    /// speed. The nominal speed is 8 fps; faster playback shortens the delay.
    pub fn gif_delay_cs(self, speed: f32) -> u16 {
        match self {
            ExportKind::Gif => {
                ((100.0 / (GIF_NOMINAL_FPS * speed.max(0.01))).round() as i64).clamp(2, 50) as u16
            }
            ExportKind::Mp4 => 0,
        }
    }

    /// Real frames per second of the exported file at the given playback speed.
    pub fn frame_rate(self, speed: f32) -> f32 {
        match self {
            ExportKind::Gif => 100.0 / self.gif_delay_cs(speed) as f32,
            ExportKind::Mp4 => MP4_FPS as f32,
        }
    }

    /// Average number of simulation steps between two exported frames so the
    /// exported file plays back at the same speed as the preview.
    pub fn steps_per_frame(self, speed: f32) -> f32 {
        SIM_HZ * speed / self.frame_rate(speed)
    }

    /// Number of extra frames to hold the finished result at the end.
    pub fn hold_frames(self, speed: f32) -> u32 {
        ((END_HOLD_SECONDS * self.frame_rate(speed)).round() as u32).max(1)
    }
}

// ---------------------------------------------------------------------------
// GIF
// ---------------------------------------------------------------------------

pub struct GifEncoderState {
    encoder: gif::Encoder<Vec<u8>>,
    palette: NeuQuant,
    width: u16,
    height: u16,
    delay_cs: u16,
    pub size_limit_hit: bool,
}

impl GifEncoderState {
    pub fn new(active_colors: &[SeedColor], speed: f32, size: u32) -> Result<Self, String> {
        let colors = active_colors
            .iter()
            .flat_map(|s| {
                s.rgba
                    .map(|f| (if f >= 1.0 { 255.0 } else { f * 256.0 }) as u8)
            })
            .collect::<Vec<u8>>();
        let palette = NeuQuant::new(1, 256, &colors);
        let mut encoder =
            gif::Encoder::new(vec![], size as u16, size as u16, &palette.color_map_rgb())
                .map_err(|e| format!("GIF: {e}"))?;
        encoder
            .set_repeat(gif::Repeat::Infinite)
            .map_err(|e| format!("GIF: {e}"))?;
        Ok(Self {
            encoder,
            palette,
            width: size as u16,
            height: size as u16,
            delay_cs: ExportKind::Gif.gif_delay_cs(speed),
            size_limit_hit: false,
        })
    }

    pub fn add_frame(&mut self, rgba: &[u8]) -> Result<(), String> {
        let (pixels_rgba, _) = rgba.as_chunks::<4>();
        let pixels: Vec<u8> = pixels_rgba
            .iter()
            .map(|pix| self.palette.index_of(pix) as u8)
            .collect();
        let mut frame = gif::Frame::from_indexed_pixels(self.width, self.height, pixels, None);
        let estimated_size = self.encoder.get_ref().len() + frame.buffer.len() + 32;
        if estimated_size > GIF_MAX_SIZE {
            self.size_limit_hit = true;
            return Ok(());
        }
        frame.delay = self.delay_cs;
        frame.dispose = gif::DisposalMethod::Keep;
        self.encoder
            .write_frame(&frame)
            .map_err(|e| format!("GIF: {e}"))?;
        Ok(())
    }

    pub fn finish(self) -> Result<Vec<u8>, String> {
        self.encoder.into_inner().map_err(|e| format!("GIF: {e}"))
    }
}

// ---------------------------------------------------------------------------
// MP4 (H.264 via OpenH264, muxed with the `mp4` crate)
// ---------------------------------------------------------------------------

pub struct Mp4EncoderState {
    encoder: Encoder,
    writer: Option<Mp4Writer<Cursor<Vec<u8>>>>,
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
    yuv: YUVBuffer,
    width: u16,
    height: u16,
    frame_index: u32,
}

/// Splits an Annex-B H.264 bitstream into NAL units, strips start codes and
/// padding, and separates parameter sets from slice data.
struct NalSplit {
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
    /// Length-prefixed (AVCC) slice NALs ready for an MP4 sample.
    sample: Vec<u8>,
}

fn split_bitstream(raw: &[u8]) -> NalSplit {
    let mut out = NalSplit {
        sps: None,
        pps: None,
        sample: Vec::with_capacity(raw.len()),
    };
    for nal in nal_units(raw) {
        let Some(pos) = nal.windows(3).position(|w| w == [0, 0, 1]) else {
            continue;
        };
        let mut body = &nal[pos + 3..];
        while let Some((&0, rest)) = body.split_first() {
            body = rest;
        }
        while let Some((&0, rest)) = body.split_last() {
            body = rest;
        }
        let Some(&header) = body.first() else {
            continue;
        };
        match header & 0x1f {
            7 => out.sps = Some(body.to_vec()),
            8 => out.pps = Some(body.to_vec()),
            1 | 5 => {
                out.sample
                    .extend_from_slice(&(body.len() as u32).to_be_bytes());
                out.sample.extend_from_slice(body);
            }
            // SEI, AUD, filler data etc. are not needed in the muxed stream.
            _ => {}
        }
    }
    out
}

impl Mp4EncoderState {
    pub fn new(size: u32) -> Result<Self, String> {
        let api = OpenH264API::from_source();
        let level = if size > MP4_RESOLUTION {
            Level::Level_4_0
        } else {
            Level::Level_3_1
        };
        let bitrate = (MP4_BITRATE_BPS as f32 * (size as f32 / MP4_RESOLUTION as f32).powi(2))
            .max(1_500_000.0) as u32;
        let config = EncoderConfig::new()
            .rate_control_mode(RateControlMode::Quality)
            .bitrate(BitRate::from_bps(bitrate))
            .max_frame_rate(FrameRate::from_hz(MP4_FPS as f32))
            .skip_frames(false)
            .profile(Profile::Main)
            .level(level)
            .complexity(Complexity::High)
            .sps_pps_strategy(SpsPpsStrategy::ConstantId)
            .vui(VuiConfig::bt601())
            .intra_frame_period(IntraFramePeriod::from_num_frames(60));
        let encoder = Encoder::with_api_config(api, config)
            .map_err(|e| format!("Не удалось создать H.264 кодировщик: {e}"))?;
        Ok(Self {
            encoder,
            writer: None,
            sps: None,
            pps: None,
            yuv: YUVBuffer::new(size as usize, size as usize),
            width: size as u16,
            height: size as u16,
            frame_index: 0,
        })
    }

    pub fn add_frame(&mut self, rgba: &[u8]) -> Result<(), String> {
        let (w, h) = (self.width as usize, self.height as usize);
        assert_eq!(rgba.len(), w * h * 4);
        self.yuv.read_rgba8(RgbaSliceU8::new(rgba, (w, h)));

        let (is_sync, sps, pps, sample) = {
            let bitstream = self
                .encoder
                .encode(&self.yuv)
                .map_err(|e| format!("Ошибка кодирования H.264: {e}"))?;
            let is_sync = matches!(bitstream.frame_type(), FrameType::IDR);
            let mut raw = Vec::new();
            bitstream.write_vec(&mut raw);
            let split = split_bitstream(&raw);
            (is_sync, split.sps, split.pps, split.sample)
        };

        if self.sps.is_none() {
            self.sps = sps;
        }
        if self.pps.is_none() {
            self.pps = pps;
        }
        if sample.is_empty() {
            return Err("Кодировщик H.264 вернул пустой кадр".to_owned());
        }

        if self.writer.is_none() {
            let sps = self
                .sps
                .clone()
                .ok_or_else(|| "В H.264 потоке нет SPS".to_owned())?;
            let pps = self
                .pps
                .clone()
                .ok_or_else(|| "В H.264 потоке нет PPS".to_owned())?;
            let config = Mp4Config {
                major_brand: mp4::FourCC::from(*b"isom"),
                minor_version: 512,
                compatible_brands: vec![
                    mp4::FourCC::from(*b"isom"),
                    mp4::FourCC::from(*b"iso2"),
                    mp4::FourCC::from(*b"avc1"),
                    mp4::FourCC::from(*b"mp41"),
                ],
                timescale: 1000,
            };
            let mut writer = Mp4Writer::write_start(Cursor::new(Vec::new()), &config)
                .map_err(|e| format!("MP4: {e}"))?;
            let track = TrackConfig {
                track_type: TrackType::Video,
                timescale: MP4_TIMESCALE,
                language: "und".to_owned(),
                media_conf: MediaConfig::AvcConfig(AvcConfig {
                    width: self.width,
                    height: self.height,
                    seq_param_set: sps,
                    pic_param_set: pps,
                }),
            };
            writer.add_track(&track).map_err(|e| format!("MP4: {e}"))?;
            self.writer = Some(writer);
        }

        let writer = self.writer.as_mut().expect("writer was just created");
        let mp4_sample = Mp4Sample {
            start_time: self.frame_index as u64 * MP4_SAMPLE_DURATION as u64,
            duration: MP4_SAMPLE_DURATION,
            rendering_offset: 0,
            is_sync,
            bytes: Bytes::from(sample),
        };
        writer
            .write_sample(1, &mp4_sample)
            .map_err(|e| format!("MP4: {e}"))?;
        self.frame_index += 1;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Vec<u8>, String> {
        let mut writer = self
            .writer
            .take()
            .ok_or_else(|| "Видео не содержит ни одного кадра".to_owned())?;
        writer.write_end().map_err(|e| format!("MP4: {e}"))?;
        Ok(writer.into_writer().into_inner())
    }
}

// ---------------------------------------------------------------------------
// Unified encoder
// ---------------------------------------------------------------------------

pub enum ExportEncoder {
    Gif(GifEncoderState),
    Mp4(Box<Mp4EncoderState>),
}

impl ExportEncoder {
    pub fn new(
        kind: ExportKind,
        colors: &[SeedColor],
        speed: f32,
        size: u32,
    ) -> Result<Self, String> {
        match kind {
            ExportKind::Gif => Ok(ExportEncoder::Gif(GifEncoderState::new(
                colors, speed, size,
            )?)),
            ExportKind::Mp4 => Ok(ExportEncoder::Mp4(Box::new(Mp4EncoderState::new(size)?))),
        }
    }

    pub fn add_frame(&mut self, rgba: &[u8]) -> Result<(), String> {
        match self {
            ExportEncoder::Gif(enc) => enc.add_frame(rgba),
            ExportEncoder::Mp4(enc) => enc.add_frame(rgba),
        }
    }

    /// True when a GIF hit its size cap and no more frames are being written.
    pub fn size_limit_hit(&self) -> bool {
        match self {
            ExportEncoder::Gif(enc) => enc.size_limit_hit,
            ExportEncoder::Mp4(_) => false,
        }
    }

    /// Encodes the trailer and writes the finished file to `path`.
    pub fn finish(self, path: &Path) -> Result<(), String> {
        let data = match self {
            ExportEncoder::Gif(enc) => enc.finish()?,
            ExportEncoder::Mp4(enc) => enc.finish()?,
        };
        std::fs::write(path, data).map_err(|e| format!("Не удалось сохранить файл: {e}"))
    }
}
