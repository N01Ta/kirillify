mod assets;
mod calculate;
mod export;
mod gui;
mod morph_sim;
mod preset;
mod subject;

#[cfg(test)]
mod tests;

use std::num::NonZeroU64;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};

use bytemuck::{Pod, Zeroable};
use eframe::CreationContext;
use egui::Color32;
use image::RgbImage;
use wgpu::util::DeviceExt;

use crate::app::assets::BuiltinPic;
use crate::app::calculate::ProgressMsg;
use crate::app::calculate::util::{
    Algorithm, CropScale, DEFAULT_GRID, DEFAULT_PROXIMITY, ImageTransform,
};
use crate::app::export::{ExportEncoder, ExportKind, GIF_RESOLUTION, MP4_RESOLUTION};
use crate::app::morph_sim::{AnimSettings, Sim};
use crate::app::preset::Preset;

/// Resolution of the GPU canvas used for the live preview.
pub(crate) const PREVIEW_RESOLUTION: u32 = 2048;
/// Size of the built-in picture thumbnails in the picker.
pub(crate) const THUMB_SIZE: u32 = 96;

// Warm charcoal + persimmon palette: darkroom-like, no generic purple neon.
pub(crate) const ACCENT: Color32 = Color32::from_rgb(242, 118, 59);
pub(crate) const ON_ACCENT: Color32 = Color32::from_rgb(28, 15, 7);
pub(crate) const ACCENT_SOFT: Color32 = Color32::from_rgb(58, 35, 23);
pub(crate) const BG: Color32 = Color32::from_rgb(13, 12, 10);
pub(crate) const PANEL_BG: Color32 = Color32::from_rgb(20, 18, 15);
pub(crate) const CARD_BG: Color32 = Color32::from_rgb(28, 25, 22);
pub(crate) const INPUT_BG: Color32 = Color32::from_rgb(15, 13, 11);
pub(crate) const BORDER: Color32 = Color32::from_rgb(44, 39, 34);
pub(crate) const HAIRLINE: Color32 = Color32::from_rgb(54, 48, 42);
pub(crate) const TEXT: Color32 = Color32::from_rgb(244, 239, 230);
pub(crate) const TEXT_DIM: Color32 = Color32::from_rgb(167, 158, 144);
pub(crate) const TEXT_FAINT: Color32 = Color32::from_rgb(124, 116, 104);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SeedPos {
    pub xy: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SeedColor {
    pub rgba: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParamsCommon {
    width: u32,
    height: u32,
    n_seeds: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParamsJfa {
    width: u32,
    height: u32,
    step: u32,
    _pad: u32,
}

/// A built-in picture from `pics/`.
pub(crate) struct BuiltinEntry {
    pub name: &'static str,
    pub img: Arc<RgbImage>,
    pub thumb: egui::TextureHandle,
}

/// An image chosen by the user (uploaded or picked from the built-in pics).
pub(crate) struct LoadedImage {
    pub id: u64,
    pub name: String,
    pub img: Arc<RgbImage>,
    pub builtin: Option<&'static str>,
}

/// Cached transformed (rotated / mirrored) version of a loaded picture.
#[derive(Default)]
pub(crate) struct TransformedCache {
    key: Option<(u64, ImageTransform)>,
    img: Option<Arc<RgbImage>>,
}

impl TransformedCache {
    pub fn get(
        &mut self,
        id: u64,
        source: &Arc<RgbImage>,
        transform: ImageTransform,
    ) -> Arc<RgbImage> {
        let key = (id, transform);
        if self.key != Some(key) || self.img.is_none() {
            let img = if transform.is_identity() {
                Arc::clone(source)
            } else {
                Arc::new(transform.apply(source))
            };
            self.img = Some(img);
            self.key = Some(key);
        }
        Arc::clone(self.img.as_ref().expect("transformed image"))
    }
}

/// Key of a cached square WYSIWYG crop preview:
/// image id, transform bits, crop x/y/scale bits, preview size.
pub(crate) type CropPreviewKey = (u64, u32, u32, u32, u32, u32);

/// Cached square preview of a crop selection.
#[derive(Default)]
pub(crate) struct CropPreviewCache {
    pub key: Option<CropPreviewKey>,
    pub tex: Option<egui::TextureHandle>,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct OverlapKey {
    pub size: u32,
    pub blend_permille: u16,
    pub ref_id: u64,
    pub ref_t: u32,
    pub ref_x: u32,
    pub ref_y: u32,
    pub ref_s: u32,
    pub bg_id: u64,
    pub bg_t: u32,
    pub bg_x: u32,
    pub bg_y: u32,
    pub bg_s: u32,
}

/// Cached big crossfade preview of both cropped pictures.
#[derive(Default)]
pub(crate) struct OverlapCache {
    pub key: Option<OverlapKey>,
    pub tex: Option<egui::TextureHandle>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ViewMode {
    Result,
    Overlap,
}

/// Playback state of the animation preview.
#[derive(Default)]
pub(crate) struct PreviewState {
    pub playing: bool,
    pub finished: bool,
    pub hold_time: f32,
    pub step_accum: f32,
    pub steps_done: u32,
}

impl PreviewState {
    pub fn restart(&mut self, autoplay: bool) {
        self.playing = autoplay;
        self.finished = false;
        self.hold_time = 0.0;
        self.step_accum = 0.0;
        self.steps_done = 0;
    }
}

/// The knobs that determine the computation result. When the result is ready
/// they are stored next to it, so a cancelled run can restore them.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct UiParams {
    pub resolution: u32,
    pub proximity: i64,
    pub algorithm: Algorithm,
    pub focus_subject: bool,
    pub variant: u64,
    pub ref_crop: CropScale,
    pub bg_crop: CropScale,
    pub ref_transform: ImageTransform,
    pub bg_transform: ImageTransform,
}

pub(crate) struct LastGood {
    pub preset: Preset,
    pub params: UiParams,
}

pub(crate) struct JobHandle {
    pub rx: mpsc::Receiver<ProgressMsg>,
    pub cancel: Arc<AtomicBool>,
}

pub(crate) struct ExportReadback {
    pub buffer: wgpu::Buffer,
    pub ready: Arc<AtomicBool>,
    pub width: u32,
    pub height: u32,
}

/// State of an export that is currently being recorded frame by frame.
pub(crate) struct ExportState {
    pub kind: ExportKind,
    pub size: u32,
    pub path: PathBuf,
    pub encoder: ExportEncoder,
    pub speed: f32,
    pub frame_index: u32,
    pub step_accum: f32,
    pub hold_frames_left: u32,
    pub holding: bool,
    pub total_steps: u32,
    pub estimated_frames: u32,
}

pub(crate) enum ExportModal {
    Done(PathBuf),
    Error(String),
}

pub struct KirillifyApp {
    // ----- images and user settings -----
    pub(crate) reference: Option<LoadedImage>,
    pub(crate) background: Option<LoadedImage>,
    next_image_id: u64,
    pub(crate) resolution: u32,
    pub(crate) proximity: i64,
    pub(crate) algorithm: Algorithm,
    pub(crate) focus_subject: bool,
    pub(crate) variant: u64,
    pub(crate) ref_crop: CropScale,
    pub(crate) bg_crop: CropScale,
    pub(crate) ref_transform: ImageTransform,
    pub(crate) bg_transform: ImageTransform,
    pub(crate) view_mode: ViewMode,
    pub(crate) overlap_blend: f32,
    pub(crate) gif_size: u32,
    pub(crate) mp4_size: u32,
    pub(crate) playback_speed: f32,
    pub(crate) looping: bool,
    pub(crate) preview: PreviewState,
    last_settle_steps: Option<u32>,

    // ----- computation -----
    pub(crate) job: Option<JobHandle>,
    pub(crate) dirty: bool,
    pub(crate) paused: bool,
    recompute_deadline: Option<f64>,
    pub(crate) last_progress: f32,
    pub(crate) preview_image: Option<RgbImage>,
    pub(crate) last_good: Option<LastGood>,
    pub(crate) error_message: Option<String>,

    // ----- export -----
    pub(crate) export: Option<ExportState>,
    export_readback: Option<ExportReadback>,
    pub(crate) export_modal: Option<ExportModal>,

    // ----- GPU canvas -----
    pub(crate) gpu: GpuCanvas,
    egui_tex_id: Option<egui::TextureId>,
    tex_dirty: bool,
    /// Whether the GPU canvas content has to be (re)rendered this frame.
    pub(crate) gpu_content_dirty: bool,
    current_filter_mode: wgpu::FilterMode,

    // ----- GUI caches -----
    pub(crate) builtin_refs: Vec<BuiltinEntry>,
    pub(crate) builtin_bgs: Vec<BuiltinEntry>,
    pub(crate) ref_preview: CropPreviewCache,
    pub(crate) bg_preview: CropPreviewCache,
    pub(crate) overlap_preview: OverlapCache,
    pub(crate) ref_transformed: TransformedCache,
    pub(crate) bg_transformed: TransformedCache,
}

/// All wgpu resources needed to draw the Voronoi-shaded morph animation.
///
/// This is separate from the egui app so it can also be driven headlessly
/// (see the export integration test).
pub(crate) struct GpuCanvas {
    pub size: (u32, u32),
    seed_count: u32,
    pub seeds: Vec<SeedPos>,
    pub colors: Vec<SeedColor>,
    pub sim: Sim,
    pub anim: AnimSettings,

    seed_buf: wgpu::Buffer,
    color_buf: wgpu::Buffer,
    params_common_buf: wgpu::Buffer,
    params_jfa_buf: wgpu::Buffer,

    seed_tex: wgpu::Texture,
    seed_tex_view: wgpu::TextureView,
    color_lookup_tex: wgpu::Texture,
    color_lookup_tex_view: wgpu::TextureView,

    ids_a: wgpu::Texture,
    ids_b: wgpu::Texture,
    ids_a_view: wgpu::TextureView,
    ids_b_view: wgpu::TextureView,

    color_tex: wgpu::Texture,
    color_view: wgpu::TextureView,

    clear_pipeline: wgpu::RenderPipeline,
    seed_splat_pipeline: wgpu::RenderPipeline,
    jfa_pipeline: wgpu::RenderPipeline,
    shade_pipeline: wgpu::RenderPipeline,

    clear_bgl: wgpu::BindGroupLayout,
    seed_bgl: wgpu::BindGroupLayout,
    jfa_bgl: wgpu::BindGroupLayout,
    shade_bgl: wgpu::BindGroupLayout,

    nearest_sampler: wgpu::Sampler,

    clear_bg_a: wgpu::BindGroup,
    clear_bg_b: wgpu::BindGroup,
    seed_bg: wgpu::BindGroup,
    jfa_bg_a_to_b: wgpu::BindGroup,
    jfa_bg_b_to_a: wgpu::BindGroup,
    shade_bg: wgpu::BindGroup,
}

fn dummy_preset() -> Preset {
    Preset {
        inner: preset::UnprocessedPreset {
            width: 8,
            height: 8,
            source_img: vec![40u8; 8 * 8 * 3],
        },
        assignments: (0..64).collect(),
    }
}

fn load_builtin_entries(
    ctx: &egui::Context,
    pics: &'static [BuiltinPic],
    prefix: &str,
) -> Vec<BuiltinEntry> {
    pics.iter()
        .enumerate()
        .map(|(i, pic)| {
            let img = assets::decode_image_bytes(pic.bytes)
                .unwrap_or_else(|e| panic!("built-in picture {} is broken: {e}", pic.name));
            let thumb_rgb = CropScale::identity().apply(&img, THUMB_SIZE);
            let thumb = ctx.load_texture(
                format!("{prefix}_thumb_{i}"),
                egui::ColorImage::from_rgb(
                    [THUMB_SIZE as usize, THUMB_SIZE as usize],
                    thumb_rgb.as_raw(),
                ),
                egui::TextureOptions::LINEAR,
            );
            BuiltinEntry {
                name: pic.name,
                img: Arc::new(img),
                thumb,
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// GpuCanvas
// ---------------------------------------------------------------------------

impl GpuCanvas {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        size: (u32, u32),
        source: Preset,
        anim: AnimSettings,
    ) -> Self {
        let (seed_count, mut seeds, colors, mut sim) = morph_sim::init_image(size.0, source, anim);
        sim.prepare_play(&mut seeds, false);

        // === Buffers ===
        let seed_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("seeds"),
            contents: bytemuck::cast_slice(&seeds),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let color_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("colors"),
            contents: bytemuck::cast_slice(&colors),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let (seed_tex, seed_tex_view) = Self::make_seed_texture(device, queue, &seeds, seed_count);
        let (color_lookup_tex, color_lookup_tex_view) =
            Self::make_color_lookup_texture(device, queue, &colors, seed_count);

        let params_common = ParamsCommon {
            width: size.0,
            height: size.1,
            n_seeds: seed_count,
            _pad: 0,
        };
        let params_common_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params_common"),
            contents: bytemuck::bytes_of(&params_common),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let params_jfa = ParamsJfa {
            width: size.0,
            height: size.1,
            step: 1,
            _pad: 0,
        };
        let params_jfa_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params_jfa"),
            contents: bytemuck::bytes_of(&params_jfa),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // === Textures ===
        let (ids_a, ids_a_view) = Self::make_ids_texture(device, size, Some("ids_a"));
        let (ids_b, ids_b_view) = Self::make_ids_texture(device, size, Some("ids_b"));
        let (color_tex, color_view) = Self::make_color_texture(device, size, Some("color"));

        // === Bind group layouts ===
        let clear_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_clear"),
            entries: &[],
        });

        let seed_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_seed_splat"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<ParamsCommon>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        let jfa_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_jfa"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(std::mem::size_of::<ParamsJfa>() as u64),
                    },
                    count: None,
                },
            ],
        });

        let shade_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_shade"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<ParamsCommon>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("nearest_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        // === Shader modules ===
        let clear_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clear.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/clear.wgsl").into()),
        });
        let seed_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("seed.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/seed.wgsl").into()),
        });
        let jfa_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("jfa.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/jfa.wgsl").into()),
        });
        let shade_sm = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shade.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/shade.wgsl").into()),
        });

        let make_pipeline_layout = |label: &str, bgl: &wgpu::BindGroupLayout| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[bgl],
                push_constant_ranges: &[],
            })
        };

        let make_render_pipeline =
            |label: &str,
             layout: &wgpu::PipelineLayout,
             module: &wgpu::ShaderModule,
             topology: wgpu::PrimitiveTopology| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(layout),
                    vertex: wgpu::VertexState {
                        module,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview: None,
                    cache: None,
                })
            };

        let clear_pl = make_pipeline_layout("pl_clear", &clear_bgl);
        let seed_pl = make_pipeline_layout("pl_seed", &seed_bgl);
        let jfa_pl = make_pipeline_layout("pl_jfa", &jfa_bgl);
        let shade_pl = make_pipeline_layout("pl_shade", &shade_bgl);

        let clear_pipeline = make_render_pipeline(
            "clear_pipeline",
            &clear_pl,
            &clear_sm,
            wgpu::PrimitiveTopology::TriangleStrip,
        );
        let seed_splat_pipeline = make_render_pipeline(
            "seed_splat_pipeline",
            &seed_pl,
            &seed_sm,
            wgpu::PrimitiveTopology::PointList,
        );
        let jfa_pipeline = make_render_pipeline(
            "jfa_pipeline",
            &jfa_pl,
            &jfa_sm,
            wgpu::PrimitiveTopology::TriangleStrip,
        );
        let shade_pipeline = make_render_pipeline(
            "shade_pipeline",
            &shade_pl,
            &shade_sm,
            wgpu::PrimitiveTopology::TriangleStrip,
        );

        // === Initial bind groups (rebuilt whenever buffers/textures change) ===
        let make_clear_bg = |label: &str| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &clear_bgl,
                entries: &[],
            })
        };
        let clear_bg_a = make_clear_bg("bg_clear_a");
        let clear_bg_b = make_clear_bg("bg_clear_b");

        let seed_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_seed_splat"),
            layout: &seed_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&seed_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params_common_buf.as_entire_binding(),
                },
            ],
        });

        let jfa_bg_a_to_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_jfa_a_to_b"),
            layout: &jfa_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&seed_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ids_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&nearest_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_jfa_buf.as_entire_binding(),
                },
            ],
        });

        let jfa_bg_b_to_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_jfa_b_to_a"),
            layout: &jfa_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&seed_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ids_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&nearest_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_jfa_buf.as_entire_binding(),
                },
            ],
        });

        let shade_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_shade"),
            layout: &shade_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&ids_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&nearest_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&seed_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&color_lookup_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params_common_buf.as_entire_binding(),
                },
            ],
        });

        Self {
            size,
            seed_count,
            seeds,
            colors,
            sim,
            anim,

            seed_buf,
            color_buf,
            params_common_buf,
            params_jfa_buf,
            seed_tex,
            seed_tex_view,
            color_lookup_tex,
            color_lookup_tex_view,
            ids_a,
            ids_b,
            ids_a_view,
            ids_b_view,
            color_tex,
            color_view,

            clear_pipeline,
            seed_splat_pipeline,
            jfa_pipeline,
            shade_pipeline,

            clear_bgl,
            seed_bgl,
            jfa_bgl,
            shade_bgl,
            nearest_sampler,

            clear_bg_a,
            clear_bg_b,
            seed_bg,
            jfa_bg_a_to_b,
            jfa_bg_b_to_a,
            shade_bg,
        }
    }

    fn apply_sim_init(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        seed_count: u32,
        seeds: Vec<SeedPos>,
        colors: Vec<SeedColor>,
        sim: Sim,
    ) {
        self.seed_count = seed_count;
        self.seeds = seeds;
        self.sim = sim;

        self.seed_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("seeds"),
            contents: bytemuck::cast_slice(&self.seeds),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let (seed_tex, seed_tex_view) =
            Self::make_seed_texture(device, queue, &self.seeds, self.seed_count);
        self.seed_tex = seed_tex;
        self.seed_tex_view = seed_tex_view;

        let params_common = ParamsCommon {
            width: self.size.0,
            height: self.size.1,
            n_seeds: self.seed_count,
            _pad: 0,
        };
        self.params_common_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params_common"),
            contents: bytemuck::bytes_of(&params_common),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        self.color_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("colors"),
            contents: bytemuck::cast_slice(&colors),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let (color_lookup_tex, color_lookup_tex_view) =
            Self::make_color_lookup_texture(device, queue, &colors, self.seed_count);
        self.color_lookup_tex = color_lookup_tex;
        self.color_lookup_tex_view = color_lookup_tex_view;

        self.colors = colors;

        self.rebuild_bind_groups(device);
    }

    /// Replaces the current simulation with a freshly initialized one for
    /// `source` at the current canvas size, starting at the "source" state.
    pub fn change_sim(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, source: Preset) {
        let (seed_count, mut seeds, colors, mut sim) =
            morph_sim::init_image(self.size.0, source, self.anim);
        sim.prepare_play(&mut seeds, false);
        self.apply_sim_init(device, queue, seed_count, seeds, colors, sim);
    }

    /// Updates the animation physics live without restarting the morph.
    pub fn set_dynamics(&mut self, anim: AnimSettings) {
        self.anim = anim;
        self.sim.set_dynamics(anim);
    }

    fn make_ids_texture(
        device: &wgpu::Device,
        size: (u32, u32),
        label: Option<&str>,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label,
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn make_color_texture(
        device: &wgpu::Device,
        size: (u32, u32),
        label: Option<&str>,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label,
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn make_seed_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        seeds: &[SeedPos],
        max_seeds: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        // Pack seeds into a 2D texture: width = 1024, height = ceil(max_seeds / 1024)
        const TEX_WIDTH: u32 = 1024;
        let tex_height = max_seeds.div_ceil(TEX_WIDTH);

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("seed_positions"),
            size: wgpu::Extent3d {
                width: TEX_WIDTH,
                height: tex_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let mut data = vec![0.0f32; (TEX_WIDTH * tex_height * 2) as usize];
        for (i, seed) in seeds.iter().enumerate() {
            data[i * 2] = seed.xy[0];
            data[i * 2 + 1] = seed.xy[1];
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(TEX_WIDTH * 8),
                rows_per_image: Some(tex_height),
            },
            wgpu::Extent3d {
                width: TEX_WIDTH,
                height: tex_height,
                depth_or_array_layers: 1,
            },
        );

        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    pub fn upload_seeds(&self, queue: &wgpu::Queue) {
        queue.write_buffer(&self.seed_buf, 0, bytemuck::cast_slice(&self.seeds));
        self.update_seed_texture_data(queue, &self.seeds);
    }

    fn update_seed_texture_data(&self, queue: &wgpu::Queue, seeds: &[SeedPos]) {
        const TEX_WIDTH: u32 = 1024;
        let tex_height = self.seed_count.div_ceil(TEX_WIDTH);

        let mut data = vec![0.0f32; (TEX_WIDTH * tex_height * 2) as usize];
        for (i, seed) in seeds.iter().enumerate() {
            data[i * 2] = seed.xy[0];
            data[i * 2 + 1] = seed.xy[1];
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.seed_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(TEX_WIDTH * 8),
                rows_per_image: Some(tex_height),
            },
            wgpu::Extent3d {
                width: TEX_WIDTH,
                height: tex_height,
                depth_or_array_layers: 1,
            },
        );
    }

    fn make_color_lookup_texture(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        colors: &[SeedColor],
        max_seeds: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        const TEX_WIDTH: u32 = 1024;
        let tex_height = max_seeds.div_ceil(TEX_WIDTH);

        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("color_lookup"),
            size: wgpu::Extent3d {
                width: TEX_WIDTH,
                height: tex_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let mut data = vec![0.0f32; (TEX_WIDTH * tex_height * 4) as usize];
        for (i, color) in colors.iter().enumerate() {
            data[i * 4] = color.rgba[0];
            data[i * 4 + 1] = color.rgba[1];
            data[i * 4 + 2] = color.rgba[2];
            data[i * 4 + 3] = color.rgba[3];
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(TEX_WIDTH * 16),
                rows_per_image: Some(tex_height),
            },
            wgpu::Extent3d {
                width: TEX_WIDTH,
                height: tex_height,
                depth_or_array_layers: 1,
            },
        );

        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }

    fn rebuild_bind_groups(&mut self, device: &wgpu::Device) {
        self.clear_bg_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_clear_a"),
            layout: &self.clear_bgl,
            entries: &[],
        });
        self.clear_bg_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_clear_b"),
            layout: &self.clear_bgl,
            entries: &[],
        });
        self.seed_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_seed_splat"),
            layout: &self.seed_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.seed_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.params_common_buf.as_entire_binding(),
                },
            ],
        });
        self.jfa_bg_a_to_b = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_jfa_a_to_b"),
            layout: &self.jfa_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.seed_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.ids_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.nearest_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.params_jfa_buf.as_entire_binding(),
                },
            ],
        });
        self.jfa_bg_b_to_a = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_jfa_b_to_a"),
            layout: &self.jfa_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.seed_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.ids_b_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.nearest_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.params_jfa_buf.as_entire_binding(),
                },
            ],
        });
        self.shade_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_shade"),
            layout: &self.shade_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.ids_a_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.nearest_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.seed_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.color_lookup_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.params_common_buf.as_entire_binding(),
                },
            ],
        });
    }

    pub fn resize_textures(
        &mut self,
        device: &wgpu::Device,
        new_size: (u32, u32),
        rebuild_bg: bool,
    ) {
        self.size = new_size;
        let (ids_a, ids_a_view) = Self::make_ids_texture(device, self.size, Some("ids_a"));
        let (ids_b, ids_b_view) = Self::make_ids_texture(device, self.size, Some("ids_b"));
        let (color_tex, color_view) = Self::make_color_texture(device, self.size, Some("color"));
        self.ids_a = ids_a;
        self.ids_a_view = ids_a_view;
        self.ids_b = ids_b;
        self.ids_b_view = ids_b_view;
        self.color_tex = color_tex;
        self.color_view = color_view;

        let params_common = ParamsCommon {
            width: self.size.0,
            height: self.size.1,
            n_seeds: self.seed_count,
            _pad: 0,
        };
        self.params_common_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params_common"),
            contents: bytemuck::bytes_of(&params_common),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let params_jfa = ParamsJfa {
            width: self.size.0,
            height: self.size.1,
            step: 1,
            _pad: 0,
        };
        self.params_jfa_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params_jfa"),
            contents: bytemuck::bytes_of(&params_jfa),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        if rebuild_bg {
            self.rebuild_bind_groups(device);
        }
    }

    pub fn run_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("voronoi_jfa_encoder"),
        });

        // 1) Clear ID texture A (where we'll splat seeds)
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("clear_ids_a"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.ids_a_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.clear_pipeline);
            rpass.set_bind_group(0, &self.clear_bg_a, &[]);
            rpass.draw(0..4, 0..1);
        }

        // 2) Seed splat into A
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("seed_splat"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.ids_a_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.seed_splat_pipeline);
            rpass.set_bind_group(0, &self.seed_bg, &[]);
            rpass.draw(0..self.seed_count, 0..1);
        }

        // 3) JFA passes, ping-pong A<->B
        let max_dim = self.size.0.max(self.size.1);
        let mut step = 1u32;
        while step < max_dim {
            step <<= 1;
        }
        step >>= 1;

        let mut flip = false;
        let mut is_first_jfa_pass = true;
        while step >= 1 {
            let pj = ParamsJfa {
                width: self.size.0,
                height: self.size.1,
                step,
                _pad: 0,
            };
            let staging = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params_jfa_staging"),
                contents: bytemuck::bytes_of(&pj),
                usage: wgpu::BufferUsages::COPY_SRC,
            });
            encoder.copy_buffer_to_buffer(
                &staging,
                0,
                &self.params_jfa_buf,
                0,
                std::mem::size_of::<ParamsJfa>() as u64,
            );
            {
                let load_op = if is_first_jfa_pass && !flip {
                    wgpu::LoadOp::Clear(wgpu::Color::WHITE)
                } else {
                    wgpu::LoadOp::Load
                };
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("jfa_step"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: if !flip {
                            &self.ids_b_view
                        } else {
                            &self.ids_a_view
                        },
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: load_op,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rpass.set_pipeline(&self.jfa_pipeline);
                rpass.set_bind_group(
                    0,
                    if !flip {
                        &self.jfa_bg_a_to_b
                    } else {
                        &self.jfa_bg_b_to_a
                    },
                    &[],
                );
                rpass.draw(0..4, 0..1);
            }
            is_first_jfa_pass = false;
            flip = !flip;
            step >>= 1;
        }

        // 4) Shade to color (the final IDs are in A if flip is true, else in B).
        if flip {
            let tmp_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg_shade_tmp_b"),
                layout: &self.shade_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&self.ids_b_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.nearest_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.seed_tex_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.color_lookup_tex_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.params_common_buf.as_entire_binding(),
                    },
                ],
            });
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shade"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.shade_pipeline);
            rpass.set_bind_group(0, &tmp_bg, &[]);
            rpass.draw(0..4, 0..1);
        } else {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("shade"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rpass.set_pipeline(&self.shade_pipeline);
            rpass.set_bind_group(0, &self.shade_bg, &[]);
            rpass.draw(0..4, 0..1);
        }

        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Writes an intermediate algorithm preview image into the color texture.
    pub fn upload_preview_image(&self, queue: &wgpu::Queue, img: &RgbImage) {
        use image::buffer::ConvertBuffer;
        let rgba: image::ImageBuffer<image::Rgba<u8>, Vec<u8>> = img.convert();
        let rgba = rgba.into_raw();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * img.width()),
                rows_per_image: Some(img.height()),
            },
            wgpu::Extent3d {
                width: img.width(),
                height: img.height(),
                depth_or_array_layers: 1,
            },
        );
    }

    /// Copies the current color texture into a staging buffer and starts an
    /// asynchronous readback.
    pub fn begin_readback(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> ExportReadback {
        let width = self.size.0;
        let height = self.size.1;
        let unpadded_bytes_per_row = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let buffer_size = padded_bytes_per_row as u64 * height as u64;

        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("export readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("copy color_tex -> buffer"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let ready = Arc::new(AtomicBool::new(false));
        let ready_in_cb = Arc::clone(&ready);
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    ready_in_cb.store(true, std::sync::atomic::Ordering::Release);
                }
            });

        ExportReadback {
            buffer: readback,
            ready,
            width,
            height,
        }
    }

    /// Returns the RGBA pixels of a finished readback, or `None` if the GPU is
    /// not done yet.
    pub fn poll_readback(rb: &ExportReadback) -> Option<Vec<u8>> {
        if !rb.ready.load(std::sync::atomic::Ordering::Acquire) {
            return None;
        }
        let width = rb.width;
        let height = rb.height;
        let unpadded_bytes_per_row = (width * 4) as usize;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = (width * 4).div_ceil(align) * align;

        let slice = rb.buffer.slice(..);
        let mapped = slice.get_mapped_range();
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height as usize {
            let start = y * padded_bytes_per_row as usize;
            let end = start + unpadded_bytes_per_row;
            rgba.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        rb.buffer.unmap();
        Some(rgba)
    }
}

// ---------------------------------------------------------------------------
// KirillifyApp
// ---------------------------------------------------------------------------

impl KirillifyApp {
    pub fn new(cc: &CreationContext<'_>) -> Self {
        let rs = cc
            .wgpu_render_state
            .as_ref()
            .expect("eframe must be built with the 'wgpu' feature and Renderer::Wgpu")
            .clone();
        let device = &rs.device;
        let queue = &rs.queue;

        gui::install_fonts(&cc.egui_ctx);
        gui::install_style(&cc.egui_ctx);

        let builtin_refs = load_builtin_entries(&cc.egui_ctx, assets::BUILTIN_REFERENCES, "ref");
        let builtin_bgs = load_builtin_entries(&cc.egui_ctx, assets::BUILTIN_BACKGROUNDS, "bg");

        let gpu = GpuCanvas::new(
            device,
            queue,
            (PREVIEW_RESOLUTION, PREVIEW_RESOLUTION),
            dummy_preset(),
            AnimSettings::default(),
        );

        Self {
            reference: None,
            background: None,
            next_image_id: 1,
            resolution: DEFAULT_GRID,
            proximity: DEFAULT_PROXIMITY,
            algorithm: Algorithm::Genetic,
            focus_subject: true,
            variant: 0,
            ref_crop: CropScale::identity(),
            bg_crop: CropScale::identity(),
            ref_transform: ImageTransform::identity(),
            bg_transform: ImageTransform::identity(),
            view_mode: ViewMode::Result,
            overlap_blend: 0.5,
            gif_size: GIF_RESOLUTION,
            mp4_size: MP4_RESOLUTION,
            playback_speed: 1.0,
            looping: true,
            preview: PreviewState::default(),
            last_settle_steps: None,

            job: None,
            dirty: false,
            paused: false,
            recompute_deadline: None,
            last_progress: 0.0,
            preview_image: None,
            last_good: None,
            error_message: None,

            export: None,
            export_readback: None,
            export_modal: None,

            gpu,
            egui_tex_id: None,
            tex_dirty: false,
            gpu_content_dirty: true,
            current_filter_mode: wgpu::FilterMode::Nearest,

            builtin_refs,
            builtin_bgs,
            ref_preview: CropPreviewCache::default(),
            bg_preview: CropPreviewCache::default(),
            overlap_preview: OverlapCache::default(),
            ref_transformed: TransformedCache::default(),
            bg_transformed: TransformedCache::default(),
        }
    }

    pub(crate) fn next_image_id(&mut self) -> u64 {
        let id = self.next_image_id;
        self.next_image_id += 1;
        id
    }

    pub(crate) fn both_images_loaded(&self) -> bool {
        self.reference.is_some() && self.background.is_some()
    }

    pub(crate) fn ensure_registered_texture(
        &mut self,
        rs: &egui_wgpu::RenderState,
        filter_mode: wgpu::FilterMode,
    ) {
        if self.tex_dirty || self.egui_tex_id.is_none() || self.current_filter_mode != filter_mode {
            let mut renderer = rs.renderer.write();
            if let Some(old_id) = self.egui_tex_id.take() {
                renderer.free_texture(&old_id);
            }
            let id =
                renderer.register_native_texture(&rs.device, &self.gpu.color_view, filter_mode);
            self.egui_tex_id = Some(id);
            self.current_filter_mode = filter_mode;
            self.tex_dirty = false;
        }
    }
}
