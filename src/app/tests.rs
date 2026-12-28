use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use super::assets;
use super::calculate::ProgressMsg;
use super::calculate::util::{Algorithm, CropScale, ImageTransform, JobInput};
use super::export::{ExportEncoder, ExportKind, GIF_RESOLUTION, MP4_RESOLUTION};
use super::morph_sim::{self, AnimSettings};
use super::preset::Preset;
use super::{ExportReadback, GpuCanvas};

fn builtin(which: &[assets::BuiltinPic], index: usize) -> Arc<image::RgbImage> {
    Arc::new(assets::decode_image_bytes(which[index].bytes).expect("builtin decodes"))
}

#[allow(clippy::too_many_arguments)]
fn run_job(
    reference_index: usize,
    background_index: usize,
    sidelen: u32,
    proximity: i64,
    focus_subject: bool,
    variant: u64,
) -> Preset {
    let input = JobInput {
        reference_id: 1000 + reference_index as u64,
        reference_transform: 0,
        reference: builtin(assets::BUILTIN_REFERENCES, reference_index),
        background: builtin(assets::BUILTIN_BACKGROUNDS, background_index),
        target_crop: CropScale::identity(),
        source_crop: CropScale::identity(),
        sidelen,
        proximity_importance: proximity,
        algorithm: Algorithm::Genetic,
        focus_subject,
        variant,
    };
    let (tx, rx) = std::sync::mpsc::sync_channel::<ProgressMsg>(16);
    let cancel = Arc::new(AtomicBool::new(false));
    let handle = std::thread::spawn({
        let cancel = Arc::clone(&cancel);
        move || {
            let mut sink = tx;
            let _ = super::calculate::process(&input, &mut sink, &cancel);
        }
    });
    let mut done = None;
    while let Ok(msg) = rx.recv() {
        match msg {
            ProgressMsg::Done(preset) => {
                done = Some(preset);
                break;
            }
            ProgressMsg::Error(err) => panic!("worker error: {err}"),
            _ => {}
        }
    }
    handle.join().unwrap();
    done.expect("worker produced a preset")
}

fn run_optimize(
    reference_index: usize,
    background_index: usize,
    sidelen: u32,
    proximity: i64,
    focus_subject: bool,
) -> Preset {
    run_job(
        reference_index,
        background_index,
        sidelen,
        proximity,
        focus_subject,
        0,
    )
}

fn run_genetic(reference_index: usize, background_index: usize, sidelen: u32) -> Preset {
    run_optimize(reference_index, background_index, sidelen, 13, true)
}

fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("kirillify-test"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::default(),
        memory_hints: Default::default(),
        trace: Default::default(),
    }))
    .ok()?;
    Some((device, queue))
}

fn render_and_read(canvas: &mut GpuCanvas, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<u8> {
    canvas.upload_seeds(queue);
    canvas.run_gpu(device, queue);
    let rb: ExportReadback = canvas.begin_readback(device, queue);
    for _ in 0..500 {
        let _ = device.poll(wgpu::PollType::Wait);
        if let Some(rgba) = GpuCanvas::poll_readback(&rb) {
            return rgba;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    panic!("GPU readback timed out");
}

#[test]
fn genetic_algorithm_produces_a_permutation() {
    let preset = run_genetic(0, 0, 64);
    assert_eq!(preset.assignments.len(), 64 * 64);
    let mut seen = vec![false; 64 * 64];
    for &src in &preset.assignments {
        assert!(!seen[src], "pixel used twice");
        seen[src] = true;
    }
    assert!(seen.into_iter().all(|v| v));
}

#[test]
fn another_variant_gives_another_layout() {
    let a = run_job(3, 0, 64, 13, true, 0);
    let b = run_job(3, 0, 64, 13, true, 1);
    assert_ne!(a.assignments, b.assignments);
}

#[test]
fn genetic_cancellation_is_quick() {
    let input = JobInput {
        reference_id: 2000,
        reference_transform: 0,
        reference: builtin(assets::BUILTIN_REFERENCES, 0),
        background: builtin(assets::BUILTIN_BACKGROUNDS, 0),
        target_crop: CropScale::identity(),
        source_crop: CropScale::identity(),
        sidelen: 128,
        proximity_importance: 13,
        algorithm: Algorithm::Genetic,
        focus_subject: true,
        variant: 0,
    };
    let (tx, rx) = std::sync::mpsc::sync_channel::<ProgressMsg>(64);
    let cancel = Arc::new(AtomicBool::new(true));
    let mut sink = tx;
    super::calculate::process(&input, &mut sink, &cancel).unwrap();
    let mut cancelled = false;
    while let Ok(msg) = rx.try_recv() {
        if matches!(msg, ProgressMsg::Cancelled) {
            cancelled = true;
        }
        if let ProgressMsg::Done(_) = msg {
            panic!("cancelled job still finished");
        }
    }
    assert!(cancelled, "cancelled job reported Cancelled");
}

#[test]
fn optimal_algorithm_matches_tiny_grid() {
    let input = JobInput {
        reference_id: 3000,
        reference_transform: 0,
        reference: builtin(assets::BUILTIN_REFERENCES, 1),
        background: builtin(assets::BUILTIN_BACKGROUNDS, 1),
        target_crop: CropScale::identity(),
        source_crop: CropScale::identity(),
        sidelen: 16,
        proximity_importance: 13,
        algorithm: Algorithm::Optimal,
        focus_subject: false,
        variant: 0,
    };
    let (tx, rx) = std::sync::mpsc::sync_channel::<ProgressMsg>(64);
    let cancel = Arc::new(AtomicBool::new(false));
    let mut sink = tx;
    super::calculate::process(&input, &mut sink, &cancel).unwrap();
    let mut done = None;
    while let Ok(msg) = rx.try_recv() {
        if let ProgressMsg::Done(preset) = msg {
            done = Some(preset);
        }
    }
    let preset = done.expect("optimal produced a preset");
    assert_eq!(preset.assignments.len(), 16 * 16);
    let mut seen = vec![false; 16 * 16];
    for &src in &preset.assignments {
        assert!(!seen[src]);
        seen[src] = true;
    }
}

#[test]
fn image_transform_group_laws() {
    let img = image::RgbImage::from_fn(3, 2, |x, y| image::Rgb([(y * 3 + x) as u8 * 20, 0, 0]));

    // Identity.
    assert_eq!(ImageTransform::identity().apply(&img), img);

    // Rotating right four times is identity, left cancels right.
    let mut t = ImageTransform::identity();
    for _ in 0..4 {
        t.rotate_right();
    }
    assert_eq!(t, ImageTransform::identity());
    t.rotate_right();
    t.rotate_left();
    assert_eq!(t, ImageTransform::identity());

    // Rotate right (clockwise) of a 3x2 image gives a 2x3 image.
    t.rotate_right();
    let rotated = t.apply(&img);
    assert_eq!(rotated.dimensions(), (2, 3));
    assert_eq!(rotated.get_pixel(0, 0), img.get_pixel(0, 1));
    assert_eq!(rotated.get_pixel(1, 0), img.get_pixel(0, 0));
    assert_eq!(rotated.get_pixel(0, 2), img.get_pixel(2, 1));

    // Mirroring twice cancels out.
    let mut f = ImageTransform::identity();
    f.flip_horizontal();
    f.flip_horizontal();
    assert_eq!(f, ImageTransform::identity());
    let mut g = ImageTransform::identity();
    g.flip_vertical();
    g.flip_vertical();
    assert_eq!(g, ImageTransform::identity());

    // F R F = R^-1 (mirroring swaps the direction of rotation).
    let mut frf = ImageTransform::identity();
    frf.flip_horizontal();
    frf.rotate_right();
    frf.flip_horizontal();
    let mut r_inv = ImageTransform::identity();
    r_inv.rotate_left();
    assert_eq!(frf.apply(&img), r_inv.apply(&img));
}

#[test]
fn mp4_encoder_smoke() {
    let mut enc =
        ExportEncoder::new(ExportKind::Mp4, &[], 1.0, MP4_RESOLUTION).expect("mp4 encoder");
    let (w, h) = (MP4_RESOLUTION as usize, MP4_RESOLUTION as usize);
    let mut rgba = vec![0u8; w * h * 4];
    for frame in 0..40u32 {
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                let r = ((x as u32 * 255 / w as u32 + frame * 6) % 256) as u8;
                let g = ((y as u32 * 255 / h as u32 + frame * 3) % 256) as u8;
                let b = ((frame * 5) % 256) as u8;
                rgba[i] = r;
                rgba[i + 1] = g;
                rgba[i + 2] = b;
                rgba[i + 3] = 255;
            }
        }
        enc.add_frame(&rgba).expect("frame encodes");
    }
    let out = std::env::temp_dir().join("kirillify_test.mp4");
    enc.finish(&out).expect("mp4 finishes");
    let meta = std::fs::metadata(&out).unwrap();
    println!("wrote {} bytes to {}", meta.len(), out.display());
    assert!(meta.len() > 5_000);
}

#[test]
fn gif_encoder_smoke() {
    use super::SeedColor;
    let colors: Vec<SeedColor> = (0..256)
        .map(|i| SeedColor {
            rgba: [
                (i % 16) as f32 / 15.0,
                ((i / 16) % 16) as f32 / 15.0,
                (i / 256) as f32,
                1.0,
            ],
        })
        .collect();
    let mut enc =
        ExportEncoder::new(ExportKind::Gif, &colors, 1.0, GIF_RESOLUTION).expect("gif encoder");
    let side = GIF_RESOLUTION as usize;
    let mut rgba = vec![0u8; side * side * 4];
    for frame in 0..12u32 {
        for y in 0..side {
            for x in 0..side {
                let i = (y * side + x) * 4;
                rgba[i] = ((x + frame as usize * 5) % 256) as u8;
                rgba[i + 1] = (y % 256) as u8;
                rgba[i + 2] = ((frame * 20) % 256) as u8;
                rgba[i + 3] = 255;
            }
        }
        enc.add_frame(&rgba).expect("gif frame");
    }
    let out = std::env::temp_dir().join("kirillify_test.gif");
    enc.finish(&out).expect("gif finishes");
    let meta = std::fs::metadata(&out).unwrap();
    println!("wrote {} bytes to {}", meta.len(), out.display());
    assert!(meta.len() > 500);
}

/// Renders the settled animation result to a PNG (same rendering path as the
/// app, but headless). Useful for quickly judging the optimizer visually.
#[test]
#[ignore = "needs a GPU; writes final frame previews to the temp dir"]
fn render_final_frames() {
    let Some((device, queue)) = headless_device() else {
        panic!("no GPU adapter");
    };
    let cases: [(usize, usize, u32, bool, &str); 7] = [
        (3, 0, 128, true, "pic4_back1_128_subject"),
        (3, 1, 128, true, "pic4_back2_128_subject"),
        (0, 0, 128, true, "pic1_back1_128_subject"),
        (1, 0, 128, true, "pic2_back1_128_subject"),
        (4, 0, 128, true, "pic5_back1_128_subject"),
        (0, 1, 128, true, "pic1_back2_128_subject"),
        (4, 1, 128, true, "pic5_back2_128_subject"),
    ];
    for (r, b, grid, focus, label) in cases {
        let started = std::time::Instant::now();
        let preset = run_optimize(r, b, grid, 13, focus);
        let optimize_time = started.elapsed();
        let side = 720u32;
        let mut canvas = GpuCanvas::new(
            &device,
            &queue,
            (side, side),
            preset,
            AnimSettings::default(),
        );
        let mut steps = 0u32;
        for step in 1..=2500u32 {
            canvas.sim.update(&mut canvas.seeds, side);
            steps = step;
            if step > 20 && canvas.sim.is_settled(&canvas.seeds, side) {
                break;
            }
        }
        let rgba = render_and_read(&mut canvas, &device, &queue);
        let mut img = image::RgbImage::new(side, side);
        for (x, y, px) in img.enumerate_pixels_mut() {
            let i = ((y * side + x) * 4) as usize;
            *px = image::Rgb([rgba[i], rgba[i + 1], rgba[i + 2]]);
        }
        let path = std::env::temp_dir().join(format!("kirillify_final_{label}.png"));
        img.save(&path).unwrap();
        println!(
            "{label}: optimize {optimize_time:?}, settle {steps} steps -> {}",
            path.display()
        );
    }
}

/// Renders the whole animation on a headless GPU and writes real GIF/MP4
/// files using the same encoders as the app. Run with:
/// `cargo test --release --lib headless_export -- --ignored --nocapture`
#[test]
#[ignore = "needs a GPU; run with --ignored --nocapture"]
fn headless_export_produces_gif_and_mp4() {
    let Some((device, queue)) = headless_device() else {
        panic!("no GPU adapter available for the headless export test");
    };
    // pic4 + back1: close-up face reference, gives a very recognisable result.
    let preset = run_optimize(3, 0, 128, 13, true);
    let speed = 1.0f32;

    for kind in [ExportKind::Gif, ExportKind::Mp4] {
        let res = match kind {
            ExportKind::Gif => GIF_RESOLUTION,
            ExportKind::Mp4 => MP4_RESOLUTION,
        };
        let mut canvas = GpuCanvas::new(
            &device,
            &queue,
            (res, res),
            preset.clone(),
            AnimSettings::default(),
        );
        let mut encoder = ExportEncoder::new(kind, &canvas.colors, speed, res).unwrap();
        let steps_per_frame = kind.steps_per_frame(speed);
        let hold_frames = kind.hold_frames(speed);

        let mut frame_index = 0u32;
        let mut step_accum = 0f32;
        let mut holding = false;
        let mut hold_left = 0u32;
        let mut total_steps = 0u32;
        let started = std::time::Instant::now();

        loop {
            let rgba = render_and_read(&mut canvas, &device, &queue);
            encoder.add_frame(&rgba).unwrap();
            frame_index += 1;

            if frame_index >= super::export::MAX_EXPORT_FRAMES || encoder.size_limit_hit() {
                break;
            }
            if holding {
                if hold_left <= 1 {
                    break;
                }
                hold_left -= 1;
            } else {
                step_accum += steps_per_frame;
                let steps = (step_accum.floor() as u32).min(60);
                step_accum -= steps as f32;
                for _ in 0..steps {
                    canvas.sim.update(&mut canvas.seeds, res);
                    total_steps += 1;
                    if total_steps > 20 && canvas.sim.is_settled(&canvas.seeds, res) {
                        holding = true;
                        hold_left = hold_frames;
                        break;
                    }
                }
            }
        }

        let out = std::env::temp_dir().join(format!("kirillify_headless.{}", kind.extension()));
        encoder.finish(&out).unwrap();
        let size = std::fs::metadata(&out).unwrap().len();
        println!(
            "{kind:?}: frames={frame_index}, sim_steps={total_steps}, time={:?}, size={size} bytes -> {}",
            started.elapsed(),
            out.display()
        );
    }
}

#[test]
#[ignore = "needs a GPU; renders animation frames for proximity 0 into the temp dir"]
fn prox0_animation_frames() {
    let Some((device, queue)) = headless_device() else {
        panic!("no GPU adapter");
    };
    let preset = run_optimize(3, 0, 128, 0, true);
    let moved = preset
        .assignments
        .iter()
        .enumerate()
        .filter(|(dst, src)| dst != *src)
        .count();
    println!(
        "proximity 0: moved cells {moved}/{}",
        preset.assignments.len()
    );
    let side = 480u32;
    let mut canvas = GpuCanvas::new(
        &device,
        &queue,
        (side, side),
        preset,
        AnimSettings::default(),
    );
    let mut settled_at = None;
    let snapshots = [0u32, 120, 240, 360, 480, 600];
    let mut next_snapshot = 0usize;
    for step in 0..=1500u32 {
        if step > 0 {
            canvas.sim.update(&mut canvas.seeds, side);
        }
        if next_snapshot < snapshots.len() && step == snapshots[next_snapshot] {
            let rgba = render_and_read(&mut canvas, &device, &queue);
            let mut img = image::RgbImage::new(side, side);
            for (x, y, px) in img.enumerate_pixels_mut() {
                let i = ((y * side + x) * 4) as usize;
                *px = image::Rgb([rgba[i], rgba[i + 1], rgba[i + 2]]);
            }
            let path = std::env::temp_dir().join(format!("kirillify_prox0_step{step}.png"));
            img.save(&path).unwrap();
            println!("saved {}", path.display());
            next_snapshot += 1;
        }
        if settled_at.is_none() && step > 20 && canvas.sim.is_settled(&canvas.seeds, side) {
            settled_at = Some(step);
        }
    }
    println!("settled at {settled_at:?}");
}

#[test]
#[ignore = "writes mask previews to the temp dir"]
fn subject_mask_smoke() {
    for pic in assets::BUILTIN_REFERENCES.iter() {
        let img = assets::decode_image_bytes(pic.bytes).unwrap();
        let started = std::time::Instant::now();
        let mask =
            super::subject::detect_subject(&img, CropScale::identity()).expect("subject mask");
        let elapsed = started.elapsed();
        let mean = mask.data.iter().sum::<f32>() / mask.data.len() as f32;
        let max = mask.data.iter().cloned().fold(0f32, f32::max);
        let weights = super::subject::weights_for_grid(&mask, 128);
        let active = weights
            .as_ref()
            .map(|w| w.iter().filter(|&&v| v > 0).count())
            .unwrap_or(0);
        println!(
            "{}: {:?}, mean mask={mean:.3}, max={max:.3}, active cells={active}",
            pic.name, elapsed
        );
        let side = super::subject::MASK_SIZE as u32;
        let mut out = image::RgbImage::new(side, side);
        for y in 0..side {
            for x in 0..side {
                let m = (mask.data[(y * side + x) as usize] * 255.0) as u8;
                out.put_pixel(x, y, image::Rgb([m, m, m]));
            }
        }
        let path = std::env::temp_dir().join(format!("kirillify_mask_{}.png", pic.name));
        out.save(&path).unwrap();
        println!("  saved {}", path.display());
    }
}

#[test]
#[ignore = "benchmark; run with --ignored --nocapture"]
fn bench_large() {
    for (grid, focus) in [(256u32, true), (512, true), (1024, true)] {
        let started = std::time::Instant::now();
        let preset = run_job(3, 0, grid, 13, focus, 0);
        println!(
            "optimize grid {grid} focus={focus}: {:?} ({} cells)",
            started.elapsed(),
            preset.assignments.len()
        );
        if grid == 1024
            && let Some((device, queue)) = headless_device()
        {
            let side = 2048u32;
            let mut canvas = GpuCanvas::new(
                &device,
                &queue,
                (side, side),
                preset,
                AnimSettings::default(),
            );
            let started = std::time::Instant::now();
            for _ in 0..3 {
                canvas.sim.update(&mut canvas.seeds, side);
            }
            println!(
                "  sim.update at 1024 grid: {:?}/step",
                started.elapsed() / 3
            );
            canvas.upload_seeds(&queue);
            let started = std::time::Instant::now();
            for _ in 0..3 {
                canvas.upload_seeds(&queue);
                canvas.run_gpu(&device, &queue);
            }
            let _ = device.poll(wgpu::PollType::Wait);
            println!(
                "  upload+run_gpu at 1024 seeds / 2048 canvas: {:?}/step",
                started.elapsed() / 3
            );
        }
    }
}

#[test]
#[ignore = "slow; run with --ignored --nocapture to time the optimal algorithm"]
fn bench_optimal() {
    for sidelen in [24u32, 32, 40, 48, 64] {
        let input = JobInput {
            reference_id: 4000,
            reference_transform: 0,
            reference: builtin(assets::BUILTIN_REFERENCES, 0),
            background: builtin(assets::BUILTIN_BACKGROUNDS, 0),
            target_crop: CropScale::identity(),
            source_crop: CropScale::identity(),
            sidelen,
            proximity_importance: 13,
            algorithm: Algorithm::Optimal,
            focus_subject: false,
            variant: 0,
        };
        let (tx, rx) = std::sync::mpsc::sync_channel::<ProgressMsg>(1 << 16);
        let cancel = Arc::new(AtomicBool::new(false));
        let start = std::time::Instant::now();
        let mut sink = tx;
        super::calculate::process(&input, &mut sink, &cancel).unwrap();
        let mut done = false;
        while let Ok(msg) = rx.try_recv() {
            if matches!(msg, ProgressMsg::Done(_)) {
                done = true;
            }
        }
        println!("optimal {sidelen}: {:?} done={done}", start.elapsed());
    }
}

#[test]
#[ignore = "slow; run with --ignored --nocapture to inspect the settling timing"]
fn settle_time_builtin_pairs() {
    for (r, b) in [(0usize, 0usize), (1, 1), (2, 2), (4, 0)] {
        let preset = run_genetic(r, b, 128);
        let (_, mut seeds, _, mut sim) =
            morph_sim::init_image(2048, preset, AnimSettings::default());
        sim.prepare_play(&mut seeds, false);
        let mut settled_at = None;
        for step in 1..=4000u32 {
            sim.update(&mut seeds, 2048);
            if step >= 20 && sim.is_settled(&seeds, 2048) {
                settled_at = Some(step);
                break;
            }
            if step % 150 == 0 {
                let (rms, max_d, max_speed) = sim.settle_stats(&seeds, 2048);
                println!(
                    "pair {r}/{b} step {step}: rms={rms:.3} max_d={max_d:.3} max_speed={max_speed:.3}"
                );
            }
        }
        println!("pair {r}/{b}: settled at {settled_at:?}");
    }
}

#[test]
#[ignore = "benchmark; run with --ignored --nocapture"]
fn bench_genetic_and_preview() {
    for grid in [64u32, 128, 192, 256] {
        let started = std::time::Instant::now();
        let _ = run_genetic(0, 0, grid);
        println!("genetic {grid}: {:?}", started.elapsed());
    }

    let Some((device, queue)) = headless_device() else {
        println!("no GPU for preview benchmark");
        return;
    };
    for grid in [128u32, 256] {
        let preset = run_genetic(0, 0, grid);
        let mut canvas = GpuCanvas::new(
            &device,
            &queue,
            (1024, 1024),
            preset,
            AnimSettings::default(),
        );
        canvas.run_gpu(&device, &queue);
        let _ = device.poll(wgpu::PollType::Wait);

        let count = 20u32;
        let started = std::time::Instant::now();
        for _ in 0..count {
            canvas.sim.update(&mut canvas.seeds, 1024);
        }
        let sim_time = started.elapsed() / count;

        let started = std::time::Instant::now();
        for _ in 0..count {
            canvas.upload_seeds(&queue);
            canvas.run_gpu(&device, &queue);
        }
        let _ = device.poll(wgpu::PollType::Wait);
        let gpu_time = started.elapsed() / count;
        println!("preview grid {grid}: sim.update={sim_time:?}, upload+run_gpu={gpu_time:?}");
    }
}
