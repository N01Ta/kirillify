//! Fast guided local search for the pixel assignment.
//!
//! We have to match every target cell (reference image) to a distinct source
//! pixel (background image) minimizing
//!
//! ```text
//! sum_i  weight[i] * color_diff(pixel at i, target[i])
//!      + (proximity * squared_distance(pixel origin, i))^2
//! ```
//!
//! The original obamify used a slow random-swap hill climber. Here we keep
//! the same greedy swap idea, but
//!  * propose swaps with a source pixel whose *colour matches the target*
//!    (via a small colour lookup table) instead of blind random pairs,
//!  * evaluate 8 independent proposals at once with AVX2 (scalar fallback on
//!    other CPUs),
//!  * and finish with a short local random-swap refinement.
//!
//! Background cells have weight 0, so they only care about staying close to
//! their origin; that is what keeps the reference background from being
//! reproduced in the result.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::app::calculate::ProgressMsg;
use crate::app::calculate::util::ProgressSink;

const LANES: usize = 8;
const COLOR_BINS: usize = 16;
const BIN_COUNT: usize = COLOR_BINS * COLOR_BINS * COLOR_BINS;

/// Simple, fast xorshift RNG (deterministic).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    #[inline(always)]
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 32) as u32
    }

    #[inline(always)]
    fn below(&mut self, n: u32) -> u32 {
        ((self.next_u32() as u64 * n as u64) >> 32) as u32
    }

    #[inline(always)]
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.below((hi - lo + 1) as u32) as i32
    }
}

#[inline(always)]
fn bin_of(r: f32, g: f32, b: f32) -> usize {
    let r = ((r.clamp(0.0, 255.0) as usize) >> 4).min(COLOR_BINS - 1);
    let g = ((g.clamp(0.0, 255.0) as usize) >> 4).min(COLOR_BINS - 1);
    let b = ((b.clamp(0.0, 255.0) as usize) >> 4).min(COLOR_BINS - 1);
    (r << 8) | (g << 4) | b
}

struct ColorLut {
    start: Vec<u32>,
    items: Vec<u32>,
}

fn build_lut(src: &[[f32; 3]]) -> ColorLut {
    let mut counts = [0u32; BIN_COUNT];
    for c in src {
        counts[bin_of(c[0], c[1], c[2])] += 1;
    }
    let mut start = vec![0u32; BIN_COUNT + 1];
    for i in 0..BIN_COUNT {
        start[i + 1] = start[i] + counts[i];
    }
    let mut fill = start.clone();
    let mut items = vec![0u32; src.len()];
    for (i, c) in src.iter().enumerate() {
        let b = bin_of(c[0], c[1], c[2]);
        items[fill[b] as usize] = i as u32;
        fill[b] += 1;
    }
    ColorLut { start, items }
}

/// 8 candidate swaps in structure-of-arrays layout for SIMD evaluation.
struct Batch {
    tgt_a_r: [f32; LANES],
    tgt_a_g: [f32; LANES],
    tgt_a_b: [f32; LANES],
    col_b_r: [f32; LANES],
    col_b_g: [f32; LANES],
    col_b_b: [f32; LANES],
    tgt_b_r: [f32; LANES],
    tgt_b_g: [f32; LANES],
    tgt_b_b: [f32; LANES],
    col_a_r: [f32; LANES],
    col_a_g: [f32; LANES],
    col_a_b: [f32; LANES],
    w_a: [f32; LANES],
    w_b: [f32; LANES],
    spatial: [f32; LANES],
    old: [f32; LANES],
    a: [u32; LANES],
    b: [u32; LANES],
}

impl Batch {
    fn new() -> Self {
        Self {
            tgt_a_r: [0.0; LANES],
            tgt_a_g: [0.0; LANES],
            tgt_a_b: [0.0; LANES],
            col_b_r: [0.0; LANES],
            col_b_g: [0.0; LANES],
            col_b_b: [0.0; LANES],
            tgt_b_r: [0.0; LANES],
            tgt_b_g: [0.0; LANES],
            tgt_b_b: [0.0; LANES],
            col_a_r: [0.0; LANES],
            col_a_g: [0.0; LANES],
            col_a_b: [0.0; LANES],
            w_a: [0.0; LANES],
            w_b: [0.0; LANES],
            spatial: [0.0; LANES],
            old: [-1.0e30; LANES],
            a: [0; LANES],
            b: [0; LANES],
        }
    }

    #[inline(always)]
    fn invalidate(&mut self, lane: usize) {
        self.old[lane] = -1.0e30;
    }
}

#[allow(clippy::needless_range_loop)]
fn eval_scalar(batch: &Batch) -> [f32; LANES] {
    let mut out = [0f32; LANES];
    for k in 0..LANES {
        let dr = batch.col_b_r[k] - batch.tgt_a_r[k];
        let dg = batch.col_b_g[k] - batch.tgt_a_g[k];
        let db = batch.col_b_b[k] - batch.tgt_a_b[k];
        let c1 = dr * dr + dg * dg + db * db;
        let dr = batch.col_a_r[k] - batch.tgt_b_r[k];
        let dg = batch.col_a_g[k] - batch.tgt_b_g[k];
        let db = batch.col_a_b[k] - batch.tgt_b_b[k];
        let c2 = dr * dr + dg * dg + db * db;
        let sp = batch.spatial[k];
        let new_a = c1 * batch.w_a[k] + sp;
        let new_b = c2 * batch.w_b[k] + sp;
        out[k] = batch.old[k] - new_a - new_b;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_avx2(batch: &Batch) -> [f32; LANES] {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn ld(a: &[f32; LANES]) -> __m256 {
        unsafe { _mm256_loadu_ps(a.as_ptr()) }
    }

    unsafe {
        let dr = _mm256_sub_ps(ld(&batch.col_b_r), ld(&batch.tgt_a_r));
        let dg = _mm256_sub_ps(ld(&batch.col_b_g), ld(&batch.tgt_a_g));
        let db = _mm256_sub_ps(ld(&batch.col_b_b), ld(&batch.tgt_a_b));
        let c1 = _mm256_fmadd_ps(dr, dr, _mm256_fmadd_ps(dg, dg, _mm256_mul_ps(db, db)));

        let dr = _mm256_sub_ps(ld(&batch.col_a_r), ld(&batch.tgt_b_r));
        let dg = _mm256_sub_ps(ld(&batch.col_a_g), ld(&batch.tgt_b_g));
        let db = _mm256_sub_ps(ld(&batch.col_a_b), ld(&batch.tgt_b_b));
        let c2 = _mm256_fmadd_ps(dr, dr, _mm256_fmadd_ps(dg, dg, _mm256_mul_ps(db, db)));

        let sp = ld(&batch.spatial);
        let new_a = _mm256_fmadd_ps(c1, ld(&batch.w_a), sp);
        let new_b = _mm256_fmadd_ps(c2, ld(&batch.w_b), sp);
        let improvement = _mm256_sub_ps(ld(&batch.old), _mm256_add_ps(new_a, new_b));

        let mut out = [0f32; LANES];
        _mm256_storeu_ps(out.as_mut_ptr(), improvement);
        out
    }
}

#[cfg(target_arch = "x86_64")]
fn pick_eval() -> fn(&Batch) -> [f32; LANES] {
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        |batch| unsafe { eval_avx2(batch) }
    } else {
        eval_scalar
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn pick_eval() -> fn(&Batch) -> [f32; LANES] {
    eval_scalar
}

struct Optimizer {
    w: usize,
    n: usize,
    sidelen: u32,
    target: Vec<[f32; 3]>,
    src: Vec<[f32; 3]>,
    weights: Vec<f32>,
    prox: f32,
    lut: ColorLut,
    active: Vec<u32>,
    target_bin: Vec<u16>,

    // current assignment
    cell_src: Vec<u32>,
    pos_of_src: Vec<u32>,
    cost: Vec<f32>,

    stamp: Vec<u32>,
    cur_stamp: u32,
    rng: Rng,
    eval: fn(&Batch) -> [f32; LANES],
    batch: Batch,
    accepts: u64,
    trials: u64,
}

#[inline(always)]
fn color_diff_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    dr * dr + dg * dg + db * db
}

impl Optimizer {
    fn new(
        source_pixels: &[(u8, u8, u8)],
        target_pixels: &[(u8, u8, u8)],
        weights: &[u8],
        sidelen: u32,
        proximity: i64,
        variant: u64,
    ) -> Self {
        let w = sidelen as usize;
        let n = w * w;
        let src: Vec<[f32; 3]> = source_pixels
            .iter()
            .map(|&(r, g, b)| [r as f32, g as f32, b as f32])
            .collect();
        let target: Vec<[f32; 3]> = target_pixels
            .iter()
            .map(|&(r, g, b)| [r as f32, g as f32, b as f32])
            .collect();
        let weights_f: Vec<f32> = weights.iter().map(|&v| v as f32).collect();

        let lut = build_lut(&src);
        let active: Vec<u32> = (0..n as u32).filter(|&i| weights[i as usize] > 0).collect();
        let target_bin: Vec<u16> = target
            .iter()
            .map(|c| bin_of(c[0], c[1], c[2]) as u16)
            .collect();

        let cell_src: Vec<u32> = (0..n as u32).collect();
        let pos_of_src = cell_src.clone();
        let cost: Vec<f32> = (0..n)
            .map(|i| color_diff_sq(src[i], target[i]) * weights_f[i])
            .collect();

        Self {
            w,
            n,
            sidelen,
            target,
            src,
            weights: weights_f,
            prox: proximity as f32,
            lut,
            active,
            target_bin,
            cell_src,
            pos_of_src,
            cost,
            stamp: vec![0; n],
            cur_stamp: 0,
            rng: Rng::new(
                0x1234_5678_9ABC_DEF1
                    ^ (sidelen as u64).wrapping_mul(0x9E37_79B9)
                    ^ variant.wrapping_mul(0xD1B5_4A32_D192_ED03),
            ),
            eval: pick_eval(),
            batch: Batch::new(),
            accepts: 0,
            trials: 0,
        }
    }

    #[inline(always)]
    fn pick_source_for_bin(&mut self, bin: u16) -> Option<u32> {
        let bin = bin as usize;
        let s = self.lut.start[bin];
        let e = self.lut.start[bin + 1];
        if e > s {
            return Some(self.lut.items[(s + self.rng.below(e - s)) as usize]);
        }
        // Empty bin: try a random neighbouring colour bin.
        let r = (bin >> 8) as i32;
        let g = ((bin >> 4) & 15) as i32;
        let b = (bin & 15) as i32;
        for _ in 0..3 {
            let nr = (r + self.rng.range(-1, 1)).clamp(0, 15);
            let ng = (g + self.rng.range(-1, 1)).clamp(0, 15);
            let nb = (b + self.rng.range(-1, 1)).clamp(0, 15);
            let nbin = ((nr << 8) | (ng << 4) | nb) as usize;
            let s = self.lut.start[nbin];
            let e = self.lut.start[nbin + 1];
            if e > s {
                return Some(self.lut.items[(s + self.rng.below(e - s)) as usize]);
            }
        }
        None
    }

    /// Fills one lane with the swap of cells `a` and `b`.
    #[inline(always)]
    fn fill_lane(&mut self, lane: usize, a: u32, b: u32) {
        let w = self.w;
        let sa = self.cell_src[a as usize] as usize;
        let sb = self.cell_src[b as usize] as usize;
        let ax = (a as usize % w) as f32;
        let ay = (a as usize / w) as f32;
        let bx = (b as usize % w) as f32;
        let by = (b as usize / w) as f32;
        let dx = bx - ax;
        let dy = by - ay;
        let d2 = dx * dx + dy * dy;
        let s = self.prox * d2;
        let sp = s * s;

        let ca = self.src[sa];
        let cb = self.src[sb];
        let ta = self.target[a as usize];
        let tb = self.target[b as usize];

        let batch = &mut self.batch;
        batch.tgt_a_r[lane] = ta[0];
        batch.tgt_a_g[lane] = ta[1];
        batch.tgt_a_b[lane] = ta[2];
        batch.col_b_r[lane] = cb[0];
        batch.col_b_g[lane] = cb[1];
        batch.col_b_b[lane] = cb[2];
        batch.tgt_b_r[lane] = tb[0];
        batch.tgt_b_g[lane] = tb[1];
        batch.tgt_b_b[lane] = tb[2];
        batch.col_a_r[lane] = ca[0];
        batch.col_a_g[lane] = ca[1];
        batch.col_a_b[lane] = ca[2];
        batch.w_a[lane] = self.weights[a as usize];
        batch.w_b[lane] = self.weights[b as usize];
        batch.spatial[lane] = sp;
        batch.old[lane] = self.cost[a as usize] + self.cost[b as usize];
        batch.a[lane] = a;
        batch.b[lane] = b;
    }

    /// Runs one batch of up to 8 disjoint candidate swaps and applies every
    /// improving one. Returns the number of accepted swaps.
    fn run_batch(&mut self, guided: bool, radius: i32) -> u32 {
        self.cur_stamp = self.cur_stamp.wrapping_add(1);
        let stamp = self.cur_stamp;
        for lane in 0..LANES {
            self.batch.invalidate(lane);
        }

        let mut lanes = 0usize;
        let mut attempts = 0usize;
        let max_attempts = LANES * 8;
        let active_len = self.active.len() as u32;
        let n_u32 = self.n as u32;
        let w_u32 = self.w as u32;
        let w_i32 = self.w as i32;

        while lanes < LANES && attempts < max_attempts {
            attempts += 1;

            if guided && active_len > 0 {
                let a = self.active[self.rng.below(active_len) as usize];
                let bin = self.target_bin[a as usize];
                let Some(src_idx) = self.pick_source_for_bin(bin) else {
                    continue;
                };
                let b = self.pos_of_src[src_idx as usize];
                if a == b {
                    continue;
                }
                if self.stamp[a as usize] == stamp || self.stamp[b as usize] == stamp {
                    continue;
                }
                self.stamp[a as usize] = stamp;
                self.stamp[b as usize] = stamp;
                self.fill_lane(lanes, a, b);
                lanes += 1;
            } else {
                let a = self.rng.below(n_u32);
                let ax = (a % w_u32) as i32;
                let ay = (a / w_u32) as i32;
                let bx = (ax + self.rng.range(-radius, radius)).clamp(0, w_i32 - 1);
                let by = (ay + self.rng.range(-radius, radius)).clamp(0, w_i32 - 1);
                let b = (by * w_i32 + bx) as u32;
                if a == b {
                    continue;
                }
                if self.stamp[a as usize] == stamp || self.stamp[b as usize] == stamp {
                    continue;
                }
                self.stamp[a as usize] = stamp;
                self.stamp[b as usize] = stamp;
                self.fill_lane(lanes, a, b);
                lanes += 1;
            }
        }

        if lanes == 0 {
            return 0;
        }

        let improvements = (self.eval)(&self.batch);
        let mut accepted = 0u32;
        #[allow(clippy::needless_range_loop)]
        for lane in 0..lanes {
            if improvements[lane] <= 0.0 {
                continue;
            }
            let a = self.batch.a[lane] as usize;
            let b = self.batch.b[lane] as usize;
            let sa = self.cell_src[a];
            let sb = self.cell_src[b];
            // Disjoint lanes guarantee that the pixels are still where the
            // gather saw them.
            self.cell_src[a] = sb;
            self.cell_src[b] = sa;
            self.pos_of_src[sa as usize] = b as u32;
            self.pos_of_src[sb as usize] = a as u32;
            let sp = self.batch.spatial[lane];
            self.cost[a] =
                color_diff_sq(self.src[sb as usize], self.target[a]) * self.weights[a] + sp;
            self.cost[b] =
                color_diff_sq(self.src[sa as usize], self.target[b]) * self.weights[b] + sp;
            accepted += 1;
        }
        self.accepts += accepted as u64;
        self.trials += lanes as u64;
        accepted
    }

    fn apply_weights(&self, tx: &mut impl ProgressSink, progress: f32) {
        let data: Vec<u8> = self
            .cell_src
            .iter()
            .flat_map(|&s| {
                let (r, g, b) = (
                    self.src[s as usize][0] as u8,
                    self.src[s as usize][1] as u8,
                    self.src[s as usize][2] as u8,
                );
                [r, g, b]
            })
            .collect();
        tx.send(ProgressMsg::UpdatePreview {
            width: self.sidelen,
            height: self.sidelen,
            data,
        });
        tx.send(ProgressMsg::Progress(progress));
    }

    fn assignments(&self) -> Vec<usize> {
        self.cell_src.iter().map(|&s| s as usize).collect()
    }

    fn run(&mut self, tx: &mut impl ProgressSink, cancel: &AtomicBool) -> Option<Vec<usize>> {
        let n = self.n;
        let mut last_report = std::time::Instant::now();
        let mut progress = 0.0f32;

        // Report the initial state.
        self.apply_weights(tx, 0.0);

        // Budgets are capped so that even a 900x900 or 1024x1024 grid finishes
        // in a couple of seconds instead of minutes: not only the trials per
        // generation, but also the number of generations shrink for big grids.
        const GUIDED_BUDGET: u32 = 20_000_000;
        const LOCAL_BUDGET: u32 = 16_000_000;
        const FINAL_BUDGET: u32 = 4_000_000;
        const GUIDED_TRIALS_CAP: u32 = 1_200_000;
        const LOCAL_TRIALS_CAP: u32 = 1_000_000;

        // ----- Phase 1: colour-guided swaps --------------------------------
        let active_n = self.active.len().max(1) as u32;
        let guided_gen_trials = (active_n.saturating_mul(10))
            .min(GUIDED_TRIALS_CAP)
            .max(LANES as u32 * 4);
        let max_guided_gens = (GUIDED_BUDGET / guided_gen_trials).clamp(6, 40);
        let mut guided_gens = 0;
        while guided_gens < max_guided_gens {
            if cancel.load(Ordering::Relaxed) {
                tx.send(ProgressMsg::Cancelled);
                return None;
            }
            let mut accepted = 0u32;
            let mut done_trials = 0u32;
            while done_trials < guided_gen_trials {
                accepted += self.run_batch(true, 0);
                done_trials += LANES as u32;
            }
            guided_gens += 1;
            if accepted * 250 < done_trials {
                break;
            }
            if last_report.elapsed().as_millis() >= 60 {
                progress = (progress + 0.06).min(0.75);
                self.apply_weights(tx, progress);
                last_report = std::time::Instant::now();
            }
        }

        // ----- Phase 2: local random refinement ----------------------------
        // The radius starts at a fraction of the grid and shrinks geometrically
        // down to 2 cells, spread evenly over the available generations so the
        // final passes always polish the nearest neighbours.
        let start_radius = (self.w as i32 / 8).max(3);
        let mut radius = start_radius;
        let local_gen_trials = ((n as u32).saturating_mul(6))
            .min(LOCAL_TRIALS_CAP)
            .max(LANES as u32 * 8);
        let max_local_gens = (LOCAL_BUDGET / local_gen_trials).clamp(8, 45);
        let decay = (2.0_f32 / start_radius as f32).powf(1.0 / max_local_gens.max(1) as f32);
        let mut local_gens = 0;
        loop {
            if cancel.load(Ordering::Relaxed) {
                tx.send(ProgressMsg::Cancelled);
                return None;
            }
            let mut accepted = 0u32;
            let mut done_trials = 0u32;
            while done_trials < local_gen_trials {
                accepted += self.run_batch(false, radius);
                done_trials += LANES as u32;
            }
            local_gens += 1;
            if radius <= 2 && accepted * 500 < done_trials {
                break;
            }
            if local_gens >= max_local_gens {
                break;
            }
            radius = ((radius as f32) * decay).floor().max(2.0) as i32;
            if last_report.elapsed().as_millis() >= 60 {
                progress = (progress + 0.08).min(0.97);
                self.apply_weights(tx, progress);
                last_report = std::time::Instant::now();
            }
        }

        // ----- Phase 3: another short guided pass --------------------------
        let final_trials = (guided_gen_trials / 2).max(LANES as u32 * 4);
        let max_final_gens = (FINAL_BUDGET / final_trials).clamp(2, 8);
        for _ in 0..max_final_gens {
            if cancel.load(Ordering::Relaxed) {
                tx.send(ProgressMsg::Cancelled);
                return None;
            }
            let mut accepted = 0u32;
            let mut done_trials = 0u32;
            while done_trials < final_trials {
                accepted += self.run_batch(true, 0);
                done_trials += LANES as u32;
            }
            if accepted * 300 < done_trials {
                break;
            }
        }

        Some(self.assignments())
    }
}

/// Optimizes the assignment of source pixels to target cells.
///
/// Returns `None` when cancelled.
#[allow(clippy::too_many_arguments)]
pub fn optimize(
    source_pixels: &[(u8, u8, u8)],
    target_pixels: &[(u8, u8, u8)],
    weights: &[u8],
    sidelen: u32,
    proximity: i64,
    variant: u64,
    tx: &mut impl ProgressSink,
    cancel: &AtomicBool,
) -> Option<Vec<usize>> {
    let mut opt = Optimizer::new(
        source_pixels,
        target_pixels,
        weights,
        sidelen,
        proximity,
        variant,
    );
    opt.run(tx, cancel)
}
