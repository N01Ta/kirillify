use std::mem;
use std::sync::OnceLock;

use image::ImageBuffer;

use crate::app::{SeedColor, SeedPos, preset::Preset};

/// Settling thresholds, relative to one grid cell.
const SETTLE_RMS_CELLS: f32 = 0.32;
const SETTLE_SPEED_CELLS: f32 = 0.10;

pub const DST_FORCE: f32 = 0.13;
pub const COHESION: f32 = 0.8;

/// Below this number of cells the simulation runs on the calling thread only.
const PARALLEL_MIN_CELLS: usize = 32_768;
/// Upper bound for worker threads (UI thread also participates in each phase
/// because `thread::scope` blocks it until the work is done).
const MAX_THREADS: usize = 8;

/// Tunable "physics" of the morph animation (does not change the final
/// arrangement, only how the pixels travel there).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimSettings {
    /// How quickly the swarm accelerates towards its targets (0.06..=0.30).
    pub dst_force: f32,
    /// Extra attraction between neighbours (0..=1.6).
    pub cohesion: f32,
}

impl Default for AnimSettings {
    fn default() -> Self {
        Self {
            dst_force: DST_FORCE,
            cohesion: COHESION,
        }
    }
}

fn worker_threads(cells: usize) -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    let available = *THREADS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, MAX_THREADS)
    });
    // No point in spawning threads for tiny chunks.
    available.min(cells.div_ceil(4096)).max(1)
}

/// Creates the initial seeds, colors and simulation for a finished preset,
/// scaled to a GPU canvas of `sidelen x sidelen` pixels.
pub fn init_image(
    sidelen: u32,
    source: Preset,
    anim: AnimSettings,
) -> (u32, Vec<SeedPos>, Vec<SeedColor>, Sim) {
    let imgpath = ImageBuffer::from_vec(
        source.inner.width,
        source.inner.height,
        source.inner.source_img,
    )
    .expect("preset image has invalid dimensions");
    let assignments = source.assignments;

    let (seeds, colors, seeds_n) = init_colors(sidelen, imgpath);
    let mut sim = Sim::new(anim);
    sim.cells = vec![CellBody::new(0.0, 0.0, 0.0, 0.0, 0.0); seeds_n];

    sim.set_assignments(assignments, sidelen);
    for cell in &mut sim.cells {
        cell.dst_force = anim.dst_force;
    }
    (seeds_n as u32, seeds, colors, sim)
}

fn init_colors(
    sidelen: u32,
    source: ImageBuffer<image::Rgb<u8>, Vec<u8>>,
) -> (Vec<SeedPos>, Vec<SeedColor>, usize) {
    let mut seeds = Vec::new();
    let mut colors = Vec::new();

    let width = source.width() as usize;
    let height = source.height() as usize;
    assert_eq!(width, height);

    let seeds_n = width * height;
    let pixelsize = sidelen as f32 / width as f32;

    for y in 0..width {
        for x in 0..width {
            let p = source.get_pixel(x as u32, y as u32);
            seeds.push(SeedPos {
                xy: [(x as f32 + 0.5) * pixelsize, (y as f32 + 0.5) * pixelsize],
            });
            colors.push(SeedColor {
                rgba: [
                    p[0] as f32 / 255.0,
                    p[1] as f32 / 255.0,
                    p[2] as f32 / 255.0,
                    1.0,
                ],
            });
        }
    }
    (seeds, colors, seeds_n)
}

#[derive(Clone, Copy)]
pub struct CellBody {
    srcx: f32,
    srcy: f32,
    dstx: f32,
    dsty: f32,

    velx: f32,
    vely: f32,

    accx: f32,
    accy: f32,

    dst_force: f32,
    age: u32,
}

const PERSONAL_SPACE: f32 = 0.95;
const MAX_VELOCITY: f32 = 6.0;
const ALIGNMENT_FACTOR: f32 = 0.8;

fn factor_curve(x: f32) -> f32 {
    (x * x * x).min(1000.0)
}

impl CellBody {
    fn new(srcx: f32, srcy: f32, dstx: f32, dsty: f32, dst_force: f32) -> Self {
        Self {
            srcx,
            srcy,
            dstx,
            dsty,
            dst_force,
            velx: 0.0,
            vely: 0.0,
            accx: 0.0,
            accy: 0.0,
            age: 0,
        }
    }

    /// Force towards the destination cell.
    #[inline(always)]
    fn dst_force_acc(&self, pos: &SeedPos, sidelen: f32) -> (f32, f32) {
        let elapsed = self.age as f32 / 60.0;
        let factor = if self.dst_force == 0.0 {
            0.1
        } else {
            factor_curve(elapsed * self.dst_force)
        };

        let dx = self.dstx - pos.xy[0];
        let dy = self.dsty - pos.xy[1];
        let dist = (dx * dx + dy * dy).sqrt();

        (
            (dx * dist * factor) / sidelen,
            (dy * dist * factor) / sidelen,
        )
    }

    #[inline(always)]
    fn integrate(&mut self, pos: &mut SeedPos, ax: f32, ay: f32) {
        self.velx = (self.velx + ax) * 0.97;
        self.vely = (self.vely + ay) * 0.97;
        pos.xy[0] += self.velx.clamp(-MAX_VELOCITY, MAX_VELOCITY);
        pos.xy[1] += self.vely.clamp(-MAX_VELOCITY, MAX_VELOCITY);
        self.age += 1;
    }
}

/// Force that keeps particles inside the canvas.
#[inline(always)]
fn wall_force(pos: &SeedPos, sidelen: f32, pixel_size: f32) -> (f32, f32) {
    let personal_space = pixel_size * PERSONAL_SPACE * 0.5;
    let mut ax = 0.0;
    let mut ay = 0.0;

    if pos.xy[0] < personal_space {
        ax += (personal_space - pos.xy[0]) / personal_space;
    } else if pos.xy[0] > sidelen - personal_space {
        ax -= (pos.xy[0] - (sidelen - personal_space)) / personal_space;
    }

    if pos.xy[1] < personal_space {
        ay += (personal_space - pos.xy[1]) / personal_space;
    } else if pos.xy[1] > sidelen - personal_space {
        ay -= (pos.xy[1] - (sidelen - personal_space)) / personal_space;
    }
    (ax, ay)
}

/// Repulsion weight between two neighbours. Returns 0 when they are not
/// within each other's personal space.
#[inline(always)]
fn neighbour_weight(pos: &SeedPos, other: &SeedPos, pixel_size: f32) -> f32 {
    let dx = other.xy[0] - pos.xy[0];
    let dy = other.xy[1] - pos.xy[1];
    let dist = (dx * dx + dy * dy).sqrt();
    let personal_space = pixel_size * PERSONAL_SPACE;
    if dist > 1e-5 && dist < personal_space {
        (1.0 / dist) * (personal_space - dist) / personal_space
    } else {
        0.0
    }
}

/// Total acceleration for cell `i`: walls + destination + neighbours
/// (repulsion, cohesion and velocity alignment).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn force_for_cell(
    i: usize,
    cells: &[CellBody],
    positions: &[SeedPos],
    head: &[u32],
    next: &[u32],
    grid: usize,
    pixel_size: f32,
    sidelen_f: f32,
    cohesion: f32,
) -> (f32, f32) {
    let cell = &cells[i];
    let pos = &positions[i];
    let (mut ax, mut ay) = wall_force(pos, sidelen_f, pixel_size);
    let (dst_x, dst_y) = cell.dst_force_acc(pos, sidelen_f);
    ax += dst_x;
    ay += dst_y;

    let mut avg_xvel = 0.0;
    let mut avg_yvel = 0.0;
    let mut count = 0.0;

    let col = (pos.xy[0] / pixel_size) as i32;
    let row = (pos.xy[1] / pixel_size) as i32;
    let row_min = (row - 1).max(0) as usize;
    let row_max = (row + 1).min(grid as i32 - 1) as usize;
    let col_min = (col - 1).max(0) as usize;
    let col_max = (col + 1).min(grid as i32 - 1) as usize;
    let n = cells.len();

    // Net neighbour push: repulsion (-1) plus cohesion (+cohesion * 0.8).
    let push_factor = cohesion * 0.8 - 1.0;
    for nrow in row_min..=row_max {
        let row_base = nrow * grid;
        for ncol in col_min..=col_max {
            let mut j = head[row_base + ncol];
            while j != u32::MAX {
                let other = j as usize;
                j = next[other];
                if other == i || other >= n {
                    continue;
                }
                let other_pos = &positions[other];
                let w = neighbour_weight(pos, other_pos, pixel_size);
                if w > 0.0 {
                    let ox = other_pos.xy[0] - pos.xy[0];
                    let oy = other_pos.xy[1] - pos.xy[1];
                    ax += ox * w * push_factor;
                    ay += oy * w * push_factor;
                    avg_xvel += cells[other].velx * w;
                    avg_yvel += cells[other].vely * w;
                    count += w;
                }
            }
        }
    }

    if count > 0.0 {
        avg_xvel /= count;
        avg_yvel /= count;
        ax += (avg_xvel - cell.velx) * ALIGNMENT_FACTOR;
        ay += (avg_yvel - cell.vely) * ALIGNMENT_FACTOR;
    }

    (ax, ay)
}

pub struct Sim {
    pub cells: Vec<CellBody>,
    reversed: bool,
    pub cohesion: f32,
    // Scratch buffers for the neighbour grid and forces (reused between steps).
    grid_head: Vec<u32>,
    grid_next: Vec<u32>,
    acc: Vec<(f32, f32)>,
}

impl Sim {
    pub fn new(anim: AnimSettings) -> Self {
        Self {
            cells: Vec::new(),
            reversed: false,
            cohesion: anim.cohesion,
            grid_head: Vec::new(),
            grid_next: Vec::new(),
            acc: Vec::new(),
        }
    }

    /// Updates animation parameters live, without restarting the animation.
    pub fn set_dynamics(&mut self, anim: AnimSettings) {
        self.cohesion = anim.cohesion;
        for cell in &mut self.cells {
            cell.dst_force = anim.dst_force;
        }
    }

    pub fn update(&mut self, positions: &mut [SeedPos], sidelen: u32) {
        let grid_size = (self.cells.len() as f32).sqrt();
        let pixel_size = sidelen as f32 / grid_size;
        let n = self.cells.len();
        let grid = grid_size as usize;

        if self.grid_head.len() != n {
            self.grid_head.resize(n, u32::MAX);
            self.grid_next.resize(n, u32::MAX);
            self.acc.resize(n, (0.0, 0.0));
        }
        self.grid_head.fill(u32::MAX);

        // Build the neighbour grid (cells bucketed by their current position).
        for (i, p) in positions.iter().enumerate() {
            let x = (p.xy[0] / pixel_size).floor().clamp(0.0, grid_size - 1.0) as usize;
            let y = (p.xy[1] / pixel_size).floor().clamp(0.0, grid_size - 1.0) as usize;
            let bucket = y * grid + x;
            self.grid_next[i] = self.grid_head[bucket];
            self.grid_head[bucket] = i as u32;
        }

        let sidelen_f = sidelen as f32;
        let cohesion = self.cohesion;
        let threads = if n >= PARALLEL_MIN_CELLS {
            worker_threads(n)
        } else {
            1
        };

        if threads <= 1 {
            // Small grids: plain single-threaded loop, no thread overhead.
            for i in 0..n {
                self.acc[i] = force_for_cell(
                    i,
                    &self.cells,
                    positions,
                    &self.grid_head,
                    &self.grid_next,
                    grid,
                    pixel_size,
                    sidelen_f,
                    cohesion,
                );
            }
            for ((cell, pos), &(ax, ay)) in self
                .cells
                .iter_mut()
                .zip(positions.iter_mut())
                .zip(self.acc.iter())
            {
                cell.integrate(pos, ax, ay);
            }
            return;
        }

        // Large grids: short-lived scoped threads (no idle spinning threads
        // between frames, unlike a global thread pool).

        // Phase 1: forces (parallel over cells; every cell reads its neighbours).
        {
            let cells = &self.cells;
            let positions_ro: &[SeedPos] = positions;
            let head = &self.grid_head;
            let next = &self.grid_next;
            let chunk = n.div_ceil(threads);
            std::thread::scope(|scope| {
                let mut rest = self.acc.as_mut_slice();
                let mut start = 0usize;
                while start < n {
                    let len = chunk.min(n - start);
                    let (acc_chunk, tail) = rest.split_at_mut(len);
                    rest = tail;
                    scope.spawn(move || {
                        for (j, out) in acc_chunk.iter_mut().enumerate() {
                            let i = start + j;
                            *out = force_for_cell(
                                i,
                                cells,
                                positions_ro,
                                head,
                                next,
                                grid,
                                pixel_size,
                                sidelen_f,
                                cohesion,
                            );
                        }
                    });
                    start += len;
                }
            });
        }

        // Phase 2: integration (also parallel).
        {
            let acc = &self.acc;
            let cells = &mut self.cells;
            let chunk = n.div_ceil(threads);
            std::thread::scope(|scope| {
                let mut pos_rest: &mut [SeedPos] = positions;
                let mut cells_rest: &mut [CellBody] = cells;
                let mut acc_rest: &[(f32, f32)] = acc;
                while !pos_rest.is_empty() {
                    let len = chunk.min(pos_rest.len());
                    let (pos_chunk, pos_tail) = pos_rest.split_at_mut(len);
                    let (cells_chunk, cells_tail) = cells_rest.split_at_mut(len);
                    let (acc_chunk, acc_tail) = acc_rest.split_at(len);
                    pos_rest = pos_tail;
                    cells_rest = cells_tail;
                    acc_rest = acc_tail;
                    scope.spawn(move || {
                        for ((pos, cell), &(ax, ay)) in pos_chunk
                            .iter_mut()
                            .zip(cells_chunk.iter_mut())
                            .zip(acc_chunk.iter())
                        {
                            cell.integrate(pos, ax, ay);
                        }
                    });
                }
            });
        }
    }

    pub fn set_assignments(&mut self, assignments: Vec<usize>, sidelen: u32) {
        let width = (self.cells.len() as f32).sqrt();
        let pixelsize = sidelen as f32 / width;

        for (dst_idx, src_idx) in assignments.iter().enumerate() {
            let src_x = (src_idx % width as usize) as f32;
            let src_y = (src_idx / width as usize) as f32;
            let dst_x = (dst_idx % width as usize) as f32;
            let dst_y = (dst_idx / width as usize) as f32;
            let prev = self.cells[*src_idx];

            self.cells[*src_idx] = CellBody::new(
                (src_x + 0.5) * pixelsize,
                (src_y + 0.5) * pixelsize,
                (dst_x + 0.5) * pixelsize,
                (dst_y + 0.5) * pixelsize,
                prev.dst_force,
            );
        }
    }

    /// Puts the seeds at the source positions (or at the destination positions
    /// if the simulation is currently reversed) and resets ages.
    pub fn prepare_play(&mut self, positions: &mut [SeedPos], reverse: bool) {
        if self.reversed == reverse {
            for (i, cell) in self.cells.iter_mut().enumerate() {
                positions[i].xy[0] = cell.srcx;
                positions[i].xy[1] = cell.srcy;
                cell.age = 0;
            }
        } else {
            for (i, cell) in self.cells.iter().enumerate() {
                positions[i].xy[0] = cell.dstx;
                positions[i].xy[1] = cell.dsty;
            }
            self.switch();
        }
        self.reset_motion();
    }

    /// Clears velocities and accelerations, e.g. before replaying an animation.
    pub fn reset_motion(&mut self) {
        for cell in &mut self.cells {
            cell.velx = 0.0;
            cell.vely = 0.0;
            cell.accx = 0.0;
            cell.accy = 0.0;
        }
    }

    fn switch(&mut self) {
        for cell in &mut self.cells {
            mem::swap(&mut cell.srcx, &mut cell.dstx);
            mem::swap(&mut cell.srcy, &mut cell.dsty);
            cell.age = 0;
        }
        self.reversed = !self.reversed;
    }

    /// Returns `(rms_distance, max_distance, max_speed)` of the cells relative
    /// to their destination, all measured in grid cells.
    pub fn settle_stats(&self, positions: &[SeedPos], sidelen: u32) -> (f32, f32, f32) {
        let grid = (self.cells.len() as f32).sqrt();
        let cell_size = sidelen as f32 / grid;

        let mut sum_d2 = 0.0f64;
        let mut max_d = 0.0f32;
        let mut max_speed = 0.0f32;
        for (cell, p) in self.cells.iter().zip(positions.iter()) {
            let dx = cell.dstx - p.xy[0];
            let dy = cell.dsty - p.xy[1];
            let d2 = dx * dx + dy * dy;
            sum_d2 += d2 as f64;
            max_d = max_d.max(d2.sqrt());
            max_speed = max_speed.max(cell.velx.hypot(cell.vely));
        }
        let rms = (sum_d2 / self.cells.len().max(1) as f64).sqrt() as f32;
        (rms / cell_size, max_d / cell_size, max_speed / cell_size)
    }

    /// Returns `true` once the swarm has (almost) arrived at its destination
    /// and is barely moving anymore.
    pub fn is_settled(&self, positions: &[SeedPos], sidelen: u32) -> bool {
        let (rms, _max_d, max_speed) = self.settle_stats(positions, sidelen);
        rms < SETTLE_RMS_CELLS && max_speed < SETTLE_SPEED_CELLS
    }
}
