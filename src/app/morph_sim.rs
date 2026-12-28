use std::mem;

use image::ImageBuffer;

use crate::app::{SeedColor, SeedPos, preset::Preset};

/// Settling thresholds, relative to one grid cell. Tuned by simulation.
const SETTLE_RMS_CELLS: f32 = 0.32;
const SETTLE_SPEED_CELLS: f32 = 0.10;

pub const DST_FORCE: f32 = 0.13;

/// Creates the initial seeds, colors and simulation for a finished preset,
/// scaled to a GPU canvas of `sidelen x sidelen` pixels.
pub fn init_image(sidelen: u32, source: Preset) -> (u32, Vec<SeedPos>, Vec<SeedColor>, Sim) {
    let imgpath = ImageBuffer::from_vec(
        source.inner.width,
        source.inner.height,
        source.inner.source_img,
    )
    .expect("preset image has invalid dimensions");
    let assignments = source.assignments;

    let (seeds, colors, seeds_n) = init_colors(sidelen, imgpath);
    let mut sim = Sim::new();
    sim.cells = vec![CellBody::new(0.0, 0.0, 0.0, 0.0, 0.0); seeds_n];

    sim.set_assignments(assignments, sidelen);
    for cell in &mut sim.cells {
        cell.dst_force = DST_FORCE;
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

    fn update(&mut self, pos: &mut SeedPos) {
        self.velx += self.accx;
        self.vely += self.accy;

        self.accx = 0.0;
        self.accy = 0.0;

        self.velx *= 0.97;
        self.vely *= 0.97;

        pos.xy[0] += self.velx.clamp(-MAX_VELOCITY, MAX_VELOCITY);
        pos.xy[1] += self.vely.clamp(-MAX_VELOCITY, MAX_VELOCITY);

        self.age += 1;
    }

    fn apply_dst_force(&mut self, pos: &SeedPos, sidelen: f32) {
        let elapsed = self.age as f32 / 60.0;
        let factor = if self.dst_force == 0.0 {
            0.1
        } else {
            factor_curve(elapsed * self.dst_force)
        };

        let dx = self.dstx - pos.xy[0];
        let dy = self.dsty - pos.xy[1];
        let dist = (dx * dx + dy * dy).sqrt();

        self.accx += (dx * dist * factor) / sidelen;
        self.accy += (dy * dist * factor) / sidelen;
    }

    fn apply_neighbour_force(&mut self, pos: &SeedPos, other: &SeedPos, pixel_size: f32) -> f32 {
        let dx = other.xy[0] - pos.xy[0];
        let dy = other.xy[1] - pos.xy[1];
        let dist = (dx * dx + dy * dy).sqrt();
        let personal_space = pixel_size * PERSONAL_SPACE;

        let weight = (1.0 / dist) * (personal_space - dist) / personal_space;

        if dist > 0.0 && dist < personal_space {
            self.accx -= dx * weight;
            self.accy -= dy * weight;
        } else if dist < f32::EPSILON {
            // if they are exactly on top of each other, push in a random direction
            let seed = (pos.xy[0].to_bits() as u64) ^ ((pos.xy[1].to_bits() as u64) << 32);
            let mut rng = frand::Rand::with_seed(seed);

            let r1 = rng.gen_range(0.0..1.0);
            let r2 = rng.gen_range(0.0..1.0);

            self.accx += (r1 - 0.5) * 0.1;
            self.accy += (r2 - 0.5) * 0.1;
        }

        weight.max(0.0)
    }

    fn apply_wall_force(&mut self, pos: &SeedPos, sidelen: f32, pixel_size: f32) {
        let personal_space = pixel_size * PERSONAL_SPACE * 0.5;

        if pos.xy[0] < personal_space {
            self.accx += (personal_space - pos.xy[0]) / personal_space;
        } else if pos.xy[0] > sidelen - personal_space {
            self.accx -= (pos.xy[0] - (sidelen - personal_space)) / personal_space;
        }

        if pos.xy[1] < personal_space {
            self.accy += (personal_space - pos.xy[1]) / personal_space;
        } else if pos.xy[1] > sidelen - personal_space {
            self.accy -= (pos.xy[1] - (sidelen - personal_space)) / personal_space;
        }
    }

    /// Cells all belong to one group, so neighbours are pulled together a
    /// little extra to keep the swarm cohesive while it moves.
    fn apply_cohesion(&mut self, pos: SeedPos, other: SeedPos, weight: f32) {
        self.accx += (other.xy[0] - pos.xy[0]) * weight * 0.8;
        self.accy += (other.xy[1] - pos.xy[1]) * weight * 0.8;
    }
}

pub struct Sim {
    pub cells: Vec<CellBody>,
    reversed: bool,
    // Scratch buffers for the neighbour grid (reused between steps to avoid
    // allocating tens of thousands of small vectors on every frame).
    grid_head: Vec<u32>,
    grid_next: Vec<u32>,
}

impl Sim {
    pub fn new() -> Self {
        Self {
            cells: Vec::new(),
            reversed: false,
            grid_head: Vec::new(),
            grid_next: Vec::new(),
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
        }
        self.grid_head.fill(u32::MAX);

        for (i, p) in positions.iter().enumerate() {
            let x = (p.xy[0] / pixel_size).floor().clamp(0.0, grid_size - 1.0) as usize;
            let y = (p.xy[1] / pixel_size).floor().clamp(0.0, grid_size - 1.0) as usize;
            let bucket = y * grid + x;
            self.grid_next[i] = self.grid_head[bucket];
            self.grid_head[bucket] = i as u32;
        }

        for (i, cell) in self.cells.iter_mut().enumerate() {
            cell.apply_wall_force(&positions[i], sidelen as f32, pixel_size);
            cell.apply_dst_force(&positions[i], sidelen as f32);
        }

        for i in 0..n {
            let pos = positions[i].xy;
            let col = (pos[0] / pixel_size) as i32;
            let row = (pos[1] / pixel_size) as i32;
            let mut avg_xvel = 0.0;
            let mut avg_yvel = 0.0;
            let mut count = 0.0;
            let row_min = (row - 1).max(0) as usize;
            let row_max = (row + 1).min(grid as i32 - 1) as usize;
            let col_min = (col - 1).max(0) as usize;
            let col_max = (col + 1).min(grid as i32 - 1) as usize;
            for nrow in row_min..=row_max {
                let row_base = nrow * grid;
                for ncol in col_min..=col_max {
                    let mut j = self.grid_head[row_base + ncol];
                    while j != u32::MAX {
                        let other = j as usize;
                        j = self.grid_next[other];
                        if other == i {
                            continue;
                        }
                        let other_cell = positions[other];
                        let weight = self.cells[i].apply_neighbour_force(
                            &positions[i],
                            &other_cell,
                            pixel_size,
                        );

                        self.cells[i].apply_cohesion(positions[i], other_cell, weight);

                        avg_xvel += self.cells[other].velx * weight;
                        avg_yvel += self.cells[other].vely * weight;
                        count += weight;
                    }
                }
            }

            if count > 0.0 {
                avg_xvel /= count;
                avg_yvel /= count;

                self.cells[i].accx += (avg_xvel - self.cells[i].velx) * ALIGNMENT_FACTOR;
                self.cells[i].accy += (avg_yvel - self.cells[i].vely) * ALIGNMENT_FACTOR;
            }
        }

        for (index, cell) in self.cells.iter_mut().enumerate() {
            cell.update(&mut positions[index]);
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
