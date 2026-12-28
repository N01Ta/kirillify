pub mod optimize;
pub mod util;

use std::error::Error;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::app::calculate::util::{Algorithm, JobInput, ProgressSink};
use crate::app::preset::{Preset, UnprocessedPreset};
use egui::ahash::AHasher;
use pathfinding::prelude::Weights;

#[inline(always)]
fn heuristic(
    apos: (u16, u16),
    bpos: (u16, u16),
    a: (u8, u8, u8),
    b: (u8, u8, u8),
    color_weight: i64,
    spatial_weight: i64,
) -> i64 {
    let spatial = (apos.0 as i64 - bpos.0 as i64).pow(2) + (apos.1 as i64 - bpos.1 as i64).pow(2);
    let color = (a.0 as i64 - b.0 as i64).pow(2)
        + (a.1 as i64 - b.1 as i64).pow(2)
        + (a.2 as i64 - b.2 as i64).pow(2);
    color * color_weight + (spatial * spatial_weight).pow(2)
}

struct ImgDiffWeights<'a> {
    source: &'a [(u8, u8, u8)],
    target: &'a [(u8, u8, u8)],
    weights: &'a [u8],
    sidelen: usize,
    proximity_importance: i64,
}

impl Weights<i64> for ImgDiffWeights<'_> {
    fn rows(&self) -> usize {
        self.target.len()
    }

    fn columns(&self) -> usize {
        self.source.len()
    }

    #[inline(always)]
    fn at(&self, row: usize, col: usize) -> i64 {
        let (x1, y1) = (row % self.sidelen, row / self.sidelen);
        let (x2, y2) = (col % self.sidelen, col / self.sidelen);
        let (r1, g1, b1) = self.target[row];
        let (r2, g2, b2) = self.source[col];
        let weight = self.weights[row] as i64;
        -heuristic(
            (x1 as u16, y1 as u16),
            (x2 as u16, y2 as u16),
            (r1, g1, b1),
            (r2, g2, b2),
            weight,
            self.proximity_importance,
        )
    }

    fn neg(&self) -> Self {
        todo!()
    }
}

pub enum ProgressMsg {
    Progress(f32),
    UpdatePreview {
        width: u32,
        height: u32,
        data: Vec<u8>,
    },
    Done(Preset),
    Error(String),
    Cancelled,
}

type FxIndexSet<K> = indexmap::IndexSet<K, std::hash::BuildHasherDefault<AHasher>>;

fn make_new_img(source_pixels: &[(u8, u8, u8)], assignments: &[usize], sidelen: u32) -> Vec<u8> {
    let mut img = vec![0; (sidelen * sidelen * 3) as usize];
    for (target_idx, source_idx) in assignments.iter().enumerate() {
        let (r, g, b) = source_pixels[*source_idx];
        let base = target_idx * 3;
        img[base] = r;
        img[base + 1] = g;
        img[base + 2] = b;
    }
    img
}

fn done_preset(
    input: &JobInput,
    source_pixels: &[(u8, u8, u8)],
    assignments: Vec<usize>,
) -> Preset {
    Preset {
        inner: UnprocessedPreset {
            width: input.sidelen,
            height: input.sidelen,
            source_img: source_pixels
                .iter()
                .flat_map(|(r, g, b)| [*r, *g, *b])
                .collect(),
        },
        assignments,
    }
}

/// Crops both images to the working grid and runs the selected algorithm.
pub fn process(
    input: &JobInput,
    tx: &mut impl ProgressSink,
    cancel: &AtomicBool,
) -> Result<(), Box<dyn Error>> {
    if cancel.load(Ordering::Relaxed) {
        tx.send(ProgressMsg::Cancelled);
        return Ok(());
    }
    let source_img = input.source_crop.apply(&input.background, input.sidelen);
    let target_img = input.target_crop.apply(&input.reference, input.sidelen);

    let source_pixels: Vec<(u8, u8, u8)> =
        source_img.pixels().map(|p| (p[0], p[1], p[2])).collect();
    let target_pixels: Vec<(u8, u8, u8)> =
        target_img.pixels().map(|p| (p[0], p[1], p[2])).collect();
    let expected = (input.sidelen * input.sidelen) as usize;
    assert_eq!(source_pixels.len(), expected);
    assert_eq!(target_pixels.len(), expected);

    // Importance of each target cell. With "focus on the subject" enabled a
    // neural network finds the main person/object on the reference, and only
    // those cells get a non-zero weight; the reference background has weight 0
    // and therefore is not recreated in the result.
    let weights: Vec<u8> = if input.focus_subject {
        crate::app::subject::weights_for_job(
            input.reference_id,
            input.reference_transform,
            &input.reference,
            input.target_crop,
            input.sidelen,
        )
    } else {
        vec![255u8; expected]
    };

    match input.algorithm {
        Algorithm::Genetic => {
            process_genetic(&source_pixels, &target_pixels, &weights, input, tx, cancel)
        }
        Algorithm::Optimal => {
            process_optimal(&source_pixels, &target_pixels, &weights, input, tx, cancel)
        }
    }
}

/// Optimal assignment (Hungarian / Kuhn-Munkres), inlined so that it can
/// report progress and be cancelled. Very slow for big grids.
fn process_optimal(
    source_pixels: &[(u8, u8, u8)],
    target_pixels: &[(u8, u8, u8)],
    weights: &[u8],
    input: &JobInput,
    tx: &mut impl ProgressSink,
    cancel: &AtomicBool,
) -> Result<(), Box<dyn Error>> {
    let sidelen = input.sidelen;
    let weights = ImgDiffWeights {
        source: source_pixels,
        target: target_pixels,
        weights,
        sidelen: sidelen as usize,
        proximity_importance: input.proximity_importance,
    };

    let (_total_diff, assignments) = {
        // We call x the rows and y the columns. (nx, ny) is the size of the matrix.
        let nx = weights.rows();
        let ny = weights.columns();
        assert!(
            nx <= ny,
            "number of rows must not be larger than number of columns"
        );
        // xy represents matching for x, yz matching for y
        let mut xy: Vec<Option<usize>> = vec![None; nx];
        let mut yx: Vec<Option<usize>> = vec![None; ny];
        // lx is the labelling for x nodes, ly the labelling for y nodes.
        let mut lx: Vec<i64> = (0..nx)
            .map(|row| (0..ny).map(|col| weights.at(row, col)).max().unwrap())
            .collect::<Vec<_>>();
        let mut ly: Vec<i64> = vec![0; ny];
        let mut s = FxIndexSet::<usize>::default();
        let mut alternating = Vec::with_capacity(ny);
        let mut slack = vec![0; ny];
        let mut slackx = Vec::with_capacity(ny);
        for root in 0..nx {
            alternating.clear();
            alternating.resize(ny, None);
            let mut y = {
                s.clear();
                s.insert(root);
                for y in 0..ny {
                    slack[y] = lx[root] + ly[y] - weights.at(root, y);
                }
                slackx.clear();
                slackx.resize(ny, root);
                Some(loop {
                    let mut delta = pathfinding::num_traits::Bounded::max_value();
                    let mut x = 0;
                    let mut y = 0;
                    for yy in 0..ny {
                        if alternating[yy].is_none() && slack[yy] < delta {
                            delta = slack[yy];
                            x = slackx[yy];
                            y = yy;
                        }
                    }
                    if delta > 0 {
                        for &x in &s {
                            lx[x] -= delta;
                        }
                        for y in 0..ny {
                            if alternating[y].is_some() {
                                ly[y] += delta;
                            } else {
                                slack[y] -= delta;
                            }
                        }
                    }
                    alternating[y] = Some(x);
                    if yx[y].is_none() {
                        break y;
                    }
                    let x = yx[y].unwrap();
                    s.insert(x);
                    for y in 0..ny {
                        if alternating[y].is_none() {
                            let alternate_slack = lx[x] + ly[y] - weights.at(x, y);
                            if slack[y] > alternate_slack {
                                slack[y] = alternate_slack;
                                slackx[y] = x;
                            }
                        }
                    }
                })
            };
            while y.is_some() {
                let x = alternating[y.unwrap()].unwrap();
                let prec = xy[x];
                yx[y.unwrap()] = Some(x);
                xy[x] = y;
                y = prec;
            }
            if cancel.load(Ordering::Relaxed) {
                tx.send(ProgressMsg::Cancelled);
                return Ok(());
            }
            if root % 25 == 0 {
                tx.send(ProgressMsg::Progress(root as f32 / nx as f32));
                let data = make_new_img(
                    source_pixels,
                    &xy.clone()
                        .into_iter()
                        .map(|a| a.unwrap_or(0))
                        .collect::<Vec<_>>(),
                    sidelen,
                );
                tx.send(ProgressMsg::UpdatePreview {
                    width: sidelen,
                    height: sidelen,
                    data,
                });
            }
        }
        (
            lx.into_iter().sum::<i64>() + ly.into_iter().sum::<i64>(),
            xy.into_iter().map(Option::unwrap).collect::<Vec<_>>(),
        )
    };

    tx.send(ProgressMsg::Done(done_preset(
        input,
        source_pixels,
        assignments,
    )));
    Ok(())
}

/// Fast heuristic search: guided swaps + local refinement (see `optimize.rs`).
fn process_genetic(
    source_pixels: &[(u8, u8, u8)],
    target_pixels: &[(u8, u8, u8)],
    weights: &[u8],
    input: &JobInput,
    tx: &mut impl ProgressSink,
    cancel: &AtomicBool,
) -> Result<(), Box<dyn Error>> {
    if let Some(assignments) = optimize::optimize(
        source_pixels,
        target_pixels,
        weights,
        input.sidelen,
        input.proximity_importance,
        input.variant,
        tx,
        cancel,
    ) {
        tx.send(ProgressMsg::Done(done_preset(
            input,
            source_pixels,
            assignments,
        )));
    }
    Ok(())
}
