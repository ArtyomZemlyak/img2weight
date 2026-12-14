//! Offline MNIST inference. Layout: W, b, optional readout W, b.
//! Each wasm instance owns one model, its input, logits, and intermediate maps.
mod pets;
use std::cell::RefCell;

#[derive(Default)]
struct Model {
    kind: usize,
    side: usize,
    rows: usize,
    pool: usize,
    center: f32,
    data: Vec<f32>,
    input: Vec<f32>,
    scores: [f32; 10],
    hidden: Vec<f32>,
    maps: Vec<f32>,
}
thread_local! { static NET:RefCell<Model>=RefCell::new(Model::default()); }

fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut v = [0.; 4];
    for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for j in 0..4 {
            v[j] += x[j] * y[j];
        }
    }
    let i = a.len() / 4 * 4;
    v.iter().sum::<f32>() + a[i..].iter().zip(&b[i..]).map(|(x, y)| x * y).sum::<f32>()
}
fn project(y: &mut [f32; 10], x: &[f32], p: &[f32]) {
    let (w, b) = p.split_at(x.len() * 10);
    for (c, row) in w.chunks_exact(x.len()).enumerate() {
        y[c] = b[c] + dot(x, row);
    }
}
fn shrink(src: &[f32], dst: &mut [f32], n: usize) {
    // Exact overlap areas in units of 1/n of an input pixel.
    for y in 0..n {
        for x in 0..n {
            let mut sum = 0.;
            for j in y * 28 / n..((y + 1) * 28).div_ceil(n) {
                for i in x * 28 / n..((x + 1) * 28).div_ceil(n) {
                    let w = ((x + 1) * 28).min((i + 1) * n) - (x * 28).max(i * n);
                    let h = ((y + 1) * 28).min((j + 1) * n) - (y * 28).max(j * n);
                    sum += src[j * 28 + i] * (w * h) as f32;
                }
            }
            dst[y * n + x] = sum / 784.;
        }
    }
}

impl Model {
    fn new(kind: usize, side: usize, rows: usize, pool: usize, center: f32) -> Option<Self> {
        let (first, hidden, maps, head) = match kind {
            0..=3 | 10
                if matches!(side, 8 | 14 | 28)
                    && rows > 0
                    && rows <= 6000
                    && rows.is_multiple_of(10) =>
            {
                let len = if kind == 10 || (rows == 10 && side == 28 && kind == 0) {
                    784
                } else {
                    side * side - 1
                };
                (len, rows, 0, kind == 3)
            }
            4 if side == 3 && rows == 4 && matches!(pool, 2 | 4) => {
                (9, 4 * (28 / pool).pow(2), 4 * 784, true)
            }
            5..=9 if side == 28 && matches!(rows, 40 | 240) => (784, rows, rows * 25, kind == 8),
            _ => return None,
        };
        let count = (first + 1) * rows + if head { 10 * (hidden + 1) } else { 0 };
        Some(Self {
            kind,
            side,
            rows,
            pool,
            center,
            data: vec![0.; count],
            input: vec![0.; 784],
            hidden: vec![0.; hidden],
            maps: vec![0.; maps],
            scores: [0.; 10],
        })
    }

    fn forward(&mut self) {
        self.scores.fill(f32::NEG_INFINITY);
        match self.kind {
            0..=3 | 10 => self.dense(),
            4 => self.local(),
            _ => self.large(),
        }
    }
    fn dense(&mut self) {
        let n = self.side;
        let mut input = [0.; 784];
        if n == 28 {
            input.copy_from_slice(&self.input);
        } else {
            shrink(&self.input, &mut input, n);
        }
        let start = usize::from(self.kind != 10 && !(self.rows == 10 && n == 28 && self.kind == 0));
        let x = &mut input[start..n * n];
        for v in x.iter_mut() {
            *v -= self.center;
        }
        let (weights, tail) = self.data.split_at(self.rows * x.len());
        let norm = if self.kind == 2 { dot(x, x).sqrt() } else { 0. };
        for (i, w) in weights.chunks_exact(x.len()).enumerate() {
            let a = tail[i]
                + match self.kind {
                    1 => -w
                        .iter()
                        .zip(x.iter())
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum::<f32>(),
                    2 => 10. * dot(w, x) / (norm * dot(w, w).sqrt()).max(1e-12),
                    _ => dot(w, x),
                };
            self.hidden[i] = if self.kind == 3 { a.max(0.) } else { a };
            self.scores[i % 10] = self.scores[i % 10].max(a);
        }
        if self.kind == 3 {
            project(&mut self.scores, &self.hidden, &tail[self.rows..]);
        }
    }
    fn local(&mut self) {
        let s = self.pool;
        let size = 28 / s;
        self.hidden.fill(0.);
        let mut padded = [0.; 900];
        for (y, r) in self.input.chunks_exact(28).enumerate() {
            padded[(y + 1) * 30 + 1..(y + 1) * 30 + 29].copy_from_slice(r);
        }
        for k in 0..4 {
            let w = &self.data[k * 9..k * 9 + 9];
            for y in 0..28 {
                for x in 0..28 {
                    let mut a = self.data[36 + k];
                    for j in 0..3 {
                        let i = (j + y) * 30 + x;
                        for u in 0..3 {
                            a += padded[i + u] * w[j * 3 + u];
                        }
                    }
                    let v = a.max(0.);
                    self.maps[k * 784 + y * 28 + x] = v;
                    self.hidden[(k * size + y / s) * size + x / s] += v / (s * s) as f32;
                }
            }
        }
        project(&mut self.scores, &self.hidden, &self.data[40..]);
    }
    fn large(&mut self) {
        let mut pad = [-self.center; 1024];
        for (i, v) in self.input.iter().enumerate() {
            pad[(i / 28 + 2) * 32 + i % 28 + 2] += v;
        }
        let mut view = [0.; 784];
        let (weights, tail) = self.data.split_at(784 * self.rows);
        self.hidden.fill(0.);
        for shift in 0..25 {
            for row in 0..28 {
                let j = (row + shift / 5) * 32 + shift % 5;
                view[row * 28..row * 28 + 28].copy_from_slice(&pad[j..j + 28]);
            }
            for (i, w) in weights.chunks_exact(784).enumerate() {
                self.maps[i * 25 + shift] = dot(w, &view);
            }
        }
        for (i, row) in self.maps.chunks_exact_mut(25).enumerate() {
            let w = &weights[784 * i..784 * i + 784];
            let f = if self.kind == 9 {
                1. / dot(w, w).sqrt().max(1e-12)
            } else {
                1.
            };
            for a in row {
                *a = (*a * f + tail[i]).max(0.);
                self.hidden[i] = self.hidden[i].max(*a);
            }
        }
        if self.kind == 8 {
            project(&mut self.scores, &self.hidden, &tail[self.rows..]);
            return;
        }
        for c in 0..10 {
            let values = self.hidden[c..].iter().step_by(10).copied();
            self.scores[c] = match self.kind {
                6 => {
                    self.hidden
                        .chunks_exact(40)
                        .map(|g| g[c..].iter().step_by(10).copied().fold(0., f32::max))
                        .sum::<f32>()
                        / (self.rows / 40) as f32
                }
                7 => values.sum::<f32>() / (self.rows / 10) as f32,
                _ => values.fold(0., f32::max),
            };
        }
    }
}

// JS never passes pointers. Views are valid until the next init on this instance.
#[no_mangle]
pub extern "C" fn init(kind: usize, side: usize, rows: usize, pool: usize, center: f32) -> usize {
    let Some(m) = Model::new(kind, side, rows, pool, center) else {
        return 0;
    };
    let n = m.data.len();
    NET.with(|cell| *cell.borrow_mut() = m);
    n
}
#[no_mangle]
pub extern "C" fn ptr(which: u32) -> *mut f32 {
    NET.with(|cell| {
        let mut m = cell.borrow_mut();
        match which {
            0 => m.data.as_mut_ptr(),
            1 => m.input.as_mut_ptr(),
            2 => m.scores.as_mut_ptr(),
            3 => m.hidden.as_mut_ptr(),
            4 => m.maps.as_mut_ptr(),
            _ => std::ptr::null_mut(),
        }
    })
}
#[no_mangle]
pub extern "C" fn run() -> usize {
    NET.with(|cell| {
        let mut m = cell.borrow_mut();
        if m.input.is_empty() {
            return 10;
        }
        m.forward();
        (1..10).fold(0, |i, j| if m.scores[j] > m.scores[i] { j } else { i })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keeps_origin() {
        let mut m = Model::new(0, 28, 10, 0, 0.).unwrap();
        m.input[0] = 1.;
        m.data[0] = 2.;
        m.data[7840] = -1.;
        m.forward();
        assert_eq!(m.scores[0], 1.);
    }
    #[test]
    fn cnn_layout() {
        let mut m = Model::new(4, 3, 4, 4, 0.).unwrap();
        m.input[0] = 1.;
        m.data[4] = 1.;
        m.data[40] = 16.;
        m.data[2000] = -2.;
        m.forward();
        assert_eq!(m.scores[0], -1.);
    }
    #[test]
    fn area_preserved() {
        let mut out = [0.; 64];
        shrink(&[1.; 784], &mut out, 8);
        assert_eq!(out, [1.; 64]);
    }
    #[test]
    fn reject_bad_shapes() {
        assert!(Model::new(4, 3, 4, 0, 0.).is_none());
    }
}
