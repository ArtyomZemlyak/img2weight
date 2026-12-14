//! Binary CIFAR-10 inference. One score per image, >0 means dog.
//! Buffer order: input RGB planes, parameters, pooled features, contributions.
use std::cell::RefCell;

const RGB: usize = 3 * 32 * 32;
const MAX_WEIGHTS: usize = 425;
const FEATURES: usize = RGB + MAX_WEIGHTS;
const TERMS: usize = FEATURES + 200;
thread_local! {
    static PET: RefCell<Vec<f64>> = RefCell::new(vec![0.; TERMS + 200]);
}

#[no_mangle]
pub extern "C" fn pet_buffer() -> *mut f64 {
    PET.with(|buf| buf.borrow_mut().as_mut_ptr())
}

fn predict(buf: &mut [f64], cnn: bool) -> f64 {
    let (src, rest) = buf.split_at_mut(RGB);
    let (params, rest) = rest.split_at_mut(MAX_WEIGHTS);
    let (features, terms) = rest.split_at_mut(200);
    features.fill(0.);
    let (weights, bias) = if cnn {
        let (kernels, rest) = params.split_at(216);
        let (a, v) = rest.split_at(8);
        for (f, kernel) in kernels.chunks_exact(27).enumerate() {
            for y in 0..30 {
                for x in 0..30 {
                    let mut z = a[f];
                    for (r, row) in kernel.chunks_exact(3).enumerate() {
                        let j = r / 3 * 1024 + (y + r % 3) * 32 + x;
                        z += src[j] * row[0] + src[j + 1] * row[1] + src[j + 2] * row[2];
                    }
                    features[f * 25 + y / 6 * 5 + x / 6] += z.max(0.) / 36.;
                }
            }
        }
        (&v[..200], v[200])
    } else {
        for (c, plane) in src.chunks_exact(1024).enumerate() {
            for (i, &val) in plane.iter().enumerate() {
                features[c * 64 + i / 128 * 8 + (i % 32) / 4] += val / 16.;
            }
        }
        (&params[..192], params[192])
    };
    let mut score = bias;
    for (i, &w) in weights.iter().enumerate() {
        terms[i] = features[i] * w;
        score += terms[i];
    }
    score
}

#[no_mangle]
pub extern "C" fn pet_predict(cnn: u32) -> f64 {
    PET.with(|buf| predict(&mut buf.borrow_mut(), cnn != 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rgb_pool_and_last_block() {
        let mut b = vec![0.; TERMS + 200];
        b[RGB - 1] = 0.5;
        b[RGB + 191] = 2.;
        b[RGB + 192] = -1.;
        assert_eq!(predict(&mut b, false), -0.9375);
        b[RGB..FEATURES].fill(0.);
        b[RGB + 215] = 2.;
        b[RGB + 423] = 36.;
        b[RGB + 424] = -0.5;
        assert_eq!(predict(&mut b, true), 0.5);
        b[RGB + 223] = -2.;
        assert_eq!(predict(&mut b, true), -0.5);
    }
}
