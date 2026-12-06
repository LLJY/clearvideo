//! `Svdlut` against the golden fixtures: the golden features of every sequence frame, fed in order through
//! `update(feat, 0.8)` from a fresh state, give the golden predicted tensors and folded tables.

mod common;

use common::{Take, max_abs};
use cv_npu::{FEATURES, GTAB_LEN, LTAB_LEN, Svdlut};

const TOL: f32 = 1e-5;

#[test]
fn tables_match_golden() {
    let Some(heads) = common::heads() else { return };
    let mut svdlut = Svdlut::from_bytes(&heads).unwrap();
    let mut tested = 0;
    for name in common::TAKES {
        let Some(take) = Take::open(name) else { continue };
        let n = take.frames;
        let feat = take.f32("feat", FEATURES);
        let golden_pred = [
            ("lut", take.f32("pred_lut", LTAB_LEN)),
            ("lw", take.f32("pred_lw", 9)),
            ("lb", take.f32("pred_lb", 3)),
            ("grid", take.f32("pred_grid", 6 * 3 * 17 * 17)),
            ("gw", take.f32("pred_gw", 18)),
            ("gb", take.f32("pred_gb", 6)),
        ];
        let (gtab, ltab, bias) = (take.f32("gtab", GTAB_LEN), take.f32("ltab", LTAB_LEN), take.f32("bias", 3));

        svdlut.reset();
        let mut pred_err = [0.0f32; 6];
        let mut table_err = [0.0f32; 3];
        for i in 0..n {
            svdlut.update(feat[i * FEATURES..][..FEATURES].try_into().unwrap(), 0.8);
            let p = svdlut.predicted();
            let ours: [&[f32]; 6] = [&p.lut, &p.lw, &p.lb, &p.grid, &p.gw, &p.gb];
            for ((err, (_, golden)), ours) in pred_err.iter_mut().zip(&golden_pred).zip(ours) {
                *err = err.max(max_abs(ours, &golden[i * ours.len()..][..ours.len()]));
            }
            let (g, l, b) = svdlut.tables();
            table_err[0] = table_err[0].max(max_abs(g, &gtab[i * GTAB_LEN..][..GTAB_LEN]));
            table_err[1] = table_err[1].max(max_abs(l, &ltab[i * LTAB_LEN..][..LTAB_LEN]));
            table_err[2] = table_err[2].max(max_abs(&b, &bias[i * 3..][..3]));
        }
        let pred: Vec<_> = golden_pred.iter().zip(pred_err).map(|((n, _), e)| format!("{n} {e:.2e}")).collect();
        println!(
            "{name}: {n} frames, max abs: gtab {:.2e}, ltab {:.2e}, bias {:.2e}; predicted {}",
            table_err[0],
            table_err[1],
            table_err[2],
            pred.join(", ")
        );
        assert!(table_err.iter().chain(&pred_err).all(|&e| e <= TOL), "{name}: error above {TOL:e}");
        tested += 1;
    }
    if tested == 0 {
        eprintln!("SKIP: no golden takes found");
    }
}

/// An all-NaN table must fail the comparison, not reduce to a max error of 0.
#[test]
#[should_panic(expected = "non-finite")]
fn max_abs_rejects_nan() {
    max_abs(&[f32::NAN; 4], &[0.5; 4]);
}
