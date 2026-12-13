use super::*;

fn hand(kind: &str, x: f64) -> Hand {
    let mut p = [[0.0; 3]; 21];
    p[0] = [0.0, 100.0, 0.0];
    for (m, xx) in [5, 9, 13, 17].into_iter().zip([-35.0, 0.0, 30.0, 55.0]) {
        for (i, v) in [[xx, 0.0], [xx, -30.0], [xx + 5.0, -5.0], [xx + 5.0, 15.0]].into_iter().enumerate() {
            p[m + i] = [v[0], v[1], 0.0];
        }
    }
    let mut thumb = [[-60.0, 20.0], [-60.0, -20.0], [-60.0, -60.0], [-60.0, -100.0]];
    if kind == "thumbs_down" {
        for (v, y) in thumb.iter_mut().zip([10.0, 50.0, 90.0, 130.0]) {
            v[1] = y;
        }
    } else if ["peace", "pointing", "open", "fist", "heart", "horns"].contains(&kind) {
        thumb = [[-60.0, 20.0], [-70.0, 0.0], [-40.0, 5.0], [-30.0, 20.0]];
        let fingers: &[usize] = match kind {
            "peace" => &[5, 9],
            "horns" => &[5, 17],
            "pointing" => &[5],
            "open" => &[5, 9, 13, 17],
            _ => &[],
        };
        for &m in fingers {
            let xx = p[m][0];
            for (i, y) in [0.0, -50.0, -85.0, -120.0].into_iter().enumerate() {
                p[m + i] = [xx, y, 0.0];
            }
        }
    }
    if kind == "heart" {
        thumb = [[-15.0, 20.0], [0.0, 20.0], [25.0, 20.0], [65.0, 20.0]];
        for (i, v) in [[-35.0, 0.0], [5.0, -80.0], [40.0, -70.0], [65.0, -50.0]].into_iter().enumerate() {
            p[5 + i] = [v[0], v[1], 0.0];
        }
    }
    for (dst, src) in p[1..5].iter_mut().zip(thumb) {
        *dst = [src[0], src[1], 0.0];
    }
    for v in &mut p {
        v[0] += x;
        v[1] += 500.0;
    }
    Hand { points: p, presence: 1.0 }
}
fn palm(x: f64) -> Palm {
    let h = hand("thumbs_up", x);
    Palm { bbox: bounds(&h.points), keypoints: PALM_IDS.map(|i| xy(h.points[i])), score: 0.9 }
}
fn observe(tr: &mut Trigger, t: u64, h: &[Observation<'_>]) -> Option<Reaction> {
    tr.observe(t, h, &[], true, None).unwrap()
}

#[test]
fn rules_are_reflection_and_scale_invariant() {
    for (kind, g) in [("thumbs_up", Gesture::ThumbsUp), ("thumbs_down", Gesture::ThumbsDown), ("peace", Gesture::Peace)]
    {
        for scale in [0.25, 1.0, 2.0] {
            for mirror in [-1.0, 1.0] {
                let mut h = hand(kind, 500.0);
                for p in &mut h.points {
                    p[0] *= mirror;
                    for v in p {
                        *v *= scale;
                    }
                }
                assert_eq!(gesture(&h.points), Some(g));
            }
        }
    }
    for kind in ["open", "fist", "pointing", "heart"] {
        let h = hand(kind, 500.0);
        assert_eq!(gesture(&h.points), None);
        assert!(candidate(&[(1, &h)], &[]).is_none());
    }
    let mut h = hand("thumbs_up", 500.0);
    h.points[4] = [h.points[2][0] + 5.0, h.points[2][1] + 5.0, 0.0];
    assert_eq!(gesture(&h.points), None);
    for (p, x) in h.points[1..5].iter_mut().zip([400.0, 440.0, 480.0, 520.0]) {
        *p = [x, 500.0, 0.0];
    }
    assert_eq!(gesture(&h.points), None);
}
#[test]
fn two_hands_and_heart_near_misses() {
    for (kind, effect) in
        [("thumbs_up", ReactionKind::Fireworks), ("thumbs_down", ReactionKind::Rain), ("peace", ReactionKind::Confetti)]
    {
        let a = hand(kind, 500.0);
        let b = hand(kind, 900.0);
        let (key, _) = candidate(&[(2, &b), (1, &a)], &[]).unwrap();
        assert_eq!(key, HoldKey { kind: effect, ids: [1, 2], count: 2 });
    }
    let mut a = hand("heart", 500.0);
    let mut b = a;
    for p in &mut b.points {
        p[0] = 1130.0 - p[0];
    }
    assert!(heart(&a.points, &b.points));
    assert_eq!(candidate(&[(1, &a), (2, &b)], &[]).unwrap().0.kind, ReactionKind::Hearts);
    a.points[1] = [a.points[2][0], a.points[2][1] + 40.0, 0.0];
    assert!(heart(&a.points, &b.points));
    a.points[4] = [a.points[2][0] + 1.0, a.points[2][1] + 1.0, 0.0];
    assert!(!heart(&a.points, &b.points));
    a = hand("heart", 500.0);
    for hand in [&mut a, &mut b] {
        for (i, m) in [9, 13, 17].into_iter().enumerate() {
            for j in 1..=3 {
                hand.points[m + j] = hand.points[5 + j];
                hand.points[m + j][1] -= 12.0 * (i + 1) as f64;
            }
        }
    }
    a.points[6][1] = a.points[8][1] - 6.0;
    for p in &mut b.points {
        p[0] += 40.0;
    }
    assert!(heart(&a.points, &b.points));
    for p in &mut b.points {
        p[0] += 10.0;
    }
    assert!(!heart(&a.points, &b.points));
    assert!(candidate(&[(1, &a)], &[]).is_none());
    assert!(!heart(&hand("thumbs_up", 500.0).points, &hand("thumbs_up", 900.0).points));
}
#[test]
fn lasers_require_both_horns_and_allow_hands_beside_the_face() {
    let a = hand("horns", 500.0);
    let b = hand("horns", 900.0);
    let pair = [(1, &a), (2, &b)];
    let faces = [[600.0, 400.0, 200.0, 200.0]];
    assert!(candidate(&pair[..1], &[]).is_none());
    assert_eq!(candidate(&pair, &faces).unwrap().0.kind, ReactionKind::Lasers);
    let c = palm_center(&a);
    assert!(candidate(&pair, &[[c[0] - 1.0, c[1] - 1.0, 2.0, 2.0]]).is_none());
    for rate in [5, 10, 15] {
        let mut trigger = Trigger::new(rate).unwrap();
        let events: Vec<_> = (0..=u64::from(rate))
            .filter_map(|i| trigger.observe(i * 1_000_000_000 / u64::from(rate), &pair, &faces, true, None).unwrap())
            .collect();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].kind, ReactionKind::Lasers);
    }
}

#[test]
fn relaxed_finger_bends_and_thumb_position() {
    for (kind, expected, extended, folded) in
        [("peace", Gesture::Peace, [5, 9], [13, 17]), ("horns", Gesture::Horns, [5, 17], [9, 13])]
    {
        for mirror in [-1.0, 1.0] {
            let mut p = hand(kind, 500.0).points;
            for (fingers, joints) in [
                (extended, [[0.0, -35.0], [25.0, -58.0], [40.0, -74.0]]),
                (folded, [[0.0, -38.0], [16.0, -70.0], [34.0, -58.0]]),
            ] {
                for m in fingers {
                    let [x, y, _] = p[m];
                    for (j, [dx, dy]) in joints.into_iter().enumerate() {
                        p[m + j + 1] = [x + dx, y + dy, 0.0];
                    }
                }
            }
            p[1..5].copy_from_slice(&hand("thumbs_up", 500.0).points[1..5]);
            for point in &mut p {
                point[0] *= mirror;
            }
            assert_eq!(gesture(&p), Some(expected));
        }
    }
}

#[test]
fn tilted_thumb_with_a_bent_base() {
    for (kind, expected) in [("thumbs_up", Gesture::ThumbsUp), ("thumbs_down", Gesture::ThumbsDown)] {
        for mirror in [-1.0, 1.0] {
            let mut p = hand(kind, 500.0).points;
            for (dst, [x, y]) in p[1..5].iter_mut().zip([[-80.0, 55.0], [-60.0, 50.0], [-50.0, 75.0], [-25.0, 100.0]]) {
                *dst = [(x + 500.0) * mirror, if kind == "thumbs_up" { 600.0 - y } else { y + 500.0 }, 0.0];
            }
            for point in &mut p[5..] {
                point[0] *= mirror;
            }
            p[0][0] *= mirror;
            assert_eq!(gesture(&p), Some(expected));
        }
    }
}

#[test]
fn hold_and_cooldown_at_each_rate() {
    for rate in [5, 10, 15] {
        for count in [1, 2] {
            let mut tr = Trigger::new(rate).unwrap();
            let a = hand("thumbs_up", 500.0);
            let b = hand("thumbs_up", 900.0);
            let hands = [(1, &a), (2, &b)];
            let events: Vec<_> = (0..rate * 5)
                .filter_map(|i| {
                    observe(&mut tr, (f64::from(i) * 1e9 / f64::from(rate)).round() as u64, &hands[..count])
                })
                .collect();
            assert_eq!(events.len(), 2);
            assert_eq!(events[0].kind, if count == 1 { ReactionKind::ThumbsUp } else { ReactionKind::Fireworks });
            assert!(events[0].t >= HOLD_NS && events[0].t < HOLD_NS + 1_000_000_000_u64.div_ceil(u64::from(rate)));
            assert!(events[1].t >= events[0].t + COOLDOWN_NS + HOLD_NS);
        }
    }
}
#[test]
fn hold_clears_on_outage_rate_gap_identity_and_gesture() {
    for rate in [5, 10, 15] {
        for mode in 0..5 {
            let mut tr = Trigger::new(rate).unwrap();
            let a = hand("thumbs_up", 500.0);
            let neutral = hand("fist", 500.0);
            let hands = [(1, &a)];
            let dt = 1_000_000_000_u64.div_ceil(u64::from(rate));
            let n = (0.4 * f64::from(rate)).ceil() as u64;
            for i in 0..n {
                assert!(observe(&mut tr, i * dt, &hands).is_none());
            }
            let mut t = n * dt;
            let event = match mode {
                0 => tr.observe(t, &hands, &[], false, None).unwrap(),
                1 => tr.observe(t, &hands, &[], true, Some(if rate == 5 { 10 } else { 5 })).unwrap(),
                2 => {
                    t += 2 * dt;
                    observe(&mut tr, t, &hands)
                }
                3 => observe(&mut tr, t, &[(2, &a)]),
                _ => observe(&mut tr, t, &[(1, &neutral)]),
            };
            assert!(event.is_none());
            assert!(observe(&mut tr, t + dt, &hands).is_none());
        }
    }
}
#[test]
fn one_bad_participant_pauses_both_adjacent_intervals() {
    for rate in [5, 10, 15] {
        for count in [1, 2] {
            for mode in 0..4 {
                let mut tr = Trigger::new(rate).unwrap();
                let a = hand("thumbs_up", 500.0);
                let b = hand("thumbs_up", 1000.0);
                let mut invalid = a;
                if mode == 3 {
                    invalid.points[9] = invalid.points[0];
                } else {
                    invalid.presence = 0.1;
                }
                let hands = [(1, &a), (2, &b)];
                let hands = &hands[..count];
                let bad = [(1, &invalid), (2, &b)];
                let t = |i: u64| i * 1_000_000_000 / u64::from(rate);
                assert!(observe(&mut tr, t(0), hands).is_none());
                assert!(observe(&mut tr, t(1), hands).is_none());
                let before = tr.elapsed;
                let c = palm_center(&a);
                let faces = [[c[0] - 1.0, c[1] - 1.0, 2.0, 2.0]];
                assert!(
                    tr.observe(
                        t(2),
                        if mode == 0 {
                            &hands[1..]
                        } else if mode == 2 {
                            hands
                        } else {
                            &bad[..count]
                        },
                        if mode == 2 { &faces } else { &[] },
                        true,
                        None
                    )
                    .unwrap()
                    .is_none()
                );
                assert_eq!((tr.elapsed, tr.misses), (before, 1));
                assert!(observe(&mut tr, t(3), hands).is_none());
                assert_eq!(tr.elapsed, before);
                let event = (4..u64::from(rate) * 2).find_map(|i| observe(&mut tr, t(i), hands)).unwrap();
                assert_eq!(event.kind, if count == 1 { ReactionKind::ThumbsUp } else { ReactionKind::Fireworks });
                assert!(event.t >= HOLD_NS + 2 * (1_000_000_000 / u64::from(rate)));
            }
        }
    }
}
#[test]
fn two_bad_samples_clear_and_nonparticipants_do_not() {
    for rate in [5, 10, 15] {
        let mut tr = Trigger::new(rate).unwrap();
        let h = hand("thumbs_up", 500.0);
        let dt = 1_000_000_000_u64.div_ceil(u64::from(rate));
        observe(&mut tr, 0, &[(1, &h)]);
        observe(&mut tr, dt, &[(1, &h)]);
        observe(&mut tr, 2 * dt, &[]);
        assert!(tr.pending.is_some());
        observe(&mut tr, 3 * dt, &[]);
        assert!(tr.pending.is_none());
        assert_eq!(tr.elapsed, 0);
        assert!(observe(&mut tr, 4 * dt, &[(1, &h)]).is_none());
        assert_eq!(tr.elapsed, 0);
    }
    let mut tr = Tracker::new(10).unwrap();
    tr.plan(0, None).unwrap();
    tr.update(0, &[palm(500.0), palm(1000.0)], &[], &[], false).unwrap();
    let a = hand("thumbs_up", 500.0);
    let mut b = hand("thumbs_up", 1000.0);
    b.presence = 0.01;
    let mut events = vec![];
    for i in 1..8 {
        let t = i * 100_000_000;
        tr.plan(t, None).unwrap();
        if let Some(e) = tr.update(t, &[], &[(1, &a), (2, &b)], &[], false).unwrap() {
            events.push(e);
        }
    }
    assert_eq!(events.len(), 1);
    assert_eq!((events[0].kind, events[0].t), (ReactionKind::ThumbsUp, 600_000_000));
}
#[test]
fn heart_hold_pauses_only_while_survivors_still_form_lobes() {
    let a = hand("heart", 500.0);
    let mut b = a;
    for p in &mut b.points {
        p[0] = 1130.0 - p[0];
    }
    let mut tr = Trigger::new(10).unwrap();
    let hands = [(1, &a), (2, &b)];
    observe(&mut tr, 0, &hands);
    observe(&mut tr, 100_000_000, &hands);
    observe(&mut tr, 200_000_000, &hands[..1]);
    assert_eq!((tr.elapsed, tr.misses), (100_000_000, 1));
    observe(&mut tr, 300_000_000, &hands);
    assert_eq!(tr.elapsed, 100_000_000);
    let neutral = hand("fist", 500.0);
    observe(&mut tr, 400_000_000, &[(1, &neutral)]);
    assert!(tr.pending.is_none());
}
#[test]
fn rate_change_keeps_cooldown_and_expiry_is_strict() {
    let a = hand("thumbs_up", 500.0);
    let mut tr = Trigger::new(10).unwrap();
    for i in 0..5 {
        assert!(observe(&mut tr, i * 100_000_000, &[(1, &a)]).is_none());
    }
    assert!(observe(&mut tr, 500_000_000, &[(1, &a)]).is_some());
    let cooldown = tr.cooldown_until;
    assert!(tr.observe(600_000_000, &[(1, &a)], &[], true, Some(15)).unwrap().is_none());
    assert_eq!(tr.cooldown_until, cooldown);
    assert!(tr.pending.is_none());
    let mut tracker = Tracker::new(10).unwrap();
    tracker.plan(0, None).unwrap();
    tracker.update(0, &[palm(500.0)], &[], &[], false).unwrap();
    tracker.plan(EXPIRY_NS, None).unwrap();
    assert_eq!(tracker.tracks().len(), 1);
    tracker.plan(EXPIRY_NS + 1, None).unwrap();
    assert!(tracker.tracks().is_empty());
}
#[test]
fn face_suppression_checks_each_palm_and_keeps_id_precedence() {
    let a = hand("thumbs_up", 500.0);
    let b = hand("thumbs_up", 900.0);
    let hands = [(1, &a), (2, &b)];
    assert_eq!(candidate(&hands, &[]).unwrap().0.kind, ReactionKind::Fireworks);
    assert_eq!(candidate(&hands[..1], &[[440.0, 400.0, 1.0, 1.0]]).unwrap().0.ids, [1, 0]);
    let ac = palm_center(&a);
    let bc = palm_center(&b);
    let single = [[ac[0] - 1.0, ac[1] - 1.0, 2.0, 2.0]];
    assert!(candidate(&hands[..1], &single).is_none());
    assert_eq!(candidate(&hands, &single).unwrap().0.ids, [2, 0]);
    let mid = [(ac[0] + bc[0]) / 2.0, (ac[1] + bc[1]) / 2.0];
    let faces = [[mid[0] - 1.0, mid[1] - 1.0, 2.0, 2.0]];
    assert_eq!(candidate(&hands, &faces).unwrap().0.kind, ReactionKind::Fireworks);
    assert!(face_contains(ac, &[[ac[0], ac[1], 1.0, 1.0]]));
    assert!(!face_contains([ac[0] + 1.0, ac[1]], &[[ac[0], ac[1], 1.0, 1.0]]));
    let peace = hand("peace", 900.0);
    assert_eq!(candidate(&[(2, &peace), (1, &a)], &[]).unwrap().0.ids, [1, 0]);
    let mut tr = Trigger::new(10).unwrap();
    let events: Vec<_> = (0..7)
        .filter_map(|i| tr.observe(i * 100_000_000, &[(1, &a), (2, &peace)], &single, true, None).unwrap())
        .collect();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].kind, ReactionKind::Balloons);
    assert!(events[0].x > 800.0);
}

#[test]
fn pipeline_staleness_expiry_and_reacquisition() {
    let mut tr = Tracker::new(10).unwrap();
    assert_eq!(tr.plan(0, None).unwrap().unwrap().count, 0);
    tr.update(0, &[palm(500.0), palm(1000.0)], &[], &[], false).unwrap();
    let p = tr.plan(100_000_000, None).unwrap().unwrap();
    assert!(p.search);
    assert_eq!(p.crops().iter().map(|c| c.id).collect::<Vec<_>>(), [1, 2]);
    let a = hand("thumbs_up", 500.0);
    let b = hand("thumbs_up", 1000.0);
    tr.update(100_000_000, &[palm(1000.0), palm(500.0)], &[(1, &a), (2, &b)], &[], false).unwrap();
    assert_eq!(tr.tracks()[0].roi, roi_from_landmarks(&a.points));
    assert_eq!(tr.tracks()[0].id, 1);
    assert!(!tr.plan(200_000_000, None).unwrap().unwrap().search);
    tr.update(200_000_000, &[], &[], &[], false).unwrap();
    assert!(tr.plan(300_000_000, None).unwrap().unwrap().search);
    tr.update(300_000_000, &[palm(500.0), palm(1000.0)], &[], &[], false).unwrap();
    assert_eq!(tr.tracks().iter().map(|h| h.id).collect::<Vec<_>>(), [1, 2]);
    let p = tr.plan(700_000_000, None).unwrap().unwrap();
    assert!(p.search);
    assert_eq!(p.count, 0);
    assert!(tr.plan(1_000_000_000, None).unwrap().unwrap().search);
    for count in [1, 2] {
        let mut tr = Tracker::new(10).unwrap();
        tr.plan(0, None).unwrap();
        tr.update(0, &[palm(500.0), palm(1000.0)][..count], &[], &[], false).unwrap();
        tr.plan(100_000_000, None).unwrap();
        tr.update(100_000_000, &[], &[(1, &a), (2, &b)][..count], &[], false).unwrap();
        let mut tiny = a;
        tiny.points[9] = [tiny.points[0][0] + 2.0, tiny.points[0][1], 0.0];
        let fresh = palm(510.0);
        tr.plan(200_000_000, None).unwrap();
        tr.update(200_000_000, &[fresh], &[(1, &tiny), (2, &b)][..count], &[], false).unwrap();
        assert!(!tr.tracks()[0].valid);
        assert_eq!(tr.tracks()[0].presence, 0.0);
        assert_eq!(tr.tracks()[0].roi, roi_from_palm(&fresh));
        assert!(tr.plan(300_000_000, None).unwrap().unwrap().search);
    }
}
#[test]
fn outage_rate_and_monotonic_source_time() {
    let mut tr = Tracker::new(10).unwrap();
    tr.plan(0, None).unwrap();
    tr.update(0, &[palm(500.0)], &[], &[], false).unwrap();
    assert!(tr.plan(10_000_000, None).unwrap().is_none());
    assert!(tr.plan(70_000_000, Some(15)).unwrap().is_some());
    tr.update(70_000_000, &[], &[], &[], true).unwrap();
    assert!(tr.tracks().is_empty());
    assert!(tr.trigger.pending.is_none());
    assert!(tr.plan(71_000_000, None).unwrap().is_none());
    assert!(tr.plan(137_000_000, None).unwrap().is_none());
    assert!(tr.plan(570_000_000, None).unwrap().unwrap().search);
    assert!(tr.plan(1, None).is_err());
    assert!(Trigger::new(7).is_err());
    assert!(Tracker::new(0).is_err());
    let mut trigger = Trigger::new(10).unwrap();
    observe(&mut trigger, 1, &[]);
    assert!(trigger.observe(1, &[], &[], true, None).is_err());
}
#[test]
fn source_grid_never_drifts_and_empty_search_is_two_hz() {
    for rate in [5, 10, 15] {
        let mut empty = Tracker::new(rate).unwrap();
        let frames: Vec<_> = (0..300).filter(|i| empty.plan(i * 1_000_000_000 / 30, None).unwrap().is_some()).collect();
        assert_eq!(frames, (0..300).step_by(15).collect::<Vec<_>>());
        let mut tr = Tracker::new(rate).unwrap();
        let mut sampled = vec![];
        let mut searches = vec![];
        let h = hand("thumbs_up", 500.0);
        for i in 0..300 {
            let t = i * 1_000_000_000 / 30;
            if let Some(p) = tr.plan(t, None).unwrap() {
                sampled.push(i);
                if p.search {
                    searches.push(i);
                }
                let palms = [palm(500.0)];
                tr.update(t, if i == 0 { &palms } else { &[] }, &[(1, &h)], &[], false).unwrap();
            }
        }
        assert_eq!(sampled, (0..300).step_by((30 / rate) as usize).collect::<Vec<_>>());
        let mut expected = vec![0, 30 / u64::from(rate)];
        expected.extend((1..20).map(|k| (k * u64::from(rate)).div_ceil(2) * (30 / u64::from(rate))));
        assert_eq!(searches, expected);
        // Floor-rounded deadlines, source origin offset, skipped deadlines (never burst).
        let mut tr = Tracker::new(rate).unwrap();
        tr.plan(37, None).unwrap();
        tr.update(37, &[palm(500.0)], &[], &[], false).unwrap();
        let deadline = 1_000_000_000 / u64::from(rate);
        assert!(tr.plan(37 + deadline - 1, None).unwrap().is_none());
        assert!(tr.plan(37 + deadline, None).unwrap().is_some());
        assert!(tr.plan(37 + deadline + 1, None).unwrap().is_none());
    }
}
#[test]
fn roi_uses_proximal_points_and_quantized_decode() {
    let p = palm(500.0);
    let r = roi_from_palm(&p);
    assert_eq!(r.theta, 0.0);
    assert_eq!(r.size, p.bbox[2].max(p.bbox[3]) * 2.6);
    assert_eq!(r.cy, p.bbox[1]);
    let mut h = hand("peace", 500.0);
    let original = roi_from_landmarks(&h.points);
    for i in [4, 8, 12, 16, 20] {
        h.points[i][1] -= 150.0;
    }
    assert_eq!(roi_from_landmarks(&h.points), original);
    let coeff = Roi { cx: 500.0, cy: 600.0, size: 448.0, theta: 0.3 }.coeffs().unwrap();
    let raw = std::array::from_fn(|i| [112.0, 112.0, 10.0][i % 3]);
    let h = decode_landmarks(&raw, 0.9, coeff);
    assert!(
        (h.points[0][0] - 500.0).abs() < 0.002
            && (h.points[0][1] - 600.0).abs() < 0.002
            && (h.points[0][2] - 20.0).abs() < 0.001
    );
    assert_eq!(palm_coeffs(1920, 1080), [[655360, 0, 0], [0, 655360, -27525120]]);
    for bad in [f64::NAN, f64::INFINITY, 1e30] {
        assert!(Roi { cx: bad, cy: 0.0, size: 1.0, theta: 0.0 }.coeffs().is_err());
    }
    for bad in [f64::NAN, f64::INFINITY] {
        let mut invalid = h;
        invalid.points[3][2] = bad;
        assert!(!invalid.valid());
        assert!(candidate(&[(1, &invalid)], &[]).is_none());
    }
}
#[test]
fn anchor_order_threshold_and_plain_nms() {
    let mut boxes = [[0.0; 18]; 2016];
    let mut logits = [-100.0; 2016];
    for b in &mut boxes[..2] {
        b[2] = 20.0;
        b[3] = 30.0;
    }
    logits[0] = 2.0;
    logits[1] = 1.0;
    let found = decode_palms(&boxes, &logits, palm_coeffs(1920, 1080));
    assert!(found[1].is_none());
    let p = found[0].unwrap();
    assert_eq!(p.bbox[2..], [200.0, 300.0]);
    assert!((p.score - 1.0 / (1.0 + (-2.0_f64).exp())).abs() < 1e-14);
    boxes[1152] = boxes[0];
    boxes[1152][0] = 100.0;
    logits[1152] = 2.0;
    let found = decode_palms(&boxes, &logits, palm_coeffs(1920, 1080));
    assert!(found[1].is_some());
    assert!(found[0].unwrap().bbox[0] < found[1].unwrap().bbox[0]);
}

// Fixtures stay in ~/.cache. Replay EVERY source frame, not just sampled rows, to catch adaptive schedule drift.
#[test]
fn recorded_take_replays_events_decoders_and_next_roi_coefficients() {
    use serde_json::Value;
    use std::{fs, path::PathBuf};
    let root = PathBuf::from(std::env::var_os("HOME").unwrap()).join(".cache/clearvideo/golden-gestures/gestures");
    let index: Value =
        serde_json::from_slice(&fs::read(root.join("index.json")).expect("generate bench/golden.py gesture fixtures"))
            .unwrap();
    assert_eq!(index["complete"], true);
    let samples = index["samples"].as_array().unwrap();
    let mut next = 0;
    let mut events = 0;
    let mut coeff_count = 0;
    let mut coeff_differences = 0;
    let mut tr = Tracker::new(index["rate"].as_u64().unwrap() as u32).unwrap();
    let last = samples.last().unwrap()["t"].as_u64().unwrap();
    let read_f32 = |name: &str| -> Vec<f32> {
        fs::read(root.join(format!("{name}.bin")))
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    };
    for frame in 0..=last * 30 / 1_000_000_000 {
        let t = frame * 1_000_000_000 / 30;
        let p = tr.plan(t, None).unwrap();
        let due = next < samples.len() && samples[next]["t"].as_u64().unwrap() == t;
        assert_eq!(p.is_some(), due, "source frame {frame}, record {next}");
        let Some(plan) = p else {
            continue;
        };
        let record = &samples[next];
        let prefix = format!("f{next:06}");
        let mut hands = vec![];
        for h in record["hands"].as_array().unwrap() {
            hands.push((
                h["id"].as_u64().unwrap(),
                Hand {
                    points: serde_json::from_value(h["points"].clone()).unwrap(),
                    presence: h["presence"].as_f64().unwrap(),
                },
            ));
        }
        assert_eq!(plan.count, hands.len());
        for crop in plan.crops() {
            let name = format!("{prefix}.hand{}", crop.id);
            let bytes = fs::read(root.join(format!("{name}_coeffs.bin"))).unwrap();
            let want: Vec<_> = bytes.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
            // f64 trig/BLAS association can differ in the last bit; the contract allows at most one Q16 LSB.
            for (a, b) in crop.coeffs.iter().flatten().zip(want) {
                assert!((i64::from(*a) - i64::from(b)).abs() <= 1, "{name}: {a} != {b}");
                coeff_count += 1;
                coeff_differences += usize::from(*a != b);
            }
            let raw = read_f32(&format!("{name}_raw0"));
            let presence = read_f32(&format!("{name}_raw1"));
            // Decode with the SAME fixture coefficients, isolating decoder math from ROI trig.
            let coeffs: HandCoeffs = std::array::from_fn(|r| {
                std::array::from_fn(|c| {
                    i32::from_le_bytes(bytes[4 * (3 * r + c)..4 * (3 * r + c + 1)].try_into().unwrap())
                })
            });
            let decoded = decode_landmarks(raw.as_slice().try_into().unwrap(), presence[0], coeffs);
            let expected = &hands.iter().find(|(id, _)| *id == crop.id).unwrap().1;
            for (a, b) in decoded.points.iter().flatten().zip(expected.points.iter().flatten()) {
                assert!((a - b).abs() < 1e-9, "{name} landmark decode");
            }
        }
        let palms: Vec<Palm> = record["palms"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| Palm {
                bbox: serde_json::from_value(p["box"].clone()).unwrap(),
                keypoints: serde_json::from_value(p["keypoints"].clone()).unwrap(),
                score: p["score"].as_f64().unwrap(),
            })
            .collect();
        let palm_name = format!("f{next:06}/palm_coeffs");
        let search_recorded =
            index["arrays"].as_array().unwrap().iter().any(|a| a["name"].as_str() == Some(palm_name.as_str()));
        assert_eq!(plan.search, search_recorded, "{prefix} search");
        if plan.search {
            let boxes = read_f32(&format!("{prefix}.palm_boxes"));
            let logits = read_f32(&format!("{prefix}.palm_scores"));
            let boxes: &[[f32; 18]; 2016] = boxes.as_chunks::<18>().0.try_into().unwrap();
            let decoded = decode_palms(boxes, logits.as_slice().try_into().unwrap(), palm_coeffs(1920, 1080));
            assert_eq!(decoded.iter().flatten().count(), palms.len());
            for (a, b) in decoded.iter().flatten().zip(&palms) {
                for (v, w) in a
                    .bbox
                    .iter()
                    .chain(a.keypoints.iter().flatten())
                    .zip(b.bbox.iter().chain(b.keypoints.iter().flatten()))
                {
                    assert!((v - w).abs() < 1e-9, "{prefix} palm decode");
                }
            }
        }
        let obs: Vec<_> = hands.iter().map(|(id, h)| (*id, h)).collect();
        let faces: Vec<[f64; 4]> = serde_json::from_value(record["faces"].clone()).unwrap();
        let event = tr.update(t, &palms, &obs, &faces, false).unwrap();
        let want = record["events"].as_array().unwrap();
        assert_eq!(usize::from(event.is_some()), want.len(), "{prefix}");
        if let Some(e) = event {
            events += 1;
            assert_eq!(e.kind.name(), want[0]["kind"].as_str().unwrap());
            assert_eq!(e.t, want[0]["t"].as_u64().unwrap());
            assert!(
                (e.x - want[0]["x"].as_f64().unwrap()).abs() <= 1.0
                    && (e.y - want[0]["y"].as_f64().unwrap()).abs() <= 1.0
            );
        }
        next += 1;
    }
    assert_eq!(next, samples.len());
    assert_eq!(events, samples.iter().map(|s| s["events"].as_array().unwrap().len()).sum::<usize>());
    let expected_coeffs = index["arrays"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|a| a["name"].as_str().is_some_and(|n| n.contains("/hand") && n.ends_with("_coeffs")))
        .count()
        * 6;
    assert_eq!(coeff_count, expected_coeffs);
    eprintln!(
        "replayed {next} samples: {events} events, {coeff_count} coefficients ({coeff_differences} differ by one Q16 LSB)"
    );
}
