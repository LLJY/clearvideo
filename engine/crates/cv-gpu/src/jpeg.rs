//! Baseline JPEG marker parsing: everything the VA-API decoder needs from one MJPEG frame. `parse` and
//! `split_mjpeg` share one bounds-checked marker walker.

use anyhow::{Context, Result, bail, ensure};

#[derive(Clone, Copy, Default, Debug)]
pub struct Component {
    pub id: u8,
    pub h: u8,
    pub v: u8,
    /// Quantization table selector.
    pub tq: u8,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct ScanComponent {
    pub id: u8,
    pub td: u8,
    pub ta: u8,
}

#[derive(Clone, Copy)]
pub struct HuffTable {
    pub counts: [u8; 16],
    pub values: [u8; 162],
}

/// One parsed frame. Only 3-component baseline JPEG with a single interleaved scan is accepted, so the component
/// lists are fixed-size; every table the scan and the components select is present.
pub struct Jpeg<'a> {
    pub width: u16,
    pub height: u16,
    pub components: [Component; 3],
    /// 8-bit tables in file (zig-zag) order, by table id.
    pub quant: [Option<[u8; 64]>; 4],
    pub dc: [Option<HuffTable>; 2],
    pub ac: [Option<HuffTable>; 2],
    pub restart_interval: u16,
    /// The scan's components, in frame order.
    pub scan: [ScanComponent; 3],
    /// Entropy-coded data of the (single) scan, restart markers included, up to the EOI (fill bytes excluded).
    pub data: &'a [u8],
}

impl Jpeg<'_> {
    /// MCUs per row and column.
    pub fn mcu_grid(&self) -> (u32, u32) {
        let hmax = self.components.iter().map(|c| c.h).max().unwrap_or(1).max(1) as u32;
        let vmax = self.components.iter().map(|c| c.v).max().unwrap_or(1).max(1) as u32;
        ((self.width as u32).div_ceil(8 * hmax), (self.height as u32).div_ceil(8 * vmax))
    }

    /// Y 2x1, Cb 1x1, Cr 1x1: what `yuvj422p` MJPEG from the camera is.
    pub fn is_422(&self) -> bool {
        let [y, cb, cr] = self.components;
        (y.h, y.v) == (2, 1) && (cb.h, cb.v) == (1, 1) && (cr.h, cr.v) == (1, 1)
    }
}

/// Walks the marker segments of one JPEG from its SOI up to the SOS, then finds the EOI after the scan.
struct Markers<'a> {
    d: &'a [u8],
    i: usize,
}

impl<'a> Markers<'a> {
    fn new(d: &'a [u8]) -> Result<Markers<'a>> {
        ensure!(d.len() >= 2 && d[0] == 0xFF && d[1] == 0xD8, "not a JPEG (no SOI)");
        Ok(Markers { d, i: 2 })
    }

    /// The next header segment as (marker, payload without the length field). Skips 0xFF fill bytes.
    fn next(&mut self) -> Result<(u8, &'a [u8])> {
        let (d, mut i) = (self.d, self.i);
        ensure!(i < d.len(), "JPEG ends before SOS");
        ensure!(d[i] == 0xFF, "expected a marker at byte {i}, found {:#04x}", d[i]);
        while i < d.len() && d[i] == 0xFF {
            i += 1;
        }
        ensure!(i < d.len(), "JPEG ends in a marker");
        let m = d[i];
        i += 1;
        ensure!(!matches!(m, 0x00 | 0x01 | 0xD0..=0xD9), "unexpected marker {m:#04x} before SOS");
        ensure!(i + 2 <= d.len(), "JPEG ends in the length of marker {m:#04x}");
        let len = u16::from_be_bytes([d[i], d[i + 1]]) as usize;
        ensure!(len >= 2 && i + len <= d.len(), "marker {m:#04x} segment of {len} bytes overruns the JPEG");
        let seg = &d[i + 2..i + len];
        // The scan data starts right after the SOS header, so its length must be exact (6 + 2 * components).
        ensure!(
            m != 0xDA || seg.first().is_some_and(|&n| len == 6 + 2 * n as usize),
            "SOS segment length {len} does not match its component count"
        );
        self.i = i + len;
        Ok((m, seg))
    }

    /// Once `next` returned the SOS: the entropy-coded data (without fill bytes before the EOI) and the offset
    /// just past the EOI.
    fn scan_to_eoi(&self) -> Result<(&'a [u8], usize)> {
        let (d, start) = (self.d, self.i);
        let mut i = start;
        loop {
            i += d[i..].iter().position(|&b| b == 0xFF).context("no EOI after the scan")?;
            let mut k = i + 1;
            while k < d.len() && d[k] == 0xFF {
                k += 1;
            }
            ensure!(k < d.len(), "no EOI after the scan");
            match d[k] {
                0xD9 => return Ok((&d[start..i], k + 1)),
                // Stuffed 0xFF byte or restart marker.
                0x00 | 0xD0..=0xD7 => i = k + 1,
                m => bail!("unexpected marker {m:#04x} in the scan data (only a single baseline scan is supported)"),
            }
        }
    }
}

pub fn parse(d: &[u8]) -> Result<Jpeg<'_>> {
    let mut w = Markers::new(d)?;
    let mut j = Jpeg {
        width: 0,
        height: 0,
        components: [Component::default(); 3],
        quant: [None; 4],
        dc: [None; 2],
        ac: [None; 2],
        restart_interval: 0,
        scan: [ScanComponent::default(); 3],
        data: &[],
    };
    let mut have_sof = false;
    loop {
        let (m, seg) = w.next()?;
        match m {
            0xC0 => {
                ensure!(seg.len() >= 6, "short SOF0");
                ensure!(seg[0] == 8, "only 8-bit JPEG is supported");
                j.height = u16::from_be_bytes([seg[1], seg[2]]);
                j.width = u16::from_be_bytes([seg[3], seg[4]]);
                ensure!(j.width > 0 && j.height > 0, "SOF0 has an empty {}x{} frame", j.width, j.height);
                let n = seg[5] as usize;
                ensure!(n == 3, "expected 3 components, SOF0 has {n}");
                ensure!(seg.len() == 6 + 3 * n, "SOF0 segment length does not match its component count");
                for (k, c) in j.components.iter_mut().enumerate() {
                    let s = &seg[6 + 3 * k..];
                    *c = Component { id: s[0], h: s[1] >> 4, v: s[1] & 15, tq: s[2] };
                }
                have_sof = true;
            }
            0xC1..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                bail!("only baseline JPEG (SOF0) is supported, found SOF {m:#04x}")
            }
            0xDB => {
                let mut s = seg;
                while !s.is_empty() {
                    let (pq, tq) = (s[0] >> 4, (s[0] & 15) as usize);
                    ensure!(pq == 0 && tq < 4 && s.len() >= 65, "unsupported DQT (16-bit, bad id or short)");
                    j.quant[tq] = Some(s[1..65].try_into().unwrap());
                    s = &s[65..];
                }
            }
            0xC4 => {
                let mut s = seg;
                while !s.is_empty() {
                    ensure!(s.len() >= 17, "short DHT");
                    let (tc, th) = (s[0] >> 4, (s[0] & 15) as usize);
                    ensure!(tc < 2 && th < 2, "DHT table {tc}/{th} is outside baseline");
                    let counts: [u8; 16] = s[1..17].try_into().unwrap();
                    let n: usize = counts.iter().map(|&c| c as usize).sum();
                    ensure!(n <= if tc == 0 { 12 } else { 162 } && s.len() >= 17 + n, "bad DHT value count {n}");
                    let mut values = [0u8; 162];
                    values[..n].copy_from_slice(&s[17..17 + n]);
                    let t = HuffTable { counts, values };
                    if tc == 0 {
                        j.dc[th] = Some(t)
                    } else {
                        j.ac[th] = Some(t)
                    }
                    s = &s[17 + n..];
                }
            }
            0xDD => {
                ensure!(seg.len() >= 2, "short DRI");
                j.restart_interval = u16::from_be_bytes([seg[0], seg[1]]);
            }
            0xDA => {
                ensure!(have_sof, "SOS before SOF0");
                // The walker checked the length against the component count.
                let n = seg[0] as usize;
                ensure!(n == 3, "only a single interleaved 3-component scan is supported");
                for (k, sc) in j.scan.iter_mut().enumerate() {
                    let (id, t) = (seg[1 + 2 * k], seg[2 + 2 * k]);
                    let (td, ta) = (t >> 4, t & 15);
                    ensure!(
                        id == j.components[k].id,
                        "scan component {k} is {id}, the frame's is {}",
                        j.components[k].id
                    );
                    ensure!(
                        j.dc.get(td as usize).is_some_and(Option::is_some),
                        "scan component {id} uses DC Huffman table {td}, which the JPEG does not define"
                    );
                    ensure!(
                        j.ac.get(ta as usize).is_some_and(Option::is_some),
                        "scan component {id} uses AC Huffman table {ta}, which the JPEG does not define"
                    );
                    *sc = ScanComponent { id, td, ta };
                }
                for c in &j.components {
                    ensure!(
                        j.quant.get(c.tq as usize).is_some_and(Option::is_some),
                        "component {} uses quantization table {}, which the JPEG does not define",
                        c.id,
                        c.tq
                    );
                }
                j.data = w.scan_to_eoi()?.0;
                return Ok(j);
            }
            _ => {}
        }
    }
}

/// Length of the JPEG at the start of `d`, through its EOI.
fn frame_len(d: &[u8]) -> Result<usize> {
    let mut w = Markers::new(d)?;
    while w.next()?.0 != 0xDA {}
    Ok(w.scan_to_eoi()?.1)
}

/// Split concatenated JPEG frames (the `.mjpeg` format: packets back to back) into one slice per frame.
pub fn split_mjpeg(data: &[u8]) -> Result<Vec<&[u8]>> {
    let mut frames = Vec::new();
    let mut at = 0;
    while at < data.len() {
        let len = frame_len(&data[at..]).with_context(|| format!("frame {} at byte {at}", frames.len()))?;
        frames.push(&data[at..at + len]);
        at += len;
    }
    Ok(frames)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const SCAN_DATA: [u8; 6] = [0x12, 0xFF, 0x00, 0x34, 0xFF, 0xD0];

    fn seg(out: &mut Vec<u8>, m: u8, payload: &[u8]) {
        out.extend([0xFF, m]);
        out.extend(((payload.len() + 2) as u16).to_be_bytes());
        out.extend(payload);
    }

    /// A 3-component 4:2:2 baseline JPEG with the Huffman tables `huff` ((class, id); one code each, whose value
    /// is `class << 4 | id`) and the scan selectors `sel` ((td, ta) per component). The scan data is not a real
    /// image: only markers are checked.
    pub(crate) fn synthetic(huff: &[(u8, u8)], sel: [(u8, u8); 3]) -> Vec<u8> {
        let mut d = vec![0xFF, 0xD8];
        let mut dqt = vec![0x00];
        dqt.extend([1u8; 64]);
        seg(&mut d, 0xDB, &dqt);
        seg(&mut d, 0xC0, &[8, 0x04, 0x38, 0x07, 0x80, 3, 1, 0x21, 0, 2, 0x11, 0, 3, 0x11, 0]);
        for &(class, id) in huff {
            let mut t = vec![class << 4 | id, 1];
            t.extend([0u8; 15]);
            t.push(class << 4 | id);
            seg(&mut d, 0xC4, &t);
        }
        let mut sos = vec![3];
        for (k, (td, ta)) in sel.iter().enumerate() {
            sos.extend([k as u8 + 1, td << 4 | ta]);
        }
        sos.extend([0, 63, 0]);
        seg(&mut d, 0xDA, &sos);
        d.extend(SCAN_DATA);
        d.extend([0xFF, 0xD9]);
        d
    }

    fn standard() -> Vec<u8> {
        synthetic(&[(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 0), (1, 1), (1, 1)])
    }

    /// Byte offset of the first `FF m` marker.
    fn marker_at(d: &[u8], m: u8) -> usize {
        d.windows(2).position(|w| w == [0xFF, m]).unwrap()
    }

    #[test]
    fn parses_and_splits_a_valid_frame() {
        let d = standard();
        let j = parse(&d).unwrap();
        assert_eq!((j.width, j.height), (1920, 1080));
        assert!(j.is_422());
        assert_eq!(j.data, &SCAN_DATA);
        let two = [d.clone(), d.clone()].concat();
        let frames = split_mjpeg(&two).unwrap();
        assert_eq!(frames, [&d[..], &d[..]]);
    }

    #[test]
    fn truncated_after_sos_is_an_error() {
        let d = standard();
        let after_sos = marker_at(&d, 0xDA) + 2 + 12;
        for cut in [after_sos, after_sos + 3, d.len() - 1] {
            assert!(parse(&d[..cut]).is_err(), "cut at {cut}");
            assert!(split_mjpeg(&d[..cut]).is_err(), "cut at {cut}");
        }
        // No prefix of a frame panics either walker.
        for cut in 0..d.len() {
            let _ = parse(&d[..cut]);
            let _ = split_mjpeg(&d[..cut]);
        }
    }

    #[test]
    fn oversized_segment_length_is_an_error() {
        for m in [0xDB, 0xC4, 0xDA] {
            let mut d = standard();
            let at = marker_at(&d, m) + 2;
            d[at..at + 2].copy_from_slice(&0xFFF0u16.to_be_bytes());
            assert!(parse(&d).is_err(), "marker {m:#x}");
            assert!(split_mjpeg(&d).is_err(), "marker {m:#x}");
        }
    }

    #[test]
    fn fill_bytes_before_markers_are_skipped() {
        let mut d = standard();
        let dht = marker_at(&d, 0xC4);
        d.splice(dht..dht, [0xFF, 0xFF]);
        let eoi = d.len() - 2;
        d.splice(eoi..eoi, [0xFF, 0xFF, 0xFF]);
        let j = parse(&d).unwrap();
        assert_eq!(j.data, &SCAN_DATA);
        assert_eq!(split_mjpeg(&d).unwrap(), [&d[..]]);
    }

    #[test]
    fn huffman_selectors_are_checked_per_class() {
        // DC table 0 and AC table 1 only: valid, since that is all the scan uses.
        let d = synthetic(&[(0, 0), (1, 1)], [(0, 1); 3]);
        let j = parse(&d).unwrap();
        assert!(j.dc[0].is_some() && j.dc[1].is_none() && j.ac[0].is_none() && j.ac[1].is_some());
        assert!(j.scan.iter().all(|s| (s.td, s.ta) == (0, 1)));
        // A selector naming a table that is missing, or outside baseline, is an error.
        for sel in [(1, 1), (0, 0), (2, 1), (0, 5)] {
            assert!(parse(&synthetic(&[(0, 0), (1, 1)], [(0, 1), sel, (0, 1)])).is_err(), "{sel:?}");
        }
    }
}
