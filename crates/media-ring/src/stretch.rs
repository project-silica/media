use crate::OUTPUT_SAMPLE_RATE_HZ;

const PER_MS: usize = OUTPUT_SAMPLE_RATE_HZ as usize / 1000;
const PIECE: usize = 40 * PER_MS;
const FADE: usize = 8 * PER_MS;
const SEARCH: usize = 14 * PER_MS;

#[derive(Clone, Debug, Default)]
pub struct TimeStretch {
    input: Vec<i16>,
    tail: Vec<i16>,
    next: f64,
}

impl TimeStretch {
    pub fn held_frames(&self) -> usize {
        self.input.len() / 2
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn process(&mut self, input: &[i16], rate: f64, out: &mut Vec<i16>) {
        if rate == 1.0 {
            self.input.extend_from_slice(input);
            self.fade_into(0);
            out.append(&mut self.input);
            self.next = 0.0;
            return;
        }
        self.input.extend_from_slice(input);
        while self.input.len() / 2 >= self.next as usize + SEARCH + PIECE {
            let used = self.next as usize;
            let at = used + self.best_offset(used);
            self.fade_into(at);
            out.extend_from_slice(&self.input[at * 2..(at + PIECE - FADE) * 2]);
            self.tail.clear();
            self.tail
                .extend_from_slice(&self.input[(at + PIECE - FADE) * 2..(at + PIECE) * 2]);
            self.next += (PIECE - FADE) as f64 * rate;
        }
        let used = (self.next as usize).min(self.input.len() / 2);
        self.input.drain(..used * 2);
        self.next -= used as f64;
    }

    fn best_offset(&self, used: usize) -> usize {
        if self.tail.is_empty() {
            return 0;
        }
        let mono = |s: &[i16], at: usize| f32::from(s[at * 2]) + f32::from(s[at * 2 + 1]);
        let likeness = |offset: usize, stride: usize| {
            let (mut product, mut energy) = (0f32, 1f32);
            for i in (0..FADE).step_by(stride) {
                let x = mono(&self.input, used + offset + i);
                product += x * mono(&self.tail, i);
                energy += x * x;
            }
            product / energy.sqrt()
        };
        let best = |offsets: &mut dyn Iterator<Item = usize>, stride| {
            let mut best = (f32::MIN, 0);
            for offset in offsets {
                let like = likeness(offset, stride);
                if like > best.0 {
                    best = (like, offset);
                }
            }
            best.1
        };
        let near = best(&mut (0..=SEARCH).step_by(4), 4);
        best(&mut (near.saturating_sub(3)..=(near + 3).min(SEARCH)), 1)
    }

    fn fade_into(&mut self, at: usize) {
        let frames = self.tail.len().min(self.input.len() - at * 2) / 2;
        for i in 0..frames * 2 {
            let new = (i / 2) as f32 / frames as f32;
            let to = &mut self.input[at * 2 + i];
            *to = (f32::from(*to) * new + f32::from(self.tail[i]) * (1.0 - new)) as i16;
        }
        self.tail.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_changes_and_pitch_does_not() {
        let hz = 440.0;
        let tone: Vec<i16> = (0..96_000)
            .flat_map(|i| {
                let x = (i as f64 * hz * std::f64::consts::TAU / 48_000.0).sin();
                [(x * 12_000.0) as i16; 2]
            })
            .collect();
        for rate in [0.5, 0.75, 1.0, 1.25, 2.0, 4.0] {
            let mut stretch = TimeStretch::default();
            let mut out = Vec::new();
            for piece in tone.chunks(1024 * 2) {
                stretch.process(piece, rate, &mut out);
            }
            let frames = out.len() / 2;
            let due = (96_000 - stretch.held_frames()) as f64 / rate;
            assert!((frames as f64 - due).abs() < 2_500.0, "{rate}: {frames}");
            let left: Vec<i16> = out.iter().step_by(2).copied().collect();
            let waves = left.windows(2).filter(|w| w[0] < 0 && w[1] >= 0).count();
            let heard = waves as f64 * 48_000.0 / frames as f64;
            assert!((heard - hz).abs() < 6.0, "{rate}: {heard} Hz");
            let jump = left
                .windows(2)
                .map(|w| (i32::from(w[0]) - i32::from(w[1])).abs())
                .max();
            assert!(jump < Some(1_100), "{rate}: {jump:?}");
        }
    }
}
