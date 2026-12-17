// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use crate::atoms::limits::*;
use crate::atoms::{Atom, AtomHeader, AtomIterator, ReadAtom, Result};

/// Sync sample atom.
#[derive(Debug)]
pub struct StssAtom {
    /// The numbers of the samples decoding can start at, in ascending order.
    samples: Vec<u32>,
}

impl StssAtom {
    /// Get the last sample that decoding can start at, at or before the sample indicated by
    /// `sample_num`. Complexity of this function is O(log N).
    pub fn sync_sample_for(&self, sample_num: u32) -> Option<u32> {
        let idx = self.samples.partition_point(|&sync| sync <= sample_num);
        idx.checked_sub(1).map(|idx| self.samples[idx])
    }
}

impl Atom for StssAtom {
    fn read<R: ReadAtom>(it: &mut AtomIterator<R>, _header: &AtomHeader) -> Result<Self> {
        let (_, _) = it.read_extended_header()?;

        let entry_count = it.read_u32()?;

        // Limit the maximum initial capacity to prevent malicious files from using all the
        // available memory.
        let mut samples = Vec::with_capacity(MAX_TABLE_INITIAL_CAPACITY.min(entry_count as usize));

        for _ in 0..entry_count {
            // Samples are numbered from 1 in the atom.
            samples.push(it.read_u32()?.saturating_sub(1));
        }

        // They should be in order already.
        samples.sort_unstable();

        Ok(StssAtom { samples })
    }
}
