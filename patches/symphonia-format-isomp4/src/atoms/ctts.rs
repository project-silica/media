// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use symphonia_core::util::bits;

use crate::atoms::limits::*;
use crate::atoms::{Atom, AtomHeader, AtomIterator, ReadAtom, Result, decode_error};

/// A run of samples with the same composition offset.
#[derive(Debug)]
struct CompositionOffsetEntry {
    /// The number of the sample after the last of the run.
    end_sample: u32,
    /// How much later than it is decoded a sample is presented.
    offset: i32,
}

/// Composition time atom.
#[derive(Debug)]
pub struct CttsAtom {
    entries: Vec<CompositionOffsetEntry>,
}

impl CttsAtom {
    /// Get how much later than it is decoded the sample indicated by `sample_num` is presented.
    /// Complexity of this function is O(log N).
    pub fn offset_for_sample(&self, sample_num: u32) -> i32 {
        let idx = self.entries.partition_point(|entry| entry.end_sample <= sample_num);
        self.entries.get(idx).map_or(0, |entry| entry.offset)
    }
}

impl Atom for CttsAtom {
    fn read<R: ReadAtom>(it: &mut AtomIterator<R>, _header: &AtomHeader) -> Result<Self> {
        let (_, _) = it.read_extended_header()?;

        let entry_count = it.read_u32()?;

        // Limit the maximum initial capacity to prevent malicious files from using all the
        // available memory.
        let mut entries = Vec::with_capacity(MAX_TABLE_INITIAL_CAPACITY.min(entry_count as usize));

        let mut end_sample: u32 = 0;

        for _ in 0..entry_count {
            let Some(end) = end_sample.checked_add(it.read_u32()?)
            else {
                return decode_error("isomp4 (ctts): sample count overflow");
            };
            end_sample = end;

            // The offset is unsigned in version 0, and signed in version 1. No offset is large
            // enough to tell them apart, but many files have negative ones in version 0.
            let offset = bits::sign_extend_leq32_to_i32(it.read_u32()?, 32);

            entries.push(CompositionOffsetEntry { end_sample, offset });
        }

        Ok(CttsAtom { entries })
    }
}
