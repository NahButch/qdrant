use std::mem::{align_of, size_of};

use ahash::AHashMap;
use common::generic_consts::Random;
use common::universal_io::{BorrowedReadPipeline, UniversalRead, UserData};

use crate::Result;
use crate::tracker::{OptionalPointer, PointOffset, PointerUpdates, TrackerHeader, ValuePointer};

pub struct IterBatch<'a, U, I, S>
where
    U: UserData,
    I: Iterator<Item = (U, PointOffset)>,
    S: UniversalRead,
{
    point_offsets: I,
    storage: &'a S,
    storage_len: u64,
    pending_updates: &'a AHashMap<PointOffset, PointerUpdates>,
    pipeline: S::BorrowedReadPipeline<'a, U>,
}

impl<'a, U, I, S> IterBatch<'a, U, I, S>
where
    U: UserData,
    I: Iterator<Item = (U, PointOffset)>,
    S: UniversalRead,
{
    pub fn new(
        point_offsets: I,
        storage: &'a S,
        pending_updates: &'a AHashMap<PointOffset, PointerUpdates>,
    ) -> Result<Self> {
        let iter = Self {
            point_offsets,
            storage,
            storage_len: storage.len::<u8>()?,
            pending_updates,
            pipeline: S::BorrowedReadPipeline::new()?,
        };

        Ok(iter)
    }
}

impl<'a, U, I, S> Iterator for IterBatch<'a, U, I, S>
where
    U: UserData,
    I: Iterator<Item = (U, PointOffset)>,
    S: UniversalRead,
{
    type Item = Result<(U, IterBatchItem)>;

    fn next(&mut self) -> Option<Self::Item> {
        let header_size = size_of::<TrackerHeader>();
        let item_size = size_of::<OptionalPointer>();

        while self.pipeline.can_schedule()
            && let Some(point_offset) = self.point_offsets.next()
        {
            let (user_data, point_offset) = point_offset;

            if let Some(pending) = self.pending_updates.get(&point_offset) {
                debug_assert!(!pending.is_empty(), "pending updates must not be empty");

                let item = match pending.current {
                    Some(pointer) => IterBatchItem::Valid(pointer),
                    None => IterBatchItem::Empty,
                };

                return Some(Ok((user_data, item)));
            }

            let byte_offset = header_size + item_size * point_offset as usize;
            let end_offset = byte_offset + item_size;

            if self.storage_len < end_offset as u64 {
                let item = IterBatchItem::OutOfRange;
                return Some(Ok((user_data, item)));
            }

            let range = byte_offset as u64..end_offset as u64;
            let result = self.pipeline.schedule::<Random>(
                user_data,
                self.storage,
                range,
                align_of::<OptionalPointer>(),
            );

            if let Err(err) = result {
                return Some(Err(err.into()));
            }
        }

        let result = self.pipeline.wait_bytemuck::<OptionalPointer>();

        let pointer = match result {
            Ok(pointer) => pointer,
            Err(err) => return Some(Err(err.into())),
        };

        let Some((user_data, pointer)) = pointer else {
            return None;
        };

        let &[pointer] = pointer.as_ref() else {
            unreachable!();
        };

        let item = match pointer.to_option() {
            Some(pointer) => IterBatchItem::Valid(pointer),
            None => IterBatchItem::Empty,
        };

        Some(Ok((user_data, item)))
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum IterBatchItem {
    Valid(ValuePointer),
    Empty,
    OutOfRange,
}
