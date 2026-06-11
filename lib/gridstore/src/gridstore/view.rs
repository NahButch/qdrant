use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::cmp;
use std::ops::ControlFlow;

use common::counter::counter_cell::CounterCell;
use common::counter::hardware_counter::HardwareCounterCell;
use common::counter::referenced_counter::HwMetricRefCounter;
use common::generic_consts::{AccessPattern, Sequential};
use common::universal_io::UniversalRead;
use lz4_flex::compress_prepend_size;

use crate::Result;
use crate::blob::Blob;
use crate::config::{Compression, StorageConfig};
use crate::error::GridstoreError;
use crate::pages::Pages;
use crate::tracker::{IterBatchItem, PointOffset, Tracker, ValuePointer, ValuePointersBatch};

#[inline]
pub(super) fn compress_lz4(value: &[u8]) -> Vec<u8> {
    compress_prepend_size(value)
}

#[inline]
pub(super) fn decompress_lz4(value: &[u8]) -> Vec<u8> {
    lz4_flex::decompress_size_prepended(value).unwrap()
}

/// A non-owning view into gridstore data.
///
/// Holds borrowed references to pages and tracker, and contains all reading logic.
/// Generic over the storage backend `S` for both pages and tracker (same as [`Pages<S>`] and
/// [`Tracker<S>`]).
///
/// Constructed from either [`super::Gridstore`] or [`super::GridstoreReader`].
pub struct GridstoreView<'a, V, S: UniversalRead> {
    pub(super) config: &'a StorageConfig,
    pub(super) tracker: &'a Tracker<S>,
    pub(super) pages: &'a Pages<S>,
    pub(super) _value_type: std::marker::PhantomData<V>,
}

impl<'a, V, S: UniversalRead> GridstoreView<'a, V, S> {
    pub(crate) fn new(
        config: &'a StorageConfig,
        tracker: &'a Tracker<S>,
        pages: &'a Pages<S>,
    ) -> Self {
        Self {
            config,
            tracker,
            pages,
            _value_type: std::marker::PhantomData,
        }
    }

    pub fn max_point_offset(&self) -> PointOffset {
        self.tracker.pointer_count()
    }

    fn get_pointer(&self, point_offset: PointOffset) -> Result<Option<ValuePointer>> {
        self.tracker.get(point_offset)
    }

    /// Return the storage size in bytes (approximate: total page capacity).
    pub fn get_storage_size_bytes(&self) -> usize {
        self.pages.num_pages() * self.config.page_size_bytes
    }

    /// Read raw value from the pages, considering that values can span more than one page.
    pub fn read_from_pages<P: AccessPattern>(
        &self,
        pointer: ValuePointer,
    ) -> Result<Cow<'_, [u8]>> {
        self.pages.read_from_pages::<P>(pointer, self.config)
    }
}

impl<'a, V: Blob, S: UniversalRead> GridstoreView<'a, V, S> {
    pub(super) fn compress(&self, value: Vec<u8>) -> Vec<u8> {
        match self.config.compression {
            Compression::None => value,
            Compression::LZ4 => compress_lz4(&value),
        }
    }

    pub(super) fn decompress<'val>(&self, value: Cow<'val, [u8]>) -> Cow<'val, [u8]> {
        match self.config.compression {
            Compression::None => value,
            Compression::LZ4 => decompress_lz4(&value).into(),
        }
    }

    /// Get the value for a given point offset.
    pub fn get_value<P: AccessPattern>(
        &self,
        point_offset: PointOffset,
        hw_counter: &HardwareCounterCell,
    ) -> Result<Option<V>> {
        let Some(pointer) = self.get_pointer(point_offset)? else {
            return Ok(None);
        };

        let raw = self.read_from_pages::<P>(pointer)?;
        hw_counter.payload_io_read_counter().incr_delta(raw.len());

        let decompressed = self.decompress(raw);
        let value = V::from_bytes(&decompressed);

        Ok(Some(value))
    }

    pub fn read_values<P, U, E>(
        &self,
        point_offsets: impl Iterator<Item = (U, PointOffset)>,
        mut callback: impl FnMut(U, PointOffset, Option<V>) -> Result<(), E>,
        hw_counter_cell: &CounterCell,
    ) -> Result<(), E>
    where
        P: AccessPattern,
        E: From<GridstoreError>,
    {
        let point_offsets = point_offsets
            .map(|(user_data, point_offset)| ((user_data, point_offset), point_offset));

        let tracker_result = RefCell::new(Ok(()));
        let mut invalid_pointers = Vec::new();

        let pointers = self
            .tracker
            .iter_batch(point_offsets)?
            .filter_map(|result| {
                let (meta, pointer) = match result {
                    Ok(pointer) => pointer,
                    Err(err) => {
                        let _ = tracker_result.replace(Err(E::from(err)));
                        return None;
                    }
                };

                let IterBatchItem::Valid(pointer) = pointer else {
                    invalid_pointers.push(meta);
                    return None;
                };

                Some((meta, pointer))
            })
            .take_while(|_| tracker_result.borrow().is_ok());

        self.pages.read_batch_from_pages::<P, _, _>(
            self.config,
            pointers,
            |(user_data, point_offset), bytes| {
                hw_counter_cell.incr_delta(bytes.len());

                let decompressed = self.decompress(bytes);
                let value = V::from_bytes(&decompressed);
                callback(user_data, point_offset, Some(value))
            },
        )?;

        for (user_data, point_offset) in invalid_pointers {
            callback(user_data, point_offset, None)?;
        }

        Ok(())
    }

    /// Iterate over all the values in the storage.
    ///
    /// Stops when any of these conditions is true:
    /// - the callback returns `Ok(false)`,
    /// - it has iterated `max_iters` times
    /// - there are no more results.
    ///
    /// ## Control Flow
    /// Returns `Ok(Continue(next_offset))` if iteration can be continued starting from `next_offset`
    ///  (i.e. `max_iters` was reached, but there are more results).
    ///
    /// Returns `Ok(Break())` when any of:
    /// - `callback` returned false
    /// - there are no more results.
    ///
    /// Returns `Err(e)` if reading from the tracker fails (no silent skip).
    pub fn iter<F, E>(
        &self,
        from_id: PointOffset,
        max_id: PointOffset,
        max_iters: usize,
        mut callback: F,
        hw_counter: HwMetricRefCounter,
    ) -> std::result::Result<ControlFlow<(), PointOffset>, E>
    where
        F: FnMut(PointOffset, V) -> std::result::Result<bool, E>,
        E: From<GridstoreError>,
    {
        let to_id = cmp::min(max_id.saturating_add(1), self.tracker.pointer_count());
        let point_offsets = (from_id..to_id).map(|point_offset| (point_offset, point_offset));

        let tracker_result = RefCell::new(Ok(()));
        let is_stopped = Cell::new(false);

        let pointers = self
            .tracker
            .iter_batch(point_offsets)?
            .filter_map(|result| {
                let (point_offset, pointer) = match result {
                    Ok(pointer) => pointer,
                    Err(err) => {
                        let _ = tracker_result.replace(Err(E::from(err)));
                        return None;
                    }
                };

                let IterBatchItem::Valid(pointer) = pointer else {
                    return None;
                };

                Some((point_offset, pointer))
            })
            .take_while(|_| tracker_result.borrow().is_ok() && !is_stopped.get())
            .take(max_iters);

        let result = self.pages.read_batch_from_pages::<Sequential, _, E>(
            self.config,
            pointers,
            |point_offset, raw| {
                hw_counter.incr_delta(raw.len());

                let decompressed = self.decompress(raw);
                let value = V::from_bytes(&decompressed);

                if !callback(point_offset, value)? {
                    is_stopped.set(true);
                }

                Ok(())
            },
        );

        tracker_result.into_inner()?;

        if is_stopped.into_inner() {
            return Ok(ControlFlow::Break(()));
        }

        result?;

        if to_id < self.tracker.pointer_count() {
            Ok(ControlFlow::Continue(to_id))
        } else {
            Ok(ControlFlow::Break(()))
        }
    }
}
