use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::AtomicBool;

use common::counter::hardware_counter::HardwareCounterCell;
use common::types::{DeferredBehavior, PointOffsetType};
use itertools::Itertools;

use crate::common::operation_error::{OperationError, OperationResult, check_process_stopped};
use crate::data_types::facets::{FacetParams, FacetValue};
use crate::id_tracker::IdTrackerRead;
use crate::index::field_index::{CardinalityEstimation, FacetIndex};
use crate::index::{BitmapFilterContext, PayloadIndexRead};
use crate::json_path::JsonPath;
use crate::payload_storage::{FilterContext, PayloadStorageRead};
use crate::segment::read_view::SegmentReadView;
use crate::segment::vector_data_read::VectorDataRead;
use crate::types::Filter;

/// Multiplier from the user-facing `limit` to the threshold above which the
/// per-segment facet read switches from a full-scan strategy
/// ([`SegmentReadView::approximate_facet_scan`]) to a sampling strategy
/// ([`SegmentReadView::sampled_approximate_facet`]).
///
/// Rationale: the full-scan path has to visit every distinct value in the
/// index, so its cost is `O(unique_values_count)`. The sampling path is
/// `O(limit * SAMPLE_OVERSAMPLE_FACTOR)` regardless of cardinality, but it
/// is only accurate when the long tail of unique values is large compared
/// to the requested top-K. The crossover is at
/// `unique_values_count ≈ limit * FACET_FULL_SCAN_FACTOR`; below that, we
/// stay on the full-scan path (we'd need to read most of the values anyway,
/// so iterating once is simpler and avoids the per-candidate post-pass).
const FACET_FULL_SCAN_FACTOR: usize = 4;

/// Estimated number of full filter-condition evaluations needed to
/// materialize a filter into a [`BitmapFilterContext`].
///
/// With primary clauses, `iter_filtered_points` walks the primary postings
/// and verifies candidates, so the work is roughly proportional to the
/// expected match count. Without them it falls back to a full scan, paying
/// one evaluation per available point.
///
/// Compare this against the number of `check` calls the caller is about to
/// make: each lazy check costs about one full evaluation, while a probe
/// against the materialized bitmap is nearly free — so materializing pays
/// off as soon as the expected checks exceed this estimate.
pub(super) fn filter_materialization_evals(
    filter_cardinality: &CardinalityEstimation,
    available_points: usize,
) -> usize {
    if filter_cardinality.primary_clauses.is_empty() {
        available_points
    } else {
        filter_cardinality.exp
    }
}

impl<'s, TIdT, TPI, TPS, TVD> SegmentReadView<'s, TIdT, TPI, TPS, TVD>
where
    TIdT: IdTrackerRead,
    TPI: PayloadIndexRead,
    TPS: PayloadStorageRead,
    TVD: VectorDataRead,
{
    /// Top-level approximate-facet entry point. Picks between the full-scan
    /// and the sampling strategy based on how many distinct values the index
    /// contains relative to the requested `limit`.
    pub fn approximate_facet(
        &self,
        request: &FacetParams,
        is_stopped: &AtomicBool,
        hw_counter: &HardwareCounterCell,
    ) -> OperationResult<HashMap<FacetValue, usize>> {
        // Shortcut if this segment has no points.
        let available_points = self.id_tracker.available_point_count();
        if available_points == 0 {
            return Ok(HashMap::new());
        }

        // Decide strategy based on index cardinality vs requested limit.
        // We don't need the index for any operation here yet, but
        // `facet_index_for` is cheap (a HashMap lookup) and we need
        // `unique_values_count()` to pick a strategy. If the index is
        // missing, defer error reporting to the scan path which already
        // produces the right error message.
        let unique_count = self
            .payload_index
            .facet_index_for(&request.key)
            .map(|fi| fi.unique_values_count());
        let use_sampling = match unique_count {
            Some(n) => n > request.limit.saturating_mul(FACET_FULL_SCAN_FACTOR),
            None => false,
        };

        if use_sampling {
            self.sampled_approximate_facet(request, is_stopped, hw_counter)
        } else {
            self.approximate_facet_scan(request, is_stopped, hw_counter)
        }
    }

    /// Full-scan approximate-facet strategy: iterate every distinct value in
    /// the index (or every filtered point, depending on filter selectivity)
    /// and aggregate counts into a hash map.
    ///
    /// Prefer [`Self::approximate_facet`] for the strategy-aware entry point;
    /// call this directly only when scanning is explicitly required.
    pub fn approximate_facet_scan(
        &self,
        request: &FacetParams,
        is_stopped: &AtomicBool,
        hw_counter: &HardwareCounterCell,
    ) -> OperationResult<HashMap<FacetValue, usize>> {
        // Shortcut if this segment has no points; prevent division by zero later.
        let available_points = self.id_tracker.available_point_count();
        if available_points == 0 {
            return Ok(HashMap::new());
        }

        let facet_index = self
            .payload_index
            .facet_index_for(&request.key)
            .ok_or_else(|| OperationError::MissingMapIndexForFacet {
                key: request.key.to_string(),
            })?;

        // We can't just select top values, because we need to aggregate across segments,
        // which we can't assume to select the same best top.
        //
        // We need all values to be able to aggregate correctly across segments.
        let mut hits = HashMap::new();

        if let Some(filter) = &request.filter {
            let filter_cardinality = self
                .payload_index
                .estimate_cardinality(filter, hw_counter)?;

            let percentage_filtered = filter_cardinality.exp as f64 / available_points as f64;

            // TODO(facets): define a better estimate for this decision, the question is:
            // What is more expensive, to hash the same value excessively or to check with filter
            // too many times?
            //
            // For now this is defined from some rudimentary benchmarking two scenarios:
            // - a collection with few keys
            // - a collection with almost a unique key per point
            let use_iterative_approach = percentage_filtered < 0.3;

            if use_iterative_approach {
                // Go over the filtered points and aggregate the values (read from other indexes).
                let points = self
                    .payload_index
                    .iter_filtered_points(
                        filter,
                        &filter_cardinality,
                        hw_counter,
                        is_stopped,
                        DeferredBehavior::VisibleOnly,
                    )?
                    .filter(|&point_id| !self.id_tracker.is_deleted_point(point_id));
                facet_index.for_points_values(points, hw_counter, |_point_id, iter| {
                    iter.unique().for_each(|value| {
                        *hits.entry(value.to_owned()).or_insert(0) += 1;
                    });
                })?;
            } else {
                // Go over the values and filter the points (read from facet index).
                //
                // This is more similar to a full-scan, but we won't be hashing so many times.
                //
                // The loop below checks the filter once per posting element —
                // at least once per indexed point, and once per value for
                // points holding several values. When that is more work than
                // evaluating the filter once per candidate point, materialize
                // it into a bitmap so each check becomes a probe. The lazy
                // context stays preferable when the facet field is much
                // sparser than the filter (few postings to check, expensive
                // bitmap to build).
                let expected_checks = self.payload_index.indexed_points(&request.key);
                let materialized;
                let lazy;
                let context: &dyn FilterContext =
                    if filter_materialization_evals(&filter_cardinality, available_points)
                        <= expected_checks
                    {
                        materialized = self.materialized_filter_context(
                            filter,
                            &filter_cardinality,
                            is_stopped,
                            hw_counter,
                        )?;
                        &materialized
                    } else {
                        lazy = self.payload_index.filter_context(filter, hw_counter)?;
                        lazy.as_ref()
                    };

                let max_id = self.deferred_internal_id().unwrap_or(PointOffsetType::MAX);

                facet_index.for_each_value_map(hw_counter, |value, iter| {
                    check_process_stopped(is_stopped)?;

                    #[cfg(debug_assertions)]
                    let iter = {
                        let mut prev_id = None;
                        iter.inspect(move |&id| {
                            let previous = prev_id.get_or_insert(id);
                            debug_assert!(*previous <= id, "Sorted iter assertion broken");
                            *previous = id;
                        })
                    };

                    let count = iter
                        .dedup()
                        .take_while(|&point_id| point_id < max_id)
                        .filter(|&point_id| context.check(point_id))
                        .count();

                    if count > 0 {
                        hits.insert(value.to_owned(), count);
                    }
                    Ok(())
                })?;
            }
        } else {
            // Just count how many points each value has.
            facet_index.for_each_count_per_value(self.deferred_internal_id(), |hit| {
                check_process_stopped(is_stopped)?;
                if hit.count > 0 {
                    hits.insert(hit.value.to_owned(), hit.count);
                }
                Ok(())
            })?;
        }

        Ok(hits)
    }

    /// Materialize `filter` into a [`BitmapFilterContext`]: one filtered
    /// iteration up front (driven by the filter's primary clauses when it has
    /// any), after which every check is a cheap bitmap probe.
    ///
    /// Deferred and soft-deleted points are excluded at construction, so a
    /// probe directly answers "visible point matching the filter".
    ///
    /// Worth it whenever the filter would otherwise be evaluated more than
    /// once per point: the single evaluation pass here costs no more than the
    /// first round of those checks.
    pub(super) fn materialized_filter_context(
        &self,
        filter: &Filter,
        filter_cardinality: &CardinalityEstimation,
        is_stopped: &AtomicBool,
        hw_counter: &HardwareCounterCell,
    ) -> OperationResult<BitmapFilterContext> {
        let context = self
            .payload_index
            .iter_filtered_points(
                filter,
                filter_cardinality,
                hw_counter,
                is_stopped,
                DeferredBehavior::VisibleOnly,
            )?
            .filter(|&point_id| !self.id_tracker.is_deleted_point(point_id))
            .collect();
        Ok(context)
    }

    pub fn facet_values(
        &self,
        key: &JsonPath,
        filter: Option<&Filter>,
        is_stopped: &AtomicBool,
        hw_counter: &HardwareCounterCell,
    ) -> OperationResult<BTreeSet<FacetValue>> {
        let facet_index = self.payload_index.facet_index_for(key).ok_or_else(|| {
            OperationError::MissingMapIndexForFacet {
                key: key.to_string(),
            }
        })?;
        let mut values = BTreeSet::new();

        if let Some(filter) = filter {
            let filter_cardinality = self
                .payload_index
                .estimate_cardinality(filter, hw_counter)?;

            let points = self
                .payload_index
                .iter_filtered_points(
                    filter,
                    &filter_cardinality,
                    hw_counter,
                    is_stopped,
                    DeferredBehavior::VisibleOnly,
                )?
                .filter(|&point_id| !self.id_tracker.is_deleted_point(point_id));
            facet_index.for_points_values(points, hw_counter, |_point_id, iter| {
                values.extend(iter.map(|v| v.to_owned()));
            })?;
        } else {
            facet_index.for_each_visible_value(
                hw_counter,
                self.deferred_internal_id(),
                |value_ref| {
                    check_process_stopped(is_stopped)?;
                    values.insert(value_ref.to_owned());
                    Ok(())
                },
            )?;
        };

        Ok(values)
    }
}
