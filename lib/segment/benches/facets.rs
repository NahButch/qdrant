#[cfg(not(target_os = "windows"))]
mod prof;

use std::path::Path;
use std::sync::atomic::AtomicBool;

use common::counter::hardware_counter::HardwareCounterCell;
use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use rand::distr::Distribution;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::Zipf;
use segment::data_types::facets::FacetParams;
use segment::data_types::vectors::only_default_vector;
use segment::entry::entry_point::{
    NonAppendableSegmentEntry as _, ReadSegmentEntry as _, SegmentEntry as _,
};
use segment::json_path::JsonPath;
use segment::payload_json;
use segment::segment::Segment;
use segment::segment_constructor::simple_segment_constructor::build_simple_segment;
use segment::types::{
    Condition, Distance, FieldCondition, Filter, Match, PayloadFieldSchema, PayloadSchemaType,
    PointIdType, ValueVariants,
};
use tempfile::Builder;
use uuid::Uuid;

const NUM_POINTS: usize = 10_000_000;
const SEED: u64 = 42;

/// Version checks only skip operations strictly older than the stored version,
/// so a single constant works for every operation here.
const OP_NUM: u64 = 100;

/// UUID field whose values are spread out evenly: each unique value occurs only
/// 1-2 times, so the field has very high cardinality (~`NUM_POINTS` uniques).
const UNIFORM_KEY: &str = "uuid_uniform";
/// UUID field whose values follow a Zipf (`s = 1`) distribution over roughly
/// `NUM_POINTS / 10` unique values: a few values are very common, most are rare.
const ZIPF_KEY: &str = "uuid_zipf";
/// Low-cardinality keyword fields used as facet filters.
const COLOUR_KEY: &str = "colour";
const CITY_KEY: &str = "city";

const COLOURS: &[&str] = &["red", "green", "blue"];
const CITIES: &[&str] = &["paris", "london", "tokyo", "berlin", "madrid"];

/// Format an integer as a valid UUID string so it can be indexed as
/// [`PayloadSchemaType::Uuid`].
fn uuid_str(n: u64) -> String {
    Uuid::from_u128(n.into()).to_string()
}

/// Build a single segment holding two differently-distributed UUID payload
/// fields plus two low-cardinality keyword fields to filter on.
///
/// Vectors are irrelevant to faceting, so every point gets the same trivial
/// 1-dimensional vector just to register the point in the segment.
fn build_facet_segment(path: &Path) -> Segment {
    let hw_counter = HardwareCounterCell::new();
    let mut rng = StdRng::seed_from_u64(SEED);

    let mut segment = build_simple_segment(path, 1, Distance::Dot).unwrap();
    let vector = [0.0];

    // Uniform: ~1.5 occurrences per unique value (flat distribution).
    let uniform_cardinality = (NUM_POINTS * 2 / 3).max(1);
    // Zipf (s = 1): heavily skewed over ~NUM_POINTS/10 unique values. Samples
    // land in `1..=zipf_cardinality`.
    let zipf_cardinality = (NUM_POINTS / 10).max(1);
    let zipf = Zipf::new(zipf_cardinality as f64, 1.0).unwrap();

    for i in 0..NUM_POINTS {
        let point_id = PointIdType::from(i as u64 + 1);
        segment
            .upsert_point(OP_NUM, point_id, only_default_vector(&vector), &hw_counter)
            .unwrap();

        let uniform_idx = rng.random_range(0..uniform_cardinality) as u64;
        let zipf_idx = zipf.sample(&mut rng) as u64;

        let payload = payload_json! {
            UNIFORM_KEY: uuid_str(uniform_idx),
            ZIPF_KEY: uuid_str(zipf_idx),
            COLOUR_KEY: COLOURS[i % COLOURS.len()],
            CITY_KEY: CITIES[i % CITIES.len()],
        };
        segment
            .set_full_payload(OP_NUM, point_id, &payload, &hw_counter)
            .unwrap();
    }

    // Build the indexes in bulk once all points are in place.
    for (key, schema) in [
        (UNIFORM_KEY, PayloadSchemaType::Uuid),
        (ZIPF_KEY, PayloadSchemaType::Uuid),
        (COLOUR_KEY, PayloadSchemaType::Keyword),
        (CITY_KEY, PayloadSchemaType::Keyword),
    ] {
        segment
            .create_field_index(
                OP_NUM,
                &JsonPath::new(key),
                Some(&PayloadFieldSchema::FieldType(schema)),
                &hw_counter,
            )
            .unwrap();
    }

    segment
}

/// Build a filter with `num_filters` `must` match conditions on the keyword
/// fields (0 → no filter, 1 → `colour`, 2 → `colour` and `city`).
fn make_filter(num_filters: usize) -> Option<Filter> {
    let conditions: Vec<Condition> = [(COLOUR_KEY, COLOURS[0]), (CITY_KEY, CITIES[0])]
        .into_iter()
        .take(num_filters)
        .map(|(key, value)| {
            Condition::Field(FieldCondition::new_match(
                JsonPath::new(key),
                Match::new_value(ValueVariants::String(value.to_string())),
            ))
        })
        .collect();

    if conditions.is_empty() {
        return None;
    }

    Some(Filter {
        must: Some(conditions),
        ..Default::default()
    })
}

fn facet_benchmark(c: &mut Criterion) {
    let dir = Builder::new().prefix("facet_segment").tempdir().unwrap();
    let segment = build_facet_segment(dir.path());

    let hw_counter = HardwareCounterCell::new();
    let is_stopped = AtomicBool::new(false);

    let mut group = c.benchmark_group("facet");
    // A single facet over 10M points takes a while; keep total runtime sane.
    group.sample_size(10);

    for (distribution, key) in [("uniform", UNIFORM_KEY), ("zipf", ZIPF_KEY)] {
        for num_filters in [0, 1, 2] {
            let request = FacetParams {
                key: JsonPath::new(key),
                limit: FacetParams::DEFAULT_LIMIT,
                filter: make_filter(num_filters),
                exact: false,
            };

            // Report the result shape once, outside the timed loop, as a sanity
            // check on the generated distributions.
            let hits = segment.facet(&request, &is_stopped, &hw_counter).unwrap();
            eprintln!(
                "distribution={distribution} filters={num_filters} -> {} hits, total count {}",
                hits.len(),
                hits.values().sum::<usize>(),
            );

            let bench_id = BenchmarkId::new(distribution, format!("{num_filters}-filters"));
            group.bench_with_input(bench_id, &request, |b, request| {
                b.iter(|| segment.facet(request, &is_stopped, &hw_counter).unwrap());
            });
        }
    }

    group.finish();
}

#[cfg(not(target_os = "windows"))]
criterion_group! {
    name = benches;
    config = Criterion::default().with_profiler(prof::FlamegraphProfiler::new(100));
    targets = facet_benchmark
}

#[cfg(target_os = "windows")]
criterion_group! {
    name = benches;
    config = Criterion::default();
    targets = facet_benchmark
}

criterion_main!(benches);
