use std::path::PathBuf;
use zenbench::Suite;

fn load_fixture_cool(name: &str) -> Vec<u8> {
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("../tests/fixtures/upstream/manifest.json")).unwrap();
    let rel = format!("decoder/{name}.cool");
    let entry = manifest["files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["path"].as_str() == Some(rel.as_str()))
        .unwrap_or_else(|| panic!("fixture missing: {rel}"));
    let expected = entry["bytes"].as_u64().unwrap() as usize;
    let word = entry["shuffle_word_bytes"].as_u64().unwrap() as usize;
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/upstream")
        .join(format!("{rel}.zst"));
    let frame = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let packed = zenzstd::stream::decode_all_with_max(&*frame, Some(expected)).unwrap();
    assert_eq!(packed.len(), expected);
    let mut data = vec![0u8; expected];
    let count = expected / word;
    for (i, sample) in data.chunks_exact_mut(word).enumerate() {
        for (b, value) in sample.iter_mut().enumerate() {
            *value = packed[b * count + i];
        }
    }
    data
}

const CASES: &[(&str, &str)] = &[
    ("odd37x23_debug", "decode_odd37x23_debug"),
    ("small64_vhop_2k", "decode_small64_vhop_2k"),
    ("yuv420_8b_debug", "decode_yuv420_8b_debug"),
    ("mid_lat1_debug", "decode_mid_lat1_debug_130x97"),
    (
        "mid_wasserstein_debug",
        "decode_mid_wasserstein_debug_130x97",
    ),
];

fn bench_decode(suite: &mut Suite) {
    for &(fixture, group) in CASES {
        let data = load_fixture_cool(fixture);
        // Validate once outside the timed loop.
        let pic = zencoolchic::decode(&data, &zencoolchic::Limits::default(), None).unwrap();
        let throughput_bytes = pic
            .planes()
            .iter()
            .map(|p| {
                u64::from(p.width())
                    * u64::from(p.height())
                    * u64::from(p.format().sample().bits() / 8)
            })
            .sum();
        suite.group(group, move |g| {
            g.throughput(zenbench::Throughput::Bytes(throughput_bytes));
            g.bench("decode", move |b| {
                b.iter(|| {
                    zencoolchic::decode(
                        zenbench::black_box(&data),
                        &zencoolchic::Limits::default(),
                        None,
                    )
                    .unwrap()
                })
            });
        });
    }
}

mod zb {
    zenbench::main!(super::bench_decode);
    pub(super) fn run() {
        main();
    }
}

fn main() {
    // `cargo test --all-targets` invokes `harness = false` bench binaries with no flags.
    if std::env::args_os().len() <= 1 {
        for &(fixture, _) in CASES {
            let data = load_fixture_cool(fixture);
            let pic = zencoolchic::decode(&data, &zencoolchic::Limits::default(), None).unwrap();
            assert!(!pic.planes().is_empty());
        }
        return;
    }
    zb::run();
}
