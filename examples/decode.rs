//! Decode a `.cool` file; optionally write the picture as an 8-bit RGB PPM.
//! `cargo run --release --example decode --features std -- in.cool [out.ppm] [--repeat N]`

use std::io::{BufWriter, Write};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let input = &args[0];
    let output = args.get(1).filter(|a| !a.starts_with("--"));
    let repeat: usize = args
        .iter()
        .position(|a| a == "--repeat")
        .map_or(1, |i| args[i + 1].parse().unwrap());
    let data = std::fs::read(input).unwrap();
    let mut best = f64::MAX;
    let mut pic = None;
    for _ in 0..repeat {
        let t = std::time::Instant::now();
        pic = Some(zencoolchic::decode(&data, &zencoolchic::Limits::default(), None).unwrap());
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    let pic = pic.unwrap();
    eprintln!(
        "{}x{} {:?} {}-bit: best of {repeat}: {best:.1} ms",
        pic.width(),
        pic.height(),
        pic.data_type(),
        pic.bitdepth()
    );
    if let Some(out) = output {
        assert_eq!(pic.data_type(), zencoolchic::FrameDataType::Rgb);
        assert_eq!(pic.bitdepth(), 8, "PPM output needs an 8-bit RGB stream");
        let [r, g, b] = pic.planes() else {
            panic!("three decoded RGB channels expected");
        };
        let mut file = BufWriter::new(std::fs::File::create(out).unwrap());
        write!(file, "P6\n{} {}\n255\n", pic.width(), pic.height()).unwrap();
        for y in 0..pic.height() {
            for ((&r, &g), &b) in r.row(y).iter().zip(g.row(y)).zip(b.row(y)) {
                file.write_all(&[r, g, b]).unwrap();
            }
        }
        file.flush().unwrap();
    }
}
