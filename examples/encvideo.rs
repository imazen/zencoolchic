//! Encode a GOP of binary PPM (P6, 8-bit) frames to a `.cool` video bitstream:
//! display index 0 is intra, the last frame is a P frame, everything in
//! between is a B frame (upstream `--intra_pos 0 --p_pos <last>`).
//! `cargo run --release --example encvideo --features encoder -- out.cool in0.ppm in1.ppm ... [n_itr]`

fn read_ppm(data: &[u8]) -> (u32, u32, &[u8]) {
    let mut fields = Vec::new();
    let mut i = 0;
    while fields.len() < 4 {
        while data[i].is_ascii_whitespace() {
            i += 1;
        }
        let s = i;
        while !data[i].is_ascii_whitespace() {
            i += 1;
        }
        fields.push(String::from_utf8_lossy(&data[s..i]).to_string());
    }
    assert_eq!(fields[0], "P6");
    assert_eq!(
        fields[3].parse::<u16>().unwrap(),
        255,
        "only RGB8 PPM with maxval 255 is supported"
    );
    let (w, h): (u32, u32) = (fields[1].parse().unwrap(), fields[2].parse().unwrap());
    (w, h, &data[i + 1..i + 1 + 3 * (w * h) as usize])
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out_path = &args[0];
    let (paths, n_itr) = match args.last().unwrap().parse::<usize>() {
        Ok(n) => (&args[1..args.len() - 1], n),
        Err(_) => (&args[1..], 2_000),
    };
    if paths.len() < 2 {
        eprintln!("usage: encvideo out.cool in0.ppm in1.ppm [...] [n_itr]");
        std::process::exit(2);
    }
    use zenpixels::{PlanarBuf, PlaneFormat, PlaneRole, RowAlign, SampleType};

    let formats = [PlaneRole::R, PlaneRole::G, PlaneRole::B]
        .map(|role| PlaneFormat::new(role, SampleType::U8));
    let mut frames = Vec::new();
    let mut dims = (0u32, 0u32);
    for p in paths {
        let data = std::fs::read(p).unwrap();
        let (w, h, rgb) = read_ppm(&data);
        if dims == (0, 0) {
            dims = (w, h);
        }
        assert_eq!((w, h), dims, "all frames must share dimensions");
        let mut frame = PlanarBuf::new_zeroed(w, h, &formats, RowAlign::Tight).unwrap();
        for (channel, plane) in frame.planes_mut().iter_mut().enumerate() {
            for (y, row) in rgb.chunks_exact(3 * w as usize).enumerate() {
                for (out, pixel) in plane
                    .row_mut(y as u32)
                    .iter_mut()
                    .zip(row.as_chunks::<3>().0)
                {
                    *out = pixel[channel];
                }
            }
        }
        frames.push(frame);
    }
    let views: Vec<_> = frames.iter().map(PlanarBuf::as_view).collect();
    let n = views.len() as u32;
    let opt = zencoolchic::unstable::TrainOptions {
        n_itr,
        ..Default::default()
    };
    // WARP_FILTER=2|4|8|12 overrides upstream's default warp filter size.
    let warp = std::env::var("WARP_FILTER")
        .ok()
        .map(|v| v.parse().unwrap());
    let mut vopt = zencoolchic::unstable::VideoOptions {
        warp_filter_size: warp,
        ..Default::default()
    };
    let r = zencoolchic::unstable::encode_planar_video(
        &views,
        &[0],
        &[n - 1],
        &opt,
        &mut vopt,
        &mut |s| eprintln!("{s}"),
    )
    .unwrap();
    std::fs::write(out_path, &r.bitstream).unwrap();
    for f in &r.frames {
        println!(
            "{:?}{} psnr {:.2} dB ({} bytes cum.)",
            f.frame_type,
            f.display_index,
            f.psnr_db,
            r.bitstream.len()
        );
    }
}
