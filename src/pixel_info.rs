//! Validate out-of-band declarations against the samples carried by Cool-chic.

use crate::{Error, FrameDataType, Result};
use zenpixels::{AlphaMode, ChromaSiting, ColorSpace, FrameInfo, MatrixCoefficients};

pub(crate) fn check_frame_info(info: &FrameInfo<'_>, width: u32, height: u32) -> Result<()> {
    if (info.width, info.height) != (width, height) || !info.orientation.is_identity() {
        return Err(Error::InvalidArgument(
            "external frame geometry or orientation",
        ));
    }
    Ok(())
}

pub(crate) fn check_color(color: &ColorSpace, bitdepth: u32) -> Result<()> {
    if color.alpha() != AlphaMode::None || (color.is_hdr() && bitdepth < 10) {
        return Err(Error::InvalidArgument(
            "external color needs alpha-free samples and at least 10 bits for HDR",
        ));
    }
    Ok(())
}

pub(crate) fn check_planar_info(
    info: &zenpixels::PlanarInfo<'_>,
    data_type: FrameDataType,
    bitdepth: u32,
) -> Result<()> {
    let rgb = data_type == FrameDataType::Rgb;
    let (x, y) = info.crop_origin;
    if info.alpha_override.is_some_and(|a| a != AlphaMode::None)
        || info
            .matrix_coefficients
            .is_some_and(|m| (m == MatrixCoefficients::IDENTITY) != rgb)
        || (data_type != FrameDataType::Yuv420 && info.chroma_siting != ChromaSiting::Unknown)
        || (data_type == FrameDataType::Yuv420 && (!x.is_multiple_of(2) || !y.is_multiple_of(2)))
    {
        return Err(Error::InvalidArgument(
            "external matrix, chroma geometry or alpha conflicts with frame layout",
        ));
    }
    if let Some(color) = info.color.as_deref() {
        check_color(color, bitdepth)?;
        if !matches!(color, ColorSpace::Rgb { .. } | ColorSpace::RgbCustom { .. }) {
            return Err(Error::InvalidArgument(
                "planar color requires RGB primaries and transfer",
            ));
        }
        if let (Some(explicit), Some(color_range)) = (info.range_override, color.range())
            && explicit != color_range
        {
            return Err(Error::InvalidArgument("conflicting external signal ranges"));
        }
    }
    Ok(())
}
