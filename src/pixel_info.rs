//! Validate out-of-band declarations against the samples carried by Cool-chic.

use crate::{Error, FrameDataType, Result};
use zenpixels::{
    AlphaMode, ChromaSiting, ColorSpace, FrameInfo, MatrixCoefficients, PlanarInfo, SampleType,
};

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

pub(crate) fn planar_declaration<'a>(
    info: &'a FrameInfo<'_>,
    width: u32,
    height: u32,
    data_type: FrameDataType,
    bitdepth: u32,
) -> Result<&'a PlanarInfo<'a>> {
    check_frame_info(info, width, height)?;
    let declaration = info.planar_info().ok_or(Error::InvalidArgument(
        "expected an external planar declaration",
    ))?;
    check_planar_info(declaration, data_type, bitdepth)?;
    if declaration.crop_origin.0.checked_add(width).is_none()
        || declaration.crop_origin.1.checked_add(height).is_none()
    {
        return Err(Error::InvalidArgument("external planar geometry"));
    }
    // A declaration can use either U8 or right-aligned U16 for eight significant bits.
    if ![SampleType::U8, SampleType::U16].into_iter().any(|sample| {
        crate::decode::plane_formats(data_type, bitdepth, sample)
            .is_some_and(|formats| formats == declaration.planes.as_ref())
    }) {
        return Err(Error::InvalidArgument(
            "external plane formats differ from decoded planes",
        ));
    }
    Ok(declaration)
}
