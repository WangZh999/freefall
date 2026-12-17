//! Optimized Windows screen capture with DXGI Desktop Duplication, persistent
//! GDI fallback, mouse cursor compositing, and `xcap` safety-net fallback.
//!
//! Pure-Rust geometry, cursor compositing, buffer copy, BGRA->RGB resampling,
//! and fallback policy logic are compiled unconditionally on Windows and under
//! `#[cfg(test)]` so offline unit tests validate them on Linux too.

use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use bytes::Bytes;
use image::{RgbImage, codecs::jpeg::JpegEncoder};

use super::capture::{ActionBanner, WindowsMonitorInfo};
use crate::{
    frame::{FrameEncoding, VideoFrame},
    protocol::Screen,
};

const MAX_CAPTURE_PIXELS: u64 = 64 * 1024 * 1024;
const DXGI_RETRY_COOLDOWN: Duration = Duration::from_secs(5);
const GDI_CURSOR_MARGIN: i64 = 256;

/// Target monitor geometry in Windows virtual desktop physical pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MonitorTarget {
    pub(crate) id: u32,
    pub(crate) offset: (i32, i32),
    pub(crate) dimensions: (u32, u32),
}

impl MonitorTarget {
    #[cfg(any(windows, test))]
    pub(crate) fn center(self) -> (i32, i32) {
        (
            self.offset.0.saturating_add((self.dimensions.0 / 2) as i32),
            self.offset.1.saturating_add((self.dimensions.1 / 2) as i32),
        )
    }
}

/// Candidate DXGI output rectangle in desktop coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OutputCandidate {
    pub(crate) left: i32,
    pub(crate) top: i32,
    pub(crate) right: i32,
    pub(crate) bottom: i32,
}

impl OutputCandidate {
    fn dimensions(self) -> Option<(u32, u32)> {
        let w = i64::from(self.right) - i64::from(self.left);
        let h = i64::from(self.bottom) - i64::from(self.top);
        if w > 0 && h > 0 {
            Some((u32::try_from(w).ok()?, u32::try_from(h).ok()?))
        } else {
            None
        }
    }

    fn contains(self, x: i32, y: i32) -> bool {
        x >= self.left && x < self.right && y >= self.top && y < self.bottom
    }
}

/// Choose the DXGI output matching `target`, preferring exact rect, then containing
/// center point, then primary origin `(0, 0)`, then the first valid output.
pub(crate) fn select_dxgi_output(
    outputs: &[OutputCandidate],
    target: MonitorTarget,
) -> Option<usize> {
    let (cx, cy) = target.center();
    outputs
        .iter()
        .position(|o| (o.left, o.top) == target.offset && o.dimensions() == Some(target.dimensions))
        .or_else(|| outputs.iter().position(|o| o.contains(cx, cy)))
        .or_else(|| outputs.iter().position(|o| o.left == 0 && o.top == 0))
        .or_else(|| (!outputs.is_empty()).then_some(0))
}

/// Reconcile a single-monitor Windows capture target against newly enumerated displays
/// after a display change, matching by device name first, then monitor ID, center point,
/// primary monitor, or first valid display.
pub(crate) fn reconcile_monitor_target(
    target: MonitorTarget,
    device_name: Option<&str>,
    available: &[WindowsMonitorInfo],
) -> Option<MonitorTarget> {
    let valid: Vec<&WindowsMonitorInfo> = available
        .iter()
        .filter(|m| m.rect.2 > 0 && m.rect.3 > 0)
        .collect();
    let (cx, cy) = target.center();
    let chosen = device_name
        .and_then(|name| {
            valid
                .iter()
                .copied()
                .find(|m| m.device_name.eq_ignore_ascii_case(name))
        })
        .or_else(|| valid.iter().copied().find(|m| m.id == target.id))
        .or_else(|| {
            valid.iter().copied().find(|m| {
                let (x, y, w, h) = m.rect;
                i64::from(cx) >= i64::from(x)
                    && i64::from(cy) >= i64::from(y)
                    && i64::from(cx) < i64::from(x) + i64::from(w)
                    && i64::from(cy) < i64::from(y) + i64::from(h)
            })
        })
        .or_else(|| valid.iter().copied().find(|m| m.is_primary))
        .or_else(|| valid.first().copied())?;
    Some(MonitorTarget {
        id: chosen.id,
        offset: (chosen.rect.0, chosen.rect.1),
        dimensions: (chosen.rect.2, chosen.rect.3),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CursorShapeKind {
    Monochrome,
    Color,
    MaskedColor,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CursorShape {
    pub(crate) kind: CursorShapeKind,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pitch: u32,
    pub(crate) data: Vec<u8>,
}

impl CursorShape {
    pub(crate) fn visible_height(&self) -> u32 {
        match self.kind {
            CursorShapeKind::Monochrome => self.height / 2,
            CursorShapeKind::Color | CursorShapeKind::MaskedColor => self.height,
        }
    }
}

/// Intersection of a cursor sprite with the desktop frame bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ClippedRect {
    pub(crate) dst_x: usize,
    pub(crate) dst_y: usize,
    pub(crate) src_x: usize,
    pub(crate) src_y: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
}

/// Clip a cursor sprite at monitor-local top-left `(pos_x, pos_y)` against `(frame_w, frame_h)`.
pub(crate) fn clip_cursor_rect(
    frame_w: u32,
    frame_h: u32,
    pos_x: i32,
    pos_y: i32,
    cursor_w: u32,
    cursor_h: u32,
) -> Option<ClippedRect> {
    if frame_w == 0 || frame_h == 0 || cursor_w == 0 || cursor_h == 0 {
        return None;
    }
    let fx0 = i64::from(pos_x);
    let fy0 = i64::from(pos_y);
    let fx1 = fx0 + i64::from(cursor_w);
    let fy1 = fy0 + i64::from(cursor_h);

    let x0 = fx0.max(0);
    let y0 = fy0.max(0);
    let x1 = fx1.min(i64::from(frame_w));
    let y1 = fy1.min(i64::from(frame_h));
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some(ClippedRect {
        dst_x: x0 as usize,
        dst_y: y0 as usize,
        src_x: (x0 - fx0) as usize,
        src_y: (y0 - fy0) as usize,
        width: (x1 - x0) as usize,
        height: (y1 - y0) as usize,
    })
}

/// Save the desktop BGRA pixels under `rect` into `saved_patch` (reusing its allocation),
/// then composite `shape` directly into `frame_bgra`.
///
/// Call [`restore_patch`] after encoding so `frame_bgra` stays pristine across static
/// DXGI `WAIT_TIMEOUT` frames without cloning the full desktop buffer.
pub(crate) fn composite_dxgi_cursor(
    frame_bgra: &mut [u8],
    frame_w: u32,
    frame_h: u32,
    shape: &CursorShape,
    pos_x: i32,
    pos_y: i32,
    saved_patch: &mut Vec<u8>,
) -> Option<ClippedRect> {
    let vis_h = shape.visible_height();
    let rect = clip_cursor_rect(frame_w, frame_h, pos_x, pos_y, shape.width, vis_h)?;
    let frame_stride = frame_w as usize * 4;
    if frame_bgra.len() < frame_stride * frame_h as usize {
        return None;
    }
    let pitch = shape.pitch as usize;
    if pitch == 0 {
        return None;
    }

    // Validate cursor data length before mutating `frame_bgra`.
    let required_shape_bytes = match shape.kind {
        CursorShapeKind::Monochrome => (vis_h as usize * 2).checked_mul(pitch)?,
        CursorShapeKind::Color | CursorShapeKind::MaskedColor => {
            let min_row = (shape.width as usize).checked_mul(4)?;
            if pitch < min_row {
                return None;
            }
            (vis_h as usize - 1)
                .checked_mul(pitch)?
                .checked_add(min_row)?
        }
    };
    if shape.data.len() < required_shape_bytes {
        return None;
    }
    if shape.kind == CursorShapeKind::Monochrome && pitch < (shape.width as usize).div_ceil(8) {
        return None;
    }

    // Save underlying desktop patch into reusable scratch buffer.
    let patch_row_bytes = rect.width * 4;
    saved_patch.clear();
    saved_patch.reserve(patch_row_bytes * rect.height);
    for dy in 0..rect.height {
        let row_start = (rect.dst_y + dy) * frame_stride + rect.dst_x * 4;
        saved_patch.extend_from_slice(&frame_bgra[row_start..row_start + patch_row_bytes]);
    }

    match shape.kind {
        CursorShapeKind::Monochrome => {
            let xor_plane_offset = vis_h as usize * pitch;
            for dy in 0..rect.height {
                let sy = rect.src_y + dy;
                let and_row = &shape.data[sy * pitch..];
                let xor_row = &shape.data[xor_plane_offset + sy * pitch..];
                let dst_row_start = (rect.dst_y + dy) * frame_stride + rect.dst_x * 4;
                for dx in 0..rect.width {
                    let sx = rect.src_x + dx;
                    let mask = 0x80u8 >> (sx & 7);
                    let and_bit = (and_row[sx >> 3] & mask) != 0;
                    let xor_bit = (xor_row[sx >> 3] & mask) != 0;
                    let px = &mut frame_bgra[dst_row_start + dx * 4..dst_row_start + dx * 4 + 4];
                    match (and_bit, xor_bit) {
                        (false, false) => {
                            px[0] = 0;
                            px[1] = 0;
                            px[2] = 0;
                            px[3] = 255;
                        }
                        (false, true) => {
                            px[0] = 255;
                            px[1] = 255;
                            px[2] = 255;
                            px[3] = 255;
                        }
                        (true, false) => {}
                        (true, true) => {
                            px[0] = 255 - px[0];
                            px[1] = 255 - px[1];
                            px[2] = 255 - px[2];
                            px[3] = 255;
                        }
                    }
                }
            }
        }
        CursorShapeKind::Color => {
            for dy in 0..rect.height {
                let sy = rect.src_y + dy;
                let src_row_start = sy * pitch + rect.src_x * 4;
                let dst_row_start = (rect.dst_y + dy) * frame_stride + rect.dst_x * 4;
                for dx in 0..rect.width {
                    let s = &shape.data[src_row_start + dx * 4..src_row_start + dx * 4 + 4];
                    let a = u32::from(s[3]);
                    if a == 0 {
                        continue;
                    }
                    let d = &mut frame_bgra[dst_row_start + dx * 4..dst_row_start + dx * 4 + 4];
                    if a == 255 {
                        d[0] = s[0];
                        d[1] = s[1];
                        d[2] = s[2];
                        d[3] = 255;
                    } else {
                        let inv = 255 - a;
                        d[0] = ((u32::from(s[0]) * a + u32::from(d[0]) * inv + 127) / 255).min(255)
                            as u8;
                        d[1] = ((u32::from(s[1]) * a + u32::from(d[1]) * inv + 127) / 255).min(255)
                            as u8;
                        d[2] = ((u32::from(s[2]) * a + u32::from(d[2]) * inv + 127) / 255).min(255)
                            as u8;
                        d[3] = 255;
                    }
                }
            }
        }
        CursorShapeKind::MaskedColor => {
            for dy in 0..rect.height {
                let sy = rect.src_y + dy;
                let src_row_start = sy * pitch + rect.src_x * 4;
                let dst_row_start = (rect.dst_y + dy) * frame_stride + rect.dst_x * 4;
                for dx in 0..rect.width {
                    let s = &shape.data[src_row_start + dx * 4..src_row_start + dx * 4 + 4];
                    let d = &mut frame_bgra[dst_row_start + dx * 4..dst_row_start + dx * 4 + 4];
                    if s[3] == 0 {
                        d[0] = s[0];
                        d[1] = s[1];
                        d[2] = s[2];
                        d[3] = 255;
                    } else {
                        d[0] ^= s[0];
                        d[1] ^= s[1];
                        d[2] ^= s[2];
                        d[3] = 255;
                    }
                }
            }
        }
    }

    Some(rect)
}

/// Restore the previously saved desktop patch back into `frame_bgra`.
pub(crate) fn restore_patch(
    frame_bgra: &mut [u8],
    frame_w: u32,
    rect: ClippedRect,
    saved_patch: &[u8],
) {
    let frame_stride = frame_w as usize * 4;
    let patch_row_bytes = rect.width * 4;
    debug_assert_eq!(saved_patch.len(), patch_row_bytes * rect.height);
    for dy in 0..rect.height {
        let dst_start = (rect.dst_y + dy) * frame_stride + rect.dst_x * 4;
        let src_start = dy * patch_row_bytes;
        frame_bgra[dst_start..dst_start + patch_row_bytes]
            .copy_from_slice(&saved_patch[src_start..src_start + patch_row_bytes]);
    }
}

/// Compute the monitor-local `(x, y)` draw coordinate for GDI `DrawIconEx`, returning
/// `None` if the cursor lies outside the monitor plus a generous cursor margin.
pub(crate) fn gdi_cursor_draw_pos(
    screen_pos: (i32, i32),
    hotspot: (i32, i32),
    monitor_offset: (i32, i32),
    monitor_dims: (u32, u32),
) -> Option<(i32, i32)> {
    let local_x = i64::from(screen_pos.0) - i64::from(monitor_offset.0) - i64::from(hotspot.0);
    let local_y = i64::from(screen_pos.1) - i64::from(monitor_offset.1) - i64::from(hotspot.1);
    let w = i64::from(monitor_dims.0);
    let h = i64::from(monitor_dims.1);
    if local_x < -GDI_CURSOR_MARGIN
        || local_y < -GDI_CURSOR_MARGIN
        || local_x >= w + GDI_CURSOR_MARGIN
        || local_y >= h + GDI_CURSOR_MARGIN
    {
        return None;
    }
    Some((i32::try_from(local_x).ok()?, i32::try_from(local_y).ok()?))
}

/// Copy a possibly row-padded BGRA surface into a tightly-packed reusable `Vec<u8>`.
pub(crate) fn copy_strided_bgra(
    src: &[u8],
    src_stride: usize,
    width: u32,
    height: u32,
    dst: &mut Vec<u8>,
) -> Result<()> {
    ensure!(
        width > 0 && height > 0 && u64::from(width) * u64::from(height) <= MAX_CAPTURE_PIXELS,
        "Invalid capture dimensions: {width}x{height}"
    );
    let row_bytes = width as usize * 4;
    ensure!(
        src_stride >= row_bytes,
        "Source stride {src_stride} smaller than row width {row_bytes}"
    );
    let min_src_len = (height as usize - 1) * src_stride + row_bytes;
    ensure!(
        src.len() >= min_src_len,
        "Source BGRA buffer too small: {} < {min_src_len}",
        src.len()
    );
    let total = row_bytes * height as usize;
    dst.resize(total, 0);
    if src_stride == row_bytes {
        dst.copy_from_slice(&src[..total]);
    } else {
        for y in 0..height as usize {
            let src_row = &src[y * src_stride..y * src_stride + row_bytes];
            let dst_row = &mut dst[y * row_bytes..(y + 1) * row_bytes];
            dst_row.copy_from_slice(src_row);
        }
    }
    Ok(())
}

fn build_bilinear_lut(
    src_len: usize,
    dst_len: usize,
    pixel_stride: usize,
    lut: &mut Vec<(usize, usize, u32)>,
) {
    lut.clear();
    lut.reserve(dst_len);
    let max_idx = src_len - 1;
    let scale = src_len as f64 / dst_len as f64;
    for d in 0..dst_len {
        let pos = ((d as f64 + 0.5) * scale - 0.5).clamp(0.0, max_idx as f64);
        let i0 = pos.floor() as usize;
        let i1 = (i0 + 1).min(max_idx);
        let frac = ((pos - i0 as f64) * 256.0).round() as u32;
        lut.push((i0 * pixel_stride, i1 * pixel_stride, frac.min(256)));
    }
}

/// Reusable BGRA -> resized RGB -> JPEG encoder that avoids allocating intermediate
/// full-resolution RGBA buffers on every frame.
pub(crate) struct FrameEncoder {
    rgb: RgbImage,
    x_lut: Vec<(usize, usize, u32)>,
    y_lut: Vec<(usize, usize, u32)>,
    lut_src: (u32, u32),
    lut_dst: (u32, u32),
    last_jpeg_len: usize,
}

impl Default for FrameEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameEncoder {
    pub(crate) fn new() -> Self {
        Self {
            rgb: RgbImage::new(0, 0),
            x_lut: Vec::new(),
            y_lut: Vec::new(),
            lut_src: (0, 0),
            lut_dst: (0, 0),
            last_jpeg_len: 64 * 1024,
        }
    }

    /// Resample `src_bgra` (top-down 32-bit BGRA with byte stride `src_stride`) directly
    /// into `self.rgb` at `(dst_w, dst_h)`.
    pub(crate) fn resample_bgra_to_rgb(
        &mut self,
        src_bgra: &[u8],
        src_stride: usize,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
    ) -> Result<&mut RgbImage> {
        ensure!(
            src_w > 0 && src_h > 0 && u64::from(src_w) * u64::from(src_h) <= MAX_CAPTURE_PIXELS,
            "Invalid capture dimensions: {src_w}x{src_h}"
        );
        ensure!(
            dst_w > 0 && dst_h > 0 && u64::from(dst_w) * u64::from(dst_h) <= MAX_CAPTURE_PIXELS,
            "Invalid output dimensions: {dst_w}x{dst_h}"
        );
        let row_bytes = src_w as usize * 4;
        ensure!(
            src_stride >= row_bytes,
            "Source stride {src_stride} smaller than row bytes {row_bytes}"
        );
        let min_src_len = (src_h as usize - 1) * src_stride + row_bytes;
        ensure!(
            src_bgra.len() >= min_src_len,
            "Source BGRA buffer too small: {} < {min_src_len}",
            src_bgra.len()
        );

        if self.rgb.dimensions() != (dst_w, dst_h) {
            self.rgb = RgbImage::new(dst_w, dst_h);
        }

        let dst_w_us = dst_w as usize;
        let dst_h_us = dst_h as usize;
        let dst_raw = self.rgb.as_mut();

        if src_w == dst_w && src_h == dst_h {
            for y in 0..dst_h_us {
                let src_row = &src_bgra[y * src_stride..y * src_stride + row_bytes];
                let dst_row = &mut dst_raw[y * dst_w_us * 3..(y + 1) * dst_w_us * 3];
                for (s, d) in src_row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst_row.as_chunks_mut::<3>().0)
                {
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                }
            }
            return Ok(&mut self.rgb);
        }

        if self.lut_src != (src_w, src_h) || self.lut_dst != (dst_w, dst_h) {
            build_bilinear_lut(src_w as usize, dst_w_us, 4, &mut self.x_lut);
            build_bilinear_lut(src_h as usize, dst_h_us, 1, &mut self.y_lut);
            self.lut_src = (src_w, src_h);
            self.lut_dst = (dst_w, dst_h);
        }

        for (dy, &(y0, y1, wy)) in self.y_lut.iter().enumerate() {
            let inv_wy = 256 - wy;
            let row0_off = y0 * src_stride;
            let row1_off = y1 * src_stride;
            let row0 = &src_bgra[row0_off..row0_off + row_bytes];
            let row1 = &src_bgra[row1_off..row1_off + row_bytes];
            let dst_row = &mut dst_raw[dy * dst_w_us * 3..(dy + 1) * dst_w_us * 3];
            for (d, &(x0, x1, wx)) in dst_row.as_chunks_mut::<3>().0.iter_mut().zip(&self.x_lut) {
                let inv_wx = 256 - wx;
                let r0 = u32::from(row0[x0 + 2]) * inv_wx + u32::from(row0[x1 + 2]) * wx;
                let r1 = u32::from(row1[x0 + 2]) * inv_wx + u32::from(row1[x1 + 2]) * wx;
                let g0 = u32::from(row0[x0 + 1]) * inv_wx + u32::from(row0[x1 + 1]) * wx;
                let g1 = u32::from(row1[x0 + 1]) * inv_wx + u32::from(row1[x1 + 1]) * wx;
                let b0 = u32::from(row0[x0]) * inv_wx + u32::from(row0[x1]) * wx;
                let b1 = u32::from(row1[x0]) * inv_wx + u32::from(row1[x1]) * wx;
                d[0] = ((r0 * inv_wy + r1 * wy + 32768) >> 16) as u8;
                d[1] = ((g0 * inv_wy + g1 * wy + 32768) >> 16) as u8;
                d[2] = ((b0 * inv_wy + b1 * wy + 32768) >> 16) as u8;
            }
        }

        Ok(&mut self.rgb)
    }

    #[cfg(test)]
    pub(crate) fn encode_bgra(
        &mut self,
        src_bgra: &[u8],
        src_stride: usize,
        src_w: u32,
        src_h: u32,
        screen: Screen,
        banner: Option<&ActionBanner>,
    ) -> Result<Vec<u8>> {
        match self.encode_bgra_frame(
            src_bgra,
            src_stride,
            src_w,
            src_h,
            screen,
            banner,
            FrameEncoding::Jpeg,
        )? {
            VideoFrame::Jpeg(bytes) => Ok(bytes.to_vec()),
            VideoFrame::Raw { .. } => unreachable!("Jpeg encoding always returns VideoFrame::Jpeg"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_bgra_frame(
        &mut self,
        src_bgra: &[u8],
        src_stride: usize,
        src_w: u32,
        src_h: u32,
        screen: Screen,
        banner: Option<&ActionBanner>,
        encoding: FrameEncoding,
    ) -> Result<VideoFrame> {
        let cap = self.last_jpeg_len.max(64 * 1024);
        let rgb = self.resample_bgra_to_rgb(
            src_bgra,
            src_stride,
            src_w,
            src_h,
            screen.width,
            screen.height,
        )?;
        if let Some(banner) = banner {
            banner.blend_rgb(rgb);
        }
        match encoding {
            FrameEncoding::NativeRaw => VideoFrame::rgb24(
                screen.width,
                screen.height,
                Bytes::copy_from_slice(rgb.as_raw()),
            ),
            FrameEncoding::Jpeg => {
                let mut jpeg = Vec::with_capacity(cap);
                JpegEncoder::new_with_quality(&mut jpeg, 80).encode_image(rgb)?;
                self.last_jpeg_len = jpeg.len();
                Ok(VideoFrame::jpeg(jpeg))
            }
        }
    }
}

/// Tracks whether DXGI Desktop Duplication should be attempted, backed off after a
/// transient error (e.g. UAC / display switch), or permanently bypassed for this session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DxgiPolicy {
    Active,
    CooldownUntil(Instant),
    PermanentFallback,
}

impl DxgiPolicy {
    pub(crate) fn should_try_dxgi(self, now: Instant) -> bool {
        match self {
            Self::Active => true,
            Self::CooldownUntil(deadline) => now >= deadline,
            Self::PermanentFallback => false,
        }
    }

    pub(crate) fn on_success(&mut self) {
        *self = Self::Active;
    }

    pub(crate) fn on_transient_failure(&mut self, now: Instant) {
        *self = Self::CooldownUntil(now + DXGI_RETRY_COOLDOWN);
    }

    pub(crate) fn on_permanent_failure(&mut self) {
        *self = Self::PermanentFallback;
    }
}

#[cfg(windows)]
pub(crate) use platform::WinCapturer;

#[cfg(windows)]
mod platform {
    use std::{
        mem::{size_of, zeroed},
        ptr, slice,
        time::{Duration, Instant},
    };

    use anyhow::{Context, Result, anyhow, ensure};
    use windows::{
        Win32::{
            Foundation::HMODULE,
            Graphics::{
                Direct3D::{
                    D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_10_0, D3D_FEATURE_LEVEL_10_1,
                    D3D_FEATURE_LEVEL_11_0,
                },
                Direct3D11::{
                    D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAP_READ,
                    D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC,
                    D3D11_USAGE_STAGING, D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext,
                    ID3D11Resource, ID3D11Texture2D,
                },
                Dxgi::{
                    Common::{
                        DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
                        DXGI_MODE_ROTATION_IDENTITY, DXGI_SAMPLE_DESC,
                    },
                    CreateDXGIFactory1, DXGI_ERROR_ACCESS_LOST, DXGI_ERROR_DEVICE_REMOVED,
                    DXGI_ERROR_DEVICE_RESET, DXGI_ERROR_INVALID_CALL, DXGI_ERROR_NOT_FOUND,
                    DXGI_ERROR_SESSION_DISCONNECTED, DXGI_ERROR_UNSUPPORTED,
                    DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO,
                    DXGI_OUTDUPL_POINTER_SHAPE_INFO, DXGI_OUTDUPL_POINTER_SHAPE_TYPE_COLOR,
                    DXGI_OUTDUPL_POINTER_SHAPE_TYPE_MASKED_COLOR,
                    DXGI_OUTDUPL_POINTER_SHAPE_TYPE_MONOCHROME, IDXGIAdapter1, IDXGIFactory1,
                    IDXGIOutput, IDXGIOutput1, IDXGIOutputDuplication, IDXGIResource,
                },
            },
        },
        core::Interface,
    };
    use windows_sys::Win32::{
        Graphics::Gdi::{
            BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CAPTUREBLT, CreateCompatibleDC,
            CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject, GdiFlush, GetDC, HBITMAP,
            HDC, HGDIOBJ, ReleaseDC, SRCCOPY, SelectObject,
        },
        UI::WindowsAndMessaging::{
            CURSOR_SHOWING, CURSORINFO, DI_NORMAL, DrawIconEx, GetCursorInfo, GetIconInfo, ICONINFO,
        },
    };

    use super::{
        CursorShape, CursorShapeKind, DxgiPolicy, FrameEncoder, MAX_CAPTURE_PIXELS, MonitorTarget,
        OutputCandidate, composite_dxgi_cursor, copy_strided_bgra, gdi_cursor_draw_pos,
        reconcile_monitor_target, restore_patch, select_dxgi_output,
    };
    use crate::{
        backend::capture::{ActionBanner, Monitor, prepare_frame_from_rgba},
        frame::{FrameEncoding, VideoFrame},
        protocol::Screen,
    };

    pub(crate) struct CapturedFrame {
        pub(crate) frame: VideoFrame,
        pub(crate) dimensions: (u32, u32),
        pub(crate) offset: (i32, i32),
    }

    enum DxgiError {
        AccessLost(anyhow::Error),
        Permanent(anyhow::Error),
        Transient(anyhow::Error),
    }

    impl DxgiError {
        fn into_anyhow(self) -> anyhow::Error {
            match self {
                Self::AccessLost(e) | Self::Permanent(e) | Self::Transient(e) => e,
            }
        }
    }

    struct ReleaseFrameGuard(IDXGIOutputDuplication);

    impl Drop for ReleaseFrameGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = self.0.ReleaseFrame();
            }
        }
    }

    struct UnmapGuard<'a> {
        context: &'a ID3D11DeviceContext,
        resource: &'a ID3D11Resource,
    }

    impl Drop for UnmapGuard<'_> {
        fn drop(&mut self) {
            unsafe {
                self.context.Unmap(self.resource, 0);
            }
        }
    }

    struct ScreenDcGuard(HDC);

    impl Drop for ScreenDcGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    ReleaseDC(ptr::null_mut(), self.0);
                }
            }
        }
    }

    #[derive(Default)]
    struct CursorPos {
        x: i32,
        y: i32,
        visible: bool,
    }

    struct DxgiCapturer {
        device: ID3D11Device,
        context: ID3D11DeviceContext,
        duplication: IDXGIOutputDuplication,
        desktop_offset: (i32, i32),
        staging: Option<ID3D11Texture2D>,
        staging_dims: (u32, u32),
        staging_format: DXGI_FORMAT,
        desktop_bgra: Vec<u8>,
        desktop_dims: (u32, u32),
        has_frame: bool,
        cursor_pos: CursorPos,
        cursor_shape: Option<CursorShape>,
        cursor_shape_buf: Vec<u8>,
        saved_patch: Vec<u8>,
    }

    impl DxgiCapturer {
        fn open(target: MonitorTarget) -> std::result::Result<Self, DxgiError> {
            let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }
                .map_err(|e| DxgiError::Permanent(anyhow!("CreateDXGIFactory1 failed: {e}")))?;

            let mut outputs: Vec<(IDXGIAdapter1, IDXGIOutput, OutputCandidate)> = Vec::new();
            let mut adapter_idx = 0u32;
            loop {
                let adapter = match unsafe { factory.EnumAdapters1(adapter_idx) } {
                    Ok(a) => a,
                    Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
                    Err(e) => {
                        return Err(DxgiError::Transient(anyhow!(
                            "DXGI EnumAdapters1 failed: {e}"
                        )));
                    }
                };
                adapter_idx += 1;

                let mut output_idx = 0u32;
                loop {
                    let output = match unsafe { adapter.EnumOutputs(output_idx) } {
                        Ok(o) => o,
                        Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
                        Err(_) => break,
                    };
                    output_idx += 1;
                    if let Ok(desc) = unsafe { output.GetDesc() }
                        && desc.AttachedToDesktop.as_bool()
                    {
                        let r = desc.DesktopCoordinates;
                        outputs.push((
                            adapter.clone(),
                            output,
                            OutputCandidate {
                                left: r.left,
                                top: r.top,
                                right: r.right,
                                bottom: r.bottom,
                            },
                        ));
                    }
                }
            }

            let candidates: Vec<OutputCandidate> = outputs.iter().map(|(_, _, c)| *c).collect();
            let chosen_idx = select_dxgi_output(&candidates, target).ok_or_else(|| {
                DxgiError::Permanent(anyhow!("No desktop-attached DXGI output found"))
            })?;
            let (adapter, output, chosen_rect) = &outputs[chosen_idx];
            let desktop_offset = (chosen_rect.left, chosen_rect.top);

            let feature_levels = [
                D3D_FEATURE_LEVEL_11_0,
                D3D_FEATURE_LEVEL_10_1,
                D3D_FEATURE_LEVEL_10_0,
            ];
            let mut device = None;
            let mut context = None;
            unsafe {
                D3D11CreateDevice(
                    adapter,
                    D3D_DRIVER_TYPE_UNKNOWN,
                    HMODULE::default(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    Some(&feature_levels),
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    Some(&mut context),
                )
            }
            .map_err(|e| DxgiError::Permanent(anyhow!("D3D11CreateDevice failed: {e}")))?;

            let device =
                device.ok_or_else(|| DxgiError::Permanent(anyhow!("Missing D3D11 device")))?;
            let context = context
                .ok_or_else(|| DxgiError::Permanent(anyhow!("Missing D3D11 immediate context")))?;

            let output1: IDXGIOutput1 = output
                .cast()
                .map_err(|e| DxgiError::Permanent(anyhow!("IDXGIOutput1 unavailable: {e}")))?;

            let duplication = unsafe { output1.DuplicateOutput(&device) }.map_err(|e| {
                let code = e.code();
                let err = anyhow!("IDXGIOutput1::DuplicateOutput failed: {e}");
                if code == DXGI_ERROR_UNSUPPORTED {
                    DxgiError::Permanent(err)
                } else if code == DXGI_ERROR_ACCESS_LOST || code == DXGI_ERROR_SESSION_DISCONNECTED
                {
                    DxgiError::AccessLost(err)
                } else {
                    DxgiError::Transient(err)
                }
            })?;

            let dup_desc = unsafe { duplication.GetDesc() };
            if dup_desc.Rotation != DXGI_MODE_ROTATION_IDENTITY {
                return Err(DxgiError::Permanent(anyhow!(
                    "Rotated DXGI output ({:?}); using GDI capture",
                    dup_desc.Rotation
                )));
            }

            Ok(Self {
                device,
                context,
                duplication,
                desktop_offset,
                staging: None,
                staging_dims: (0, 0),
                staging_format: DXGI_FORMAT_B8G8R8A8_UNORM,
                desktop_bgra: Vec::new(),
                desktop_dims: (0, 0),
                has_frame: false,
                cursor_pos: CursorPos::default(),
                cursor_shape: None,
                cursor_shape_buf: Vec::new(),
                saved_patch: Vec::new(),
            })
        }

        fn ensure_staging(
            &mut self,
            width: u32,
            height: u32,
            format: DXGI_FORMAT,
        ) -> std::result::Result<ID3D11Texture2D, DxgiError> {
            if self.staging_dims == (width, height)
                && self.staging_format == format
                && let Some(existing) = &self.staging
            {
                return Ok(existing.clone());
            }
            let desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
            };
            let mut staging = None;
            unsafe { self.device.CreateTexture2D(&desc, None, Some(&mut staging)) }.map_err(
                |e| DxgiError::Transient(anyhow!("CreateTexture2D staging failed: {e}")),
            )?;
            let staging = staging.ok_or_else(|| {
                DxgiError::Transient(anyhow!("CreateTexture2D returned null staging texture"))
            })?;
            self.staging = Some(staging.clone());
            self.staging_dims = (width, height);
            self.staging_format = format;
            Ok(staging)
        }

        fn update_pointer_shape(&mut self, required_bytes: u32) {
            if required_bytes == 0 || required_bytes > 4 * 1024 * 1024 {
                return;
            }
            self.cursor_shape_buf.resize(required_bytes as usize, 0);
            let mut written = 0u32;
            let mut info = DXGI_OUTDUPL_POINTER_SHAPE_INFO::default();
            let res = unsafe {
                self.duplication.GetFramePointerShape(
                    required_bytes,
                    self.cursor_shape_buf.as_mut_ptr().cast(),
                    &mut written,
                    &mut info,
                )
            };
            if res.is_err() || written == 0 {
                return;
            }
            let kind = match info.Type as i32 {
                t if t == DXGI_OUTDUPL_POINTER_SHAPE_TYPE_MONOCHROME.0 => {
                    CursorShapeKind::Monochrome
                }
                t if t == DXGI_OUTDUPL_POINTER_SHAPE_TYPE_COLOR.0 => CursorShapeKind::Color,
                t if t == DXGI_OUTDUPL_POINTER_SHAPE_TYPE_MASKED_COLOR.0 => {
                    CursorShapeKind::MaskedColor
                }
                _ => return,
            };
            let len = (written as usize).min(self.cursor_shape_buf.len());
            self.cursor_shape = Some(CursorShape {
                kind,
                width: info.Width,
                height: info.Height,
                pitch: info.Pitch,
                data: self.cursor_shape_buf[..len].to_vec(),
            });
        }

        fn capture(
            &mut self,
            encoder: &mut FrameEncoder,
            screen: Screen,
            banner: Option<&ActionBanner>,
            encoding: FrameEncoding,
        ) -> std::result::Result<CapturedFrame, DxgiError> {
            let max_attempts = if self.has_frame { 1 } else { 3 };
            let timeout_ms = if self.has_frame { 0 } else { 100 };

            for attempt in 0..max_attempts {
                let mut frame_info = DXGI_OUTDUPL_FRAME_INFO::default();
                let mut resource: Option<IDXGIResource> = None;
                let res = unsafe {
                    self.duplication
                        .AcquireNextFrame(timeout_ms, &mut frame_info, &mut resource)
                };
                match res {
                    Ok(()) => {
                        let _release_guard = ReleaseFrameGuard(self.duplication.clone());

                        if frame_info.LastMouseUpdateTime != 0 {
                            self.cursor_pos.visible = frame_info.PointerPosition.Visible.as_bool();
                            self.cursor_pos.x = frame_info.PointerPosition.Position.x;
                            self.cursor_pos.y = frame_info.PointerPosition.Position.y;
                        }
                        if frame_info.PointerShapeBufferSize > 0 {
                            self.update_pointer_shape(frame_info.PointerShapeBufferSize);
                        }

                        if frame_info.LastPresentTime != 0 || !self.has_frame {
                            let resource = resource.ok_or_else(|| {
                                DxgiError::Transient(anyhow!("DXGI frame missing desktop resource"))
                            })?;
                            let tex: ID3D11Texture2D = resource.cast().map_err(|e| {
                                DxgiError::Transient(anyhow!(
                                    "DXGI resource cast to ID3D11Texture2D failed: {e}"
                                ))
                            })?;
                            let mut tex_desc = D3D11_TEXTURE2D_DESC::default();
                            unsafe { tex.GetDesc(&mut tex_desc) };
                            if tex_desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM
                                && tex_desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
                            {
                                return Err(DxgiError::Permanent(anyhow!(
                                    "Unsupported DXGI desktop format {:?}",
                                    tex_desc.Format
                                )));
                            }

                            let staging = self.ensure_staging(
                                tex_desc.Width,
                                tex_desc.Height,
                                tex_desc.Format,
                            )?;
                            let staging_res: ID3D11Resource = staging.cast().map_err(|e| {
                                DxgiError::Transient(anyhow!("Staging cast failed: {e}"))
                            })?;
                            let src_res: ID3D11Resource = tex.cast().map_err(|e| {
                                DxgiError::Transient(anyhow!("Desktop texture cast failed: {e}"))
                            })?;

                            unsafe {
                                self.context.CopyResource(&staging_res, &src_res);
                            }
                            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                            unsafe {
                                self.context.Map(
                                    &staging_res,
                                    0,
                                    D3D11_MAP_READ,
                                    0,
                                    Some(&mut mapped),
                                )
                            }
                            .map_err(|e| {
                                DxgiError::Transient(anyhow!("D3D11 staging Map failed: {e}"))
                            })?;
                            let _unmap_guard = UnmapGuard {
                                context: &self.context,
                                resource: &staging_res,
                            };

                            if mapped.pData.is_null() {
                                return Err(DxgiError::Transient(anyhow!(
                                    "D3D11 staging Map returned null pointer"
                                )));
                            }
                            let row_pitch = mapped.RowPitch as usize;
                            let mapped_len = row_pitch.saturating_mul(tex_desc.Height as usize);
                            let mapped_bytes = unsafe {
                                slice::from_raw_parts(mapped.pData.cast::<u8>(), mapped_len)
                            };
                            copy_strided_bgra(
                                mapped_bytes,
                                row_pitch,
                                tex_desc.Width,
                                tex_desc.Height,
                                &mut self.desktop_bgra,
                            )
                            .map_err(DxgiError::Transient)?;
                            self.desktop_dims = (tex_desc.Width, tex_desc.Height);
                            self.has_frame = true;
                        }
                        break;
                    }
                    Err(e) if e.code() == DXGI_ERROR_WAIT_TIMEOUT => {
                        if self.has_frame {
                            break;
                        }
                        if attempt + 1 == max_attempts {
                            return Err(DxgiError::Transient(anyhow!(
                                "DXGI initial frame timed out"
                            )));
                        }
                    }
                    Err(e) => {
                        let code = e.code();
                        let err = anyhow!("DXGI AcquireNextFrame failed: {e}");
                        if code == DXGI_ERROR_ACCESS_LOST
                            || code == DXGI_ERROR_DEVICE_REMOVED
                            || code == DXGI_ERROR_DEVICE_RESET
                            || code == DXGI_ERROR_INVALID_CALL
                            || code == DXGI_ERROR_SESSION_DISCONNECTED
                        {
                            return Err(DxgiError::AccessLost(err));
                        }
                        return Err(DxgiError::Transient(err));
                    }
                }
            }

            if !self.has_frame {
                return Err(DxgiError::Transient(anyhow!(
                    "DXGI desktop frame unavailable"
                )));
            }

            let (w, h) = self.desktop_dims;
            let stride = w as usize * 4;
            let saved = if self.cursor_pos.visible
                && let Some(shape) = &self.cursor_shape
            {
                composite_dxgi_cursor(
                    &mut self.desktop_bgra,
                    w,
                    h,
                    shape,
                    self.cursor_pos.x,
                    self.cursor_pos.y,
                    &mut self.saved_patch,
                )
            } else {
                None
            };

            let encoded = encoder
                .encode_bgra_frame(&self.desktop_bgra, stride, w, h, screen, banner, encoding)
                .map_err(DxgiError::Transient);

            if let Some(rect) = saved {
                restore_patch(&mut self.desktop_bgra, w, rect, &self.saved_patch);
            }

            Ok(CapturedFrame {
                frame: encoded?,
                dimensions: (w, h),
                offset: self.desktop_offset,
            })
        }
    }

    /// Persistent GDI capture surface (memory DC + top-down 32-bit DIB section) with
    /// mouse cursor compositing via `GetCursorInfo` + `DrawIconEx`.
    struct GdiCapturer {
        mem_dc: HDC,
        dib: HBITMAP,
        prev_obj: HGDIOBJ,
        bits: *mut u8,
        byte_len: usize,
        dimensions: (u32, u32),
    }

    // SAFETY: `GdiCapturer` is stored inside a `Mutex` and never accessed concurrently
    // from multiple threads; GDI memory DCs and DIB sections are safe to use sequentially
    // across threads when externally synchronized.
    unsafe impl Send for GdiCapturer {}

    impl Drop for GdiCapturer {
        fn drop(&mut self) {
            self.release_surface();
        }
    }

    impl GdiCapturer {
        fn new() -> Self {
            Self {
                mem_dc: ptr::null_mut(),
                dib: ptr::null_mut(),
                prev_obj: ptr::null_mut(),
                bits: ptr::null_mut(),
                byte_len: 0,
                dimensions: (0, 0),
            }
        }

        fn release_surface(&mut self) {
            unsafe {
                if !self.mem_dc.is_null() {
                    if !self.prev_obj.is_null() {
                        SelectObject(self.mem_dc, self.prev_obj);
                        self.prev_obj = ptr::null_mut();
                    }
                    DeleteDC(self.mem_dc);
                    self.mem_dc = ptr::null_mut();
                }
                if !self.dib.is_null() {
                    DeleteObject(self.dib);
                    self.dib = ptr::null_mut();
                }
            }
            self.bits = ptr::null_mut();
            self.byte_len = 0;
            self.dimensions = (0, 0);
        }

        fn ensure_surface(&mut self, dimensions: (u32, u32)) -> Result<()> {
            let (width, height) = dimensions;
            ensure!(
                width > 0
                    && height > 0
                    && width <= i32::MAX as u32
                    && height <= i32::MAX as u32
                    && u64::from(width) * u64::from(height) <= MAX_CAPTURE_PIXELS,
                "Invalid GDI capture dimensions: {width}x{height}"
            );
            if !self.mem_dc.is_null() && self.dimensions == dimensions {
                return Ok(());
            }
            self.release_surface();
            let byte_len = width as usize * height as usize * 4;
            unsafe {
                let screen_dc = GetDC(ptr::null_mut());
                if screen_dc.is_null() {
                    return Err(anyhow!("GetDC failed for GDI capture"));
                }
                let _dc_guard = ScreenDcGuard(screen_dc);
                let mem_dc = CreateCompatibleDC(screen_dc);
                if mem_dc.is_null() {
                    return Err(anyhow!("CreateCompatibleDC failed for GDI capture"));
                }
                let bmi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: width as i32,
                        biHeight: -(height as i32),
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB,
                        ..zeroed()
                    },
                    bmiColors: [zeroed()],
                };
                let mut bits: *mut core::ffi::c_void = ptr::null_mut();
                let dib =
                    CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, ptr::null_mut(), 0);
                if dib.is_null() || bits.is_null() {
                    if !dib.is_null() {
                        DeleteObject(dib);
                    }
                    DeleteDC(mem_dc);
                    return Err(anyhow!("CreateDIBSection failed for GDI capture"));
                }
                let prev_obj = SelectObject(mem_dc, dib);
                if prev_obj.is_null() {
                    DeleteObject(dib);
                    DeleteDC(mem_dc);
                    return Err(anyhow!("SelectObject failed for GDI capture"));
                }
                self.mem_dc = mem_dc;
                self.dib = dib;
                self.prev_obj = prev_obj;
                self.bits = bits.cast::<u8>();
                self.byte_len = byte_len;
                self.dimensions = dimensions;
            }
            Ok(())
        }

        fn draw_cursor(&self, offset: (i32, i32), dimensions: (u32, u32)) {
            unsafe {
                let mut ci: CURSORINFO = zeroed();
                ci.cbSize = size_of::<CURSORINFO>() as u32;
                if GetCursorInfo(&mut ci) == 0
                    || (ci.flags & CURSOR_SHOWING) == 0
                    || ci.hCursor.is_null()
                {
                    return;
                }
                let mut icon_info: ICONINFO = zeroed();
                let hotspot = if GetIconInfo(ci.hCursor, &mut icon_info) != 0 {
                    let hs = (icon_info.xHotspot as i32, icon_info.yHotspot as i32);
                    if !icon_info.hbmMask.is_null() {
                        DeleteObject(icon_info.hbmMask);
                    }
                    if !icon_info.hbmColor.is_null() {
                        DeleteObject(icon_info.hbmColor);
                    }
                    hs
                } else {
                    (0, 0)
                };
                let Some((draw_x, draw_y)) = gdi_cursor_draw_pos(
                    (ci.ptScreenPos.x, ci.ptScreenPos.y),
                    hotspot,
                    offset,
                    dimensions,
                ) else {
                    return;
                };
                let _ = DrawIconEx(
                    self.mem_dc,
                    draw_x,
                    draw_y,
                    ci.hCursor,
                    0,
                    0,
                    0,
                    ptr::null_mut(),
                    DI_NORMAL,
                );
            }
        }

        fn capture(
            &mut self,
            target: MonitorTarget,
            encoder: &mut FrameEncoder,
            screen: Screen,
            banner: Option<&ActionBanner>,
            encoding: FrameEncoding,
        ) -> Result<CapturedFrame> {
            self.ensure_surface(target.dimensions)?;
            let (width, height) = target.dimensions;
            unsafe {
                let screen_dc = GetDC(ptr::null_mut());
                if screen_dc.is_null() {
                    return Err(anyhow!("GetDC failed for GDI capture"));
                }
                let _dc_guard = ScreenDcGuard(screen_dc);
                let ok = BitBlt(
                    self.mem_dc,
                    0,
                    0,
                    width as i32,
                    height as i32,
                    screen_dc,
                    target.offset.0,
                    target.offset.1,
                    SRCCOPY | CAPTUREBLT,
                );
                if ok == 0
                    && BitBlt(
                        self.mem_dc,
                        0,
                        0,
                        width as i32,
                        height as i32,
                        screen_dc,
                        target.offset.0,
                        target.offset.1,
                        SRCCOPY,
                    ) == 0
                {
                    return Err(anyhow!(
                        "GDI BitBlt failed: {}",
                        std::io::Error::last_os_error()
                    ));
                }
            }
            self.draw_cursor(target.offset, target.dimensions);
            unsafe {
                GdiFlush();
            }
            let bgra = unsafe { slice::from_raw_parts(self.bits, self.byte_len) };
            let frame = encoder.encode_bgra_frame(
                bgra,
                width as usize * 4,
                width,
                height,
                screen,
                banner,
                encoding,
            )?;
            Ok(CapturedFrame {
                frame,
                dimensions: target.dimensions,
                offset: target.offset,
            })
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ActiveBackend {
        None,
        Dxgi,
        Gdi,
        Xcap,
    }

    /// Persistent Windows capturer that prefers DXGI Desktop Duplication, falls back
    /// cleanly to persistent GDI (with cursor capture), and keeps `xcap` as a final safety net.
    pub(crate) struct WinCapturer {
        target: MonitorTarget,
        device_name: Option<String>,
        last_target_refresh: Option<Instant>,
        dxgi: Option<DxgiCapturer>,
        dxgi_policy: DxgiPolicy,
        gdi: GdiCapturer,
        encoder: FrameEncoder,
        active_backend: ActiveBackend,
    }

    const GDI_TARGET_REFRESH_INTERVAL: Duration = Duration::from_secs(2);

    impl WinCapturer {
        pub(crate) fn new(target: MonitorTarget, device_name: Option<String>) -> Self {
            Self {
                target,
                device_name,
                last_target_refresh: None,
                dxgi: None,
                dxgi_policy: DxgiPolicy::Active,
                gdi: GdiCapturer::new(),
                encoder: FrameEncoder::new(),
                active_backend: ActiveBackend::None,
            }
        }

        fn refresh_target(&mut self, now: Instant) {
            self.last_target_refresh = Some(now);
            if let Ok(monitors) = Monitor::list_windows_sync()
                && let Some(updated) =
                    reconcile_monitor_target(self.target, self.device_name.as_deref(), &monitors)
            {
                if updated.offset != self.target.offset
                    || updated.dimensions != self.target.dimensions
                {
                    // Display geometry changed (e.g. unrotated or resized); allow retrying DXGI.
                    self.dxgi_policy = DxgiPolicy::Active;
                }
                self.target = updated;
            }
        }

        fn note_backend(&mut self, backend: ActiveBackend) {
            if self.active_backend == backend {
                return;
            }
            self.active_backend = backend;
            match backend {
                ActiveBackend::Dxgi => {
                    println!("[WINDOWS] Capture backend: DXGI Desktop Duplication");
                }
                ActiveBackend::Gdi => {
                    let policy = if cfg!(feature = "gdi-only") {
                        " (forced)"
                    } else {
                        ""
                    };
                    println!("[WINDOWS] Capture backend: persistent GDI with cursor{policy}");
                }
                ActiveBackend::Xcap => {
                    println!("[WINDOWS] Capture backend: xcap fallback");
                }
                ActiveBackend::None => {}
            }
        }

        fn try_dxgi(
            &mut self,
            screen: Screen,
            banner: Option<&ActionBanner>,
            encoding: FrameEncoding,
            now: Instant,
        ) -> Result<CapturedFrame> {
            if self.dxgi.is_none() {
                match DxgiCapturer::open(self.target) {
                    Ok(capturer) => {
                        self.target.offset = capturer.desktop_offset;
                        self.dxgi = Some(capturer);
                    }
                    Err(DxgiError::Permanent(e)) => {
                        self.dxgi_policy.on_permanent_failure();
                        eprintln!(
                            "[WINDOWS] DXGI Desktop Duplication unavailable ({e:#}); using GDI capture"
                        );
                        return Err(e);
                    }
                    Err(err) => {
                        let e = err.into_anyhow();
                        self.dxgi_policy.on_transient_failure(now);
                        return Err(e);
                    }
                }
            }

            let result = self
                .dxgi
                .as_mut()
                .expect("DXGI capturer initialized")
                .capture(&mut self.encoder, screen, banner, encoding);

            match result {
                Ok(frame) => {
                    self.dxgi_policy.on_success();
                    Ok(frame)
                }
                Err(DxgiError::AccessLost(_)) => {
                    self.dxgi = None;
                    // Refresh monitor bounds in case a resolution/layout change triggered ACCESS_LOST.
                    self.refresh_target(now);
                    // Reopen once immediately to recover seamlessly from mode/focus transitions.
                    match DxgiCapturer::open(self.target) {
                        Ok(mut reopened) => {
                            self.target.offset = reopened.desktop_offset;
                            let retry =
                                reopened.capture(&mut self.encoder, screen, banner, encoding);
                            match retry {
                                Ok(frame) => {
                                    self.dxgi = Some(reopened);
                                    self.dxgi_policy.on_success();
                                    Ok(frame)
                                }
                                Err(DxgiError::Permanent(e)) => {
                                    self.dxgi_policy.on_permanent_failure();
                                    Err(e)
                                }
                                Err(err) => {
                                    self.dxgi_policy.on_transient_failure(now);
                                    Err(err.into_anyhow())
                                }
                            }
                        }
                        Err(DxgiError::Permanent(e)) => {
                            self.dxgi_policy.on_permanent_failure();
                            Err(e)
                        }
                        Err(err) => {
                            self.dxgi_policy.on_transient_failure(now);
                            Err(err.into_anyhow())
                        }
                    }
                }
                Err(DxgiError::Permanent(e)) => {
                    self.dxgi = None;
                    self.dxgi_policy.on_permanent_failure();
                    eprintln!(
                        "[WINDOWS] DXGI Desktop Duplication disabled ({e:#}); using GDI capture"
                    );
                    Err(e)
                }
                Err(DxgiError::Transient(e)) => {
                    self.dxgi_policy.on_transient_failure(now);
                    Err(e)
                }
            }
        }

        fn capture_xcap_fallback(
            &mut self,
            screen: Screen,
            banner: Option<&ActionBanner>,
            encoding: FrameEncoding,
        ) -> Result<CapturedFrame> {
            let (cx, cy) = self.target.center();
            let id = self.target.id;
            let xcap_monitor = xcap::Monitor::from_point(cx, cy)
                .ok()
                .or_else(|| {
                    xcap::Monitor::all().ok().and_then(|list| {
                        list.iter()
                            .find(|m| m.id().ok() == Some(id))
                            .or_else(|| list.iter().find(|m| m.is_primary().unwrap_or(false)))
                            .or_else(|| list.first())
                            .cloned()
                    })
                })
                .context("Windows monitor no longer available for capture")?;
            let image = xcap_monitor
                .capture_image()
                .context("xcap monitor capture failed")?;
            let dims = image.dimensions();
            if let (Ok(mx), Ok(my)) = (xcap_monitor.x(), xcap_monitor.y()) {
                self.target.offset = (mx, my);
            }
            self.target.dimensions = dims;
            let frame = prepare_frame_from_rgba(&image, screen, None, banner, encoding)?;
            Ok(CapturedFrame {
                frame,
                dimensions: dims,
                offset: self.target.offset,
            })
        }

        pub(crate) fn capture_frame(
            &mut self,
            screen: Screen,
            banner: Option<&ActionBanner>,
            encoding: FrameEncoding,
        ) -> Result<CapturedFrame> {
            let now = Instant::now();
            let mut dxgi_err = None;
            if !cfg!(feature = "gdi-only") && self.dxgi_policy.should_try_dxgi(now) {
                match self.try_dxgi(screen, banner, encoding, now) {
                    Ok(captured) => {
                        self.target.dimensions = captured.dimensions;
                        self.target.offset = captured.offset;
                        self.note_backend(ActiveBackend::Dxgi);
                        return Ok(captured);
                    }
                    Err(e) => dxgi_err = Some(e),
                }
            }

            if self
                .last_target_refresh
                .is_none_or(|t| now.duration_since(t) >= GDI_TARGET_REFRESH_INTERVAL)
            {
                self.refresh_target(now);
            }

            match self
                .gdi
                .capture(self.target, &mut self.encoder, screen, banner, encoding)
            {
                Ok(frame) => {
                    self.note_backend(ActiveBackend::Gdi);
                    Ok(frame)
                }
                Err(e) if cfg!(feature = "gdi-only") => {
                    Err(e.context("Forced GDI capture failed"))
                }
                Err(gdi_err) => match self.capture_xcap_fallback(screen, banner, encoding) {
                    Ok(frame) => {
                        self.note_backend(ActiveBackend::Xcap);
                        Ok(frame)
                    }
                    Err(xcap_err) => {
                        if let Some(dxgi_err) = dxgi_err {
                            Err(anyhow!(
                                "Windows capture failed via DXGI ({dxgi_err:#}), GDI ({gdi_err:#}), and xcap ({xcap_err:#})"
                            ))
                        } else {
                            Err(anyhow!(
                                "Windows capture failed via GDI ({gdi_err:#}) and xcap ({xcap_err:#})"
                            ))
                        }
                    }
                },
            }
        }
    }

    #[cfg(all(test, feature = "gdi-only"))]
    #[test]
    #[ignore = "requires a visible, nonblank Windows desktop"]
    fn gdi_desktop_smoke() -> Result<()> {
        let primary = Monitor::list_windows_sync()?
            .into_iter()
            .find(|m| m.is_primary)
            .context("No primary display")?;
        let (x, y, width, height) = primary.rect;
        let target = MonitorTarget {
            id: primary.id,
            offset: (x, y),
            dimensions: (width, height),
        };
        let mut capture = WinCapturer::new(target, Some(primary.device_name));
        let screen = crate::backend::capture::scale_screen(width, height)?;
        let mut minimum = 100.0_f64;
        for _ in 0..120 {
            let start = Instant::now();
            let frame = capture.capture_frame(screen, None, FrameEncoding::NativeRaw)?;
            assert!(capture.active_backend == ActiveBackend::Gdi);
            assert!(capture.dxgi.is_none());
            let VideoFrame::Raw { data, .. } = frame.frame else {
                anyhow::bail!("Expected native RGB frame");
            };
            let samples = data.chunks_exact(3).step_by(101);
            let count = samples.len();
            let lit = samples.filter(|rgb| rgb.iter().any(|&c| c > 16)).count();
            minimum = minimum.min(100.0 * lit as f64 / count as f64);
            ensure!(minimum > 1.0, "Nearly black frame on a lit desktop");
            std::thread::sleep(Duration::from_millis(100).saturating_sub(start.elapsed()));
        }
        println!("120 GDI frames, minimum non-dark pixels: {minimum:.1}%");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::capture::scale_screen;

    #[test]
    fn select_dxgi_output_matches_exact_rect_center_primary_and_first() {
        let outputs = [
            OutputCandidate {
                left: -1920,
                top: 0,
                right: 0,
                bottom: 1080,
            },
            OutputCandidate {
                left: 0,
                top: 0,
                right: 3840,
                bottom: 2160,
            },
        ];

        // Exact match on secondary monitor with negative offset.
        assert_eq!(
            select_dxgi_output(
                &outputs,
                MonitorTarget {
                    id: 1,
                    offset: (-1920, 0),
                    dimensions: (1920, 1080),
                }
            ),
            Some(0)
        );
        // Center-point fallback when dimensions differ slightly.
        assert_eq!(
            select_dxgi_output(
                &outputs,
                MonitorTarget {
                    id: 2,
                    offset: (100, 100),
                    dimensions: (1920, 1080),
                }
            ),
            Some(1)
        );
        // Primary (0, 0) fallback when target rect is completely outside.
        assert_eq!(
            select_dxgi_output(
                &outputs,
                MonitorTarget {
                    id: 3,
                    offset: (9000, 9000),
                    dimensions: (1920, 1080),
                }
            ),
            Some(1)
        );
        assert_eq!(
            select_dxgi_output(
                &[],
                MonitorTarget {
                    id: 0,
                    offset: (0, 0),
                    dimensions: (1920, 1080),
                }
            ),
            None
        );
    }

    #[test]
    fn clip_cursor_rect_handles_negative_edges_and_offscreen_positions() {
        // Partially off top-left edge.
        assert_eq!(
            clip_cursor_rect(100, 80, -4, -6, 16, 16),
            Some(ClippedRect {
                dst_x: 0,
                dst_y: 0,
                src_x: 4,
                src_y: 6,
                width: 12,
                height: 10,
            })
        );
        // Partially off bottom-right edge.
        assert_eq!(
            clip_cursor_rect(100, 80, 92, 74, 16, 16),
            Some(ClippedRect {
                dst_x: 92,
                dst_y: 74,
                src_x: 0,
                src_y: 0,
                width: 8,
                height: 6,
            })
        );
        // Completely offscreen.
        assert_eq!(clip_cursor_rect(100, 80, -16, 10, 16, 16), None);
        assert_eq!(clip_cursor_rect(100, 80, 100, 10, 16, 16), None);
        assert_eq!(clip_cursor_rect(100, 80, i32::MIN, 0, 16, 16), None);
    }

    #[test]
    fn composite_dxgi_monochrome_cursor_and_restore_patch() {
        let mut frame = vec![0u8; 8 * 8 * 4];
        for px in frame.as_chunks_mut::<4>().0 {
            *px = [100, 150, 200, 255];
        }
        let original = frame.clone();

        // 4x2 visible monochrome cursor (total height = 4: 2 rows AND + 2 rows XOR).
        // Row 0: (0,0)=black (AND=0,XOR=0), (1,0)=white (AND=0,XOR=1),
        //        (2,0)=transparent (AND=1,XOR=0), (3,0)=invert (AND=1,XOR=1)
        let shape = CursorShape {
            kind: CursorShapeKind::Monochrome,
            width: 4,
            height: 4,
            pitch: 1,
            data: vec![
                0b0011_0000, // AND row 0
                0b1111_0000, // AND row 1 (all transparent)
                0b0101_0000, // XOR row 0
                0b0000_0000, // XOR row 1
            ],
        };
        let mut patch = Vec::new();
        let rect = composite_dxgi_cursor(&mut frame, 8, 8, &shape, 2, 3, &mut patch).unwrap();
        assert_eq!(
            rect,
            ClippedRect {
                dst_x: 2,
                dst_y: 3,
                src_x: 0,
                src_y: 0,
                width: 4,
                height: 2,
            }
        );

        let pixel = |buf: &[u8], x: usize, y: usize| {
            let i = (y * 8 + x) * 4;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        };
        assert_eq!(pixel(&frame, 2, 3), [0, 0, 0, 255]); // black
        assert_eq!(pixel(&frame, 3, 3), [255, 255, 255, 255]); // white
        assert_eq!(pixel(&frame, 4, 3), [100, 150, 200, 255]); // transparent
        assert_eq!(pixel(&frame, 5, 3), [155, 105, 55, 255]); // inverted
        assert_eq!(pixel(&frame, 2, 4), [100, 150, 200, 255]); // row 1 transparent

        restore_patch(&mut frame, 8, rect, &patch);
        assert_eq!(frame, original);
    }

    #[test]
    fn composite_dxgi_color_and_masked_color_cursors() {
        let mut frame = vec![0u8; 4 * 4 * 4];
        for px in frame.as_chunks_mut::<4>().0 {
            *px = [40, 80, 120, 255];
        }
        let original = frame.clone();

        // 2x1 color cursor: opaque green + 50% red (BGRA).
        let color = CursorShape {
            kind: CursorShapeKind::Color,
            width: 2,
            height: 1,
            pitch: 8,
            data: vec![0, 255, 0, 255, 0, 0, 255, 128],
        };
        let mut patch = Vec::new();
        let rect = composite_dxgi_cursor(&mut frame, 4, 4, &color, 1, 1, &mut patch).unwrap();
        let p0 = &frame[(4 + 1) * 4..(4 + 2) * 4];
        let p1 = &frame[(4 + 2) * 4..(4 + 3) * 4];
        assert_eq!(p0, &[0, 255, 0, 255]);
        assert!(p1[2] > 180 && p1[0] < 25 && p1[3] == 255);
        restore_patch(&mut frame, 4, rect, &patch);
        assert_eq!(frame, original);

        // 2x1 masked color cursor: mask=0 opaque copy, mask=0xFF XOR with 0xFF (invert).
        let masked = CursorShape {
            kind: CursorShapeKind::MaskedColor,
            width: 2,
            height: 1,
            pitch: 8,
            data: vec![10, 20, 30, 0, 0xff, 0xff, 0xff, 0xff],
        };
        let rect = composite_dxgi_cursor(&mut frame, 4, 4, &masked, 0, 0, &mut patch).unwrap();
        assert_eq!(&frame[0..4], &[10, 20, 30, 255]);
        assert_eq!(&frame[4..8], &[40 ^ 0xff, 80 ^ 0xff, 120 ^ 0xff, 255]);
        restore_patch(&mut frame, 4, rect, &patch);
        assert_eq!(frame, original);
    }

    #[test]
    fn gdi_cursor_draw_pos_applies_offset_hotspot_and_bounds() {
        assert_eq!(
            gdi_cursor_draw_pos((100, 200), (4, 8), (0, 0), (1920, 1080)),
            Some((96, 192))
        );
        // Secondary monitor to the left of primary.
        assert_eq!(
            gdi_cursor_draw_pos((-500, 300), (10, 10), (-1920, 0), (1920, 1080)),
            Some((1410, 290))
        );
        // Cursor far on another monitor is skipped.
        assert_eq!(
            gdi_cursor_draw_pos((3000, 300), (0, 0), (0, 0), (1920, 1080)),
            None
        );
    }

    #[test]
    fn copy_strided_bgra_strips_row_padding() -> Result<()> {
        // 2x2 BGRA with stride=12 (4 bytes padding per row).
        let src = vec![
            1, 2, 3, 255, 4, 5, 6, 255, 99, 99, 99, 99, // row 0 + padding
            7, 8, 9, 255, 10, 11, 12, 255, 88, 88, 88, 88, // row 1 + padding
        ];
        let mut dst = Vec::new();
        copy_strided_bgra(&src, 12, 2, 2, &mut dst)?;
        assert_eq!(
            dst,
            vec![1, 2, 3, 255, 4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255]
        );
        Ok(())
    }

    #[test]
    fn frame_encoder_swizzles_bgra_resamples_and_encodes_jpeg() -> Result<()> {
        let mut encoder = FrameEncoder::new();
        let screen = scale_screen(640, 360)?;

        // Solid BGRA color: B=20, G=120, R=240, A=255 with extra stride padding.
        let (src_w, src_h) = (640u32, 360u32);
        let stride = src_w as usize * 4 + 16;
        let mut bgra = vec![0u8; stride * src_h as usize];
        for y in 0..src_h as usize {
            for x in 0..src_w as usize {
                let off = y * stride + x * 4;
                bgra[off] = 20;
                bgra[off + 1] = 120;
                bgra[off + 2] = 240;
                bgra[off + 3] = 255;
            }
        }

        // Direct 1:1 path preserves exact RGB swizzle.
        let same = encoder.resample_bgra_to_rgb(&bgra, stride, src_w, src_h, src_w, src_h)?;
        assert_eq!(same.get_pixel(10, 10).0, [240, 120, 20]);

        // Bilinear resized path preserves solid color and produces valid JPEG.
        let jpeg = encoder.encode_bgra(&bgra, stride, src_w, src_h, screen, None)?;
        assert!(jpeg.starts_with(&[0xff, 0xd8]));
        let decoded = image::load_from_memory(&jpeg)?.into_rgb8();
        assert_eq!(decoded.dimensions(), (screen.width, screen.height));
        let center = decoded.get_pixel(screen.width / 2, screen.height / 2).0;
        assert!(center[0] > 225 && (center[1] as i32 - 120).abs() < 15 && center[2] < 35);

        // Changing stride with the same source/destination dimensions still decodes accurately.
        let tight_stride = src_w as usize * 4;
        let mut tight_bgra = vec![0u8; tight_stride * src_h as usize];
        for px in tight_bgra.as_chunks_mut::<4>().0 {
            *px = [220, 40, 10, 255];
        }
        let tight_rgb = encoder.resample_bgra_to_rgb(
            &tight_bgra,
            tight_stride,
            src_w,
            src_h,
            screen.width,
            screen.height,
        )?;
        assert_eq!(
            tight_rgb.get_pixel(screen.width / 2, screen.height / 2).0,
            [10, 40, 220]
        );
        Ok(())
    }

    #[test]
    fn dxgi_policy_handles_cooldown_recovery_and_permanent_fallback() {
        let t0 = Instant::now();
        let mut policy = DxgiPolicy::Active;
        assert!(policy.should_try_dxgi(t0));

        policy.on_transient_failure(t0);
        assert!(!policy.should_try_dxgi(t0 + Duration::from_secs(1)));
        assert!(policy.should_try_dxgi(t0 + DXGI_RETRY_COOLDOWN));

        policy.on_success();
        assert_eq!(policy, DxgiPolicy::Active);

        policy.on_permanent_failure();
        assert!(!policy.should_try_dxgi(t0 + Duration::from_secs(3600)));
    }

    #[test]
    fn frame_encoder_emits_native_raw_rgb_without_jpeg_roundtrip() -> Result<()> {
        let mut encoder = FrameEncoder::new();
        let screen = scale_screen(640, 360)?;
        let (src_w, src_h) = (640u32, 360u32);
        let stride = src_w as usize * 4;
        let mut bgra = vec![0u8; stride * src_h as usize];
        for px in bgra.as_chunks_mut::<4>().0 {
            *px = [30, 140, 250, 255]; // B=30, G=140, R=250
        }

        let frame = encoder.encode_bgra_frame(
            &bgra,
            stride,
            src_w,
            src_h,
            screen,
            None,
            FrameEncoding::NativeRaw,
        )?;
        match frame {
            VideoFrame::Raw {
                format: crate::frame::RawPixelFormat::Rgb24,
                width,
                height,
                data,
            } => {
                assert_eq!((width, height), (screen.width, screen.height));
                assert_eq!(data.len(), (width * height * 3) as usize);
                // Exact RGB without JPEG lossy compression.
                assert_eq!(&data[0..3], &[250, 140, 30]);
            }
            other => panic!("expected Raw Rgb24 frame, got {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn reconcile_monitor_target_tracks_device_resize_and_disconnect() {
        let original = MonitorTarget {
            id: 102,
            offset: (-1920, 0),
            dimensions: (1920, 1080),
        };
        let moved_and_resized = vec![
            WindowsMonitorInfo {
                index: 1,
                id: 101,
                device_name: r"\\.\DISPLAY1".into(),
                friendly_name: "Primary".into(),
                rect: (0, 0, 3840, 2160),
                scale_percent: 150,
                is_primary: true,
            },
            WindowsMonitorInfo {
                index: 2,
                id: 202,
                device_name: r"\\.\DISPLAY2".into(),
                friendly_name: "Secondary".into(),
                rect: (-2560, 360, 2560, 1440),
                scale_percent: 125,
                is_primary: false,
            },
        ];

        // Matches by device name even when HMONITOR id and rect both changed.
        let updated =
            reconcile_monitor_target(original, Some(r"\\.\DISPLAY2"), &moved_and_resized).unwrap();
        assert_eq!(
            updated,
            MonitorTarget {
                id: 202,
                offset: (-2560, 360),
                dimensions: (2560, 1440),
            }
        );

        // Falls back to primary if the tracked display is disconnected.
        let primary_only = vec![moved_and_resized[0].clone()];
        let fallback =
            reconcile_monitor_target(original, Some(r"\\.\DISPLAY2"), &primary_only).unwrap();
        assert_eq!(
            fallback,
            MonitorTarget {
                id: 101,
                offset: (0, 0),
                dimensions: (3840, 2160),
            }
        );
    }
}
