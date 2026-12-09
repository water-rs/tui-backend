//! Offscreen CPU rasterizer for a [`ratatui::buffer::Buffer`].
//!
//! Renders the terminal cell grid onto an RGBA pixel surface using Cherenkov's
//! CPU raster engine (`Engine<Raster>`) and `waterui-text`'s system font
//! collection. Block elements (`▀`, `▄`, `█`, `░`..`▓`, etc.) and box-drawing
//! lines are drawn directly as exact cell-aligned geometry so gradients, GPU
//! half-block surfaces, dividers, scrollbars, and borders connect with zero
//! subpixel seams; all other Unicode graphemes shape through `FontCollection`
//! with monospace primary selection and system fallback.

use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use ratatui::buffer::Buffer;
use ratatui::style::{Color as TuiColor, Modifier};
use unicode_width::UnicodeWidthStr as _;
use waterui_backend_core::offscreen::{CaptureColor, CapturedFrame, HdrFrame};
use waterui_capture::view_renderer::RenderResult;
use waterui_core::layout::Size;
use waterui_graphics::backend::cherenkov::{
    Engine, Font, FontSource, FrameTime, Offscreen, OffscreenFormat, Surface, TextLayoutBuilder,
    TextRun, TextSynthesis, draw_text,
};
use waterui_graphics::backend::cherenkov_cpu::{Raster, RasterConfig};
use waterui_graphics::backend::draw::kurbo::{Point, Rect};
use waterui_graphics::backend::draw::{Color as DrawColor, Draw, Glyph, Paint, Srgb, WorkingColor};
use waterui_graphics::offscreen::OffscreenImage;
use waterui_text::{
    FontCollection, FontFamilyName, FontSlant, GenericFontFamily, ShapeRequest, ShapedGlyph,
};

use crate::style::Theme;

/// Logical width of one terminal cell in points.
pub const CELL_WIDTH_PT: f32 = 8.0;

/// Logical height of one terminal cell in points.
pub const CELL_HEIGHT_PT: f32 = 16.0;

/// Pixel and cell geometry derived from a [`Size`] and display scale factor.
#[derive(Debug, Clone, Copy)]
pub struct GridGeometry {
    /// Output surface width in pixels.
    pub px_width: u32,
    /// Output surface height in pixels.
    pub px_height: u32,
    /// Terminal viewport width in columns.
    pub cols: u16,
    /// Terminal viewport height in rows.
    pub rows: u16,
    /// Width of one terminal cell in pixels.
    pub cell_w_px: f32,
    /// Height of one terminal cell in pixels.
    pub cell_h_px: f32,
    /// Horizontal centering offset of the cell grid in pixels.
    pub origin_x: f32,
    /// Vertical centering offset of the cell grid in pixels.
    pub origin_y: f32,
    /// Display scale factor (pixels per logical point).
    pub scale: f32,
}

impl GridGeometry {
    /// Computes output pixel dimensions and cell grid size from a logical
    /// point size and scale factor.
    #[must_use]
    pub fn from_request(size: Size, scale: f32) -> Self {
        let scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        let px_width = (size.width.max(1.0) * scale).round().max(1.0) as u32;
        let px_height = (size.height.max(1.0) * scale).round().max(1.0) as u32;
        let cell_w_px = (CELL_WIDTH_PT * scale).max(1.0);
        let cell_h_px = (CELL_HEIGHT_PT * scale).max(1.0);
        let cols = ((px_width as f32 / cell_w_px)
            .floor()
            .clamp(1.0, f32::from(u16::MAX))) as u16;
        let rows = ((px_height as f32 / cell_h_px)
            .floor()
            .clamp(1.0, f32::from(u16::MAX))) as u16;
        let origin_x = ((px_width as f32 - f32::from(cols) * cell_w_px) * 0.5)
            .floor()
            .max(0.0);
        let origin_y = ((px_height as f32 - f32::from(rows) * cell_h_px) * 0.5)
            .floor()
            .max(0.0);
        Self {
            px_width,
            px_height,
            cols,
            rows,
            cell_w_px,
            cell_h_px,
            origin_x,
            origin_y,
            scale,
        }
    }

    /// Maps logical point coordinates from an input event into a terminal cell.
    #[must_use]
    pub fn point_to_cell(self, x_pt: f32, y_pt: f32) -> (u16, u16) {
        let x_px = x_pt * self.scale - self.origin_x;
        let y_px = y_pt * self.scale - self.origin_y;
        let col = (x_px / self.cell_w_px)
            .floor()
            .clamp(0.0, f32::from(self.cols.saturating_sub(1))) as u16;
        let row = (y_px / self.cell_h_px)
            .floor()
            .clamp(0.0, f32::from(self.rows.saturating_sub(1))) as u16;
        (col, row)
    }
}

/// Cached shaped run for one grapheme and style pair.
struct CachedRun {
    font: Font,
    size: f32,
    coords: Arc<[i16]>,
    glyphs: Arc<[Glyph]>,
    synthesis: TextSynthesis,
}

/// Cached shaping outcome for one grapheme at a fixed font size.
struct CachedGrapheme {
    width: f32,
    runs: Vec<CachedRun>,
}

/// Retains a Cherenkov CPU raster engine, offscreen surface, font cache, and
/// grapheme shaping cache for rendering terminal buffers to pixels.
pub struct BufferRasterizer {
    engine: Rc<Engine<Raster>>,
    surface: Surface<Raster>,
    fonts: FontCollection,
    registered_fonts: HashMap<(usize, u32), Font>,
    grapheme_cache: HashMap<(String, bool, bool), CachedGrapheme>,
    geometry: GridGeometry,
    font_size: f32,
}

impl BufferRasterizer {
    /// Creates a rasterizer targeting `geometry` with system/installed `fonts`.
    ///
    /// # Errors
    /// Returns an error string when the CPU raster engine or offscreen surface
    /// cannot be initialized.
    pub fn new(geometry: GridGeometry, fonts: FontCollection) -> Result<Self, String> {
        let engine =
            Rc::new(Engine::<Raster>::new(RasterConfig::default()).map_err(|e| e.to_string())?);
        let surface = engine
            .surface(
                Offscreen::new(
                    (geometry.px_width, geometry.px_height),
                    OffscreenFormat::LinearF16,
                ),
                || {},
            )
            .map_err(|e| e.to_string())?;
        let font_size = (geometry.cell_h_px * 0.78).max(4.0);
        Ok(Self {
            engine,
            surface,
            fonts,
            registered_fonts: HashMap::new(),
            grapheme_cache: HashMap::new(),
            geometry,
            font_size,
        })
    }

    /// The output geometry this rasterizer targets.
    #[must_use]
    pub const fn geometry(&self) -> GridGeometry {
        self.geometry
    }

    /// Rasterizes `buffer` into a [`CapturedFrame`] matching `color`.
    ///
    /// # Errors
    /// Returns an error string if rendering or readback fails.
    pub fn rasterize(
        &mut self,
        buffer: &Buffer,
        theme: &Theme,
        color: CaptureColor,
    ) -> Result<CapturedFrame, String> {
        let geom = self.geometry;
        let bg_default = tui_color_to_working(theme.background, WorkingColor::BLACK);
        let fg_default = tui_color_to_working(theme.foreground, WorkingColor::WHITE);

        // Pre-shape every non-geometric grapheme present in this frame so the
        // `surface.record` closure only borrows immutable cached data.
        let area = buffer.area;
        for row in area.top()..area.bottom() {
            for col in area.left()..area.right() {
                let Some(cell) = buffer.cell((col, row)) else {
                    continue;
                };
                let sym = cell.symbol();
                if sym.is_empty() || sym == " " || sym == "\u{0}" || is_geometric_symbol(sym) {
                    continue;
                }
                let bold = cell.modifier.contains(Modifier::BOLD);
                let italic = cell.modifier.contains(Modifier::ITALIC);
                self.ensure_shaped(sym, bold, italic);
            }
        }

        let baseline = geom.cell_h_px * 0.78;
        let deco_thickness = geom.scale.max(1.0);
        let underline_y = geom.cell_h_px * 0.88;
        let strike_y = geom.cell_h_px * 0.52;
        let grapheme_cache = &self.grapheme_cache;

        let content = self.surface.record(|recorder| {
            // Fill the full canvas with the terminal background color.
            recorder.fill(
                Rect::new(
                    0.0,
                    0.0,
                    f64::from(geom.px_width),
                    f64::from(geom.px_height),
                ),
                Paint::from(bg_default),
            );

            // Pass 1: cell backgrounds.
            for row in area.top()..area.bottom() {
                let y0 = f64::from(geom.origin_y + f32::from(row) * geom.cell_h_px);
                let y1 = f64::from(geom.origin_y + f32::from(row + 1) * geom.cell_h_px);
                for col in area.left()..area.right() {
                    let Some(cell) = buffer.cell((col, row)) else {
                        continue;
                    };
                    let (_, bg) = resolve_cell_colors(cell, fg_default, bg_default);
                    if bg != bg_default {
                        let x0 = f64::from(geom.origin_x + f32::from(col) * geom.cell_w_px);
                        let x1 = f64::from(geom.origin_x + f32::from(col + 1) * geom.cell_w_px);
                        recorder.fill(Rect::new(x0, y0, x1, y1), Paint::from(bg));
                    }
                }
            }

            // Pass 2: geometric symbols, shaped text glyphs, and decorations.
            for row in area.top()..area.bottom() {
                let y0 = f64::from(geom.origin_y + f32::from(row) * geom.cell_h_px);
                let y1 = f64::from(geom.origin_y + f32::from(row + 1) * geom.cell_h_px);
                let mut col = area.left();
                while col < area.right() {
                    let Some(cell) = buffer.cell((col, row)) else {
                        col += 1;
                        continue;
                    };
                    let (fg, _bg) = resolve_cell_colors(cell, fg_default, bg_default);
                    let sym = cell.symbol();
                    let span_cols = sym.width().max(1) as u16;
                    let x0 = f64::from(geom.origin_x + f32::from(col) * geom.cell_w_px);
                    let x1 = f64::from(
                        geom.origin_x + f32::from(col.saturating_add(span_cols)) * geom.cell_w_px,
                    );
                    let cell_rect = Rect::new(x0, y0, x1, y1);

                    if !sym.is_empty()
                        && sym != " "
                        && sym != "\u{0}"
                        && !draw_geometric_symbol(recorder, sym, cell_rect, fg, geom.scale)
                    {
                        let bold = cell.modifier.contains(Modifier::BOLD);
                        let italic = cell.modifier.contains(Modifier::ITALIC);
                        if let Some(cached) = grapheme_cache.get(&(sym.to_owned(), bold, italic))
                            && !cached.runs.is_empty()
                        {
                            let cell_span_w = f32::from(span_cols) * geom.cell_w_px;
                            let dx = ((cell_span_w - cached.width) * 0.5).max(0.0);
                            let mut builder = TextLayoutBuilder::new();
                            builder.line(|line| {
                                for run in &cached.runs {
                                    line.glyph_run(TextRun {
                                        font: run.font.clone(),
                                        size: run.size,
                                        coords: Arc::clone(&run.coords),
                                        glyphs: Arc::clone(&run.glyphs),
                                        synthesis: run.synthesis,
                                        paint: Paint::from(fg),
                                    });
                                }
                            });
                            let layout = builder.build();
                            draw_text(
                                recorder,
                                &layout,
                                Point::new(x0 + f64::from(dx), y0 + f64::from(baseline)),
                            );
                        }
                    }

                    if cell.modifier.contains(Modifier::UNDERLINED) {
                        let uy = y0 + f64::from(underline_y);
                        recorder.fill(
                            Rect::new(x0, uy, x1, uy + f64::from(deco_thickness)),
                            Paint::from(fg),
                        );
                    }
                    if cell.modifier.contains(Modifier::CROSSED_OUT) {
                        let sy = y0 + f64::from(strike_y);
                        recorder.fill(
                            Rect::new(x0, sy, x1, sy + f64::from(deco_thickness)),
                            Paint::from(fg),
                        );
                    }
                    col = col.saturating_add(span_cols);
                }
            }
        });

        self.surface.update(|tx| {
            tx[self.surface.root()].content(content);
        });
        self.engine.wait_pending_shaders();
        self.engine
            .render(FrameTime::now())
            .map_err(|e| e.to_string())?;
        let readback = self.surface.readback().map_err(|e| e.to_string())?;

        match color {
            CaptureColor::SdrSrgb | CaptureColor::SdrDisplayP3 => {
                let image = OffscreenImage::from_readback(&readback);
                Ok(CapturedFrame::Sdr(RenderResult::new(
                    image.premultiplied_rgba8(),
                    image.width(),
                    image.height(),
                )))
            }
            CaptureColor::HdrDisplayP3 => {
                let mut rgba = Vec::with_capacity(readback.pixels.len() * 4);
                for pixel in &readback.pixels {
                    rgba.extend_from_slice(pixel);
                }
                Ok(CapturedFrame::Hdr(HdrFrame::new(
                    readback.width,
                    readback.height,
                    rgba,
                    1.0,
                )))
            }
        }
    }

    fn ensure_shaped(&mut self, sym: &str, bold: bool, italic: bool) {
        let key = (sym.to_owned(), bold, italic);
        if self.grapheme_cache.contains_key(&key) {
            return;
        }
        let request = ShapeRequest::new(sym, self.font_size)
            .family(FontFamilyName::Generic(GenericFontFamily::Monospace))
            .weight(if bold { 700.0 } else { 400.0 })
            .slant(if italic {
                FontSlant::Italic
            } else {
                FontSlant::Normal
            });
        let shaped = self.fonts.shape_request(&request);
        let mut runs = Vec::with_capacity(shaped.runs().len());
        for run in shaped.runs() {
            let face = run.font();
            let font_key = (face.bytes().id(), face.index());
            let font = if let Some(existing) = self.registered_fonts.get(&font_key) {
                existing.clone()
            } else {
                let bytes = face.bytes();
                let source = FontSource {
                    data: Arc::<[u8]>::from(bytes.as_ref()),
                    index: face.index(),
                };
                let Ok(registered) = self.engine.font(source) else {
                    continue;
                };
                self.registered_fonts.insert(font_key, registered.clone());
                registered
            };
            let glyphs: Arc<[Glyph]> = run
                .glyphs()
                .iter()
                .map(|g: &ShapedGlyph| Glyph {
                    id: g.id,
                    x: g.x,
                    y: g.y,
                    transform: None,
                })
                .collect();
            let synthesis = TextSynthesis {
                skew: run.synthesis().skew,
                embolden: run.synthesis().embolden,
            };
            runs.push(CachedRun {
                font,
                size: run.font_size(),
                coords: Arc::clone(run.coords()),
                glyphs,
                synthesis,
            });
        }
        self.grapheme_cache.insert(
            key,
            CachedGrapheme {
                width: shaped.width(),
                runs,
            },
        );
    }
}

fn resolve_cell_colors(
    cell: &ratatui::buffer::Cell,
    fg_default: WorkingColor,
    bg_default: WorkingColor,
) -> (WorkingColor, WorkingColor) {
    let mut fg = tui_color_to_working(cell.fg, fg_default);
    let mut bg = tui_color_to_working(cell.bg, bg_default);
    if cell.modifier.contains(Modifier::REVERSED) {
        core::mem::swap(&mut fg, &mut bg);
    }
    if cell.modifier.contains(Modifier::DIM) {
        fg = fg.with_alpha(fg.components[3] * 0.55);
    }
    (fg, bg)
}

fn srgb_u8(r: u8, g: u8, b: u8) -> WorkingColor {
    DrawColor::<Srgb>::new([
        f32::from(r) / 255.0,
        f32::from(g) / 255.0,
        f32::from(b) / 255.0,
        1.0,
    ])
    .to_working()
}

fn tui_color_to_working(color: TuiColor, fallback: WorkingColor) -> WorkingColor {
    match color {
        TuiColor::Reset => fallback,
        TuiColor::Rgb(r, g, b) => srgb_u8(r, g, b),
        TuiColor::Black => srgb_u8(20, 20, 24),
        TuiColor::Red => srgb_u8(215, 75, 75),
        TuiColor::Green => srgb_u8(75, 190, 110),
        TuiColor::Yellow => srgb_u8(225, 185, 75),
        TuiColor::Blue => srgb_u8(80, 145, 240),
        TuiColor::Magenta => srgb_u8(190, 110, 225),
        TuiColor::Cyan => srgb_u8(70, 195, 210),
        TuiColor::Gray => srgb_u8(185, 190, 198),
        TuiColor::DarkGray => srgb_u8(110, 115, 125),
        TuiColor::LightRed => srgb_u8(245, 115, 115),
        TuiColor::LightGreen => srgb_u8(115, 225, 145),
        TuiColor::LightYellow => srgb_u8(248, 220, 120),
        TuiColor::LightBlue => srgb_u8(125, 180, 252),
        TuiColor::LightMagenta => srgb_u8(220, 150, 250),
        TuiColor::LightCyan => srgb_u8(120, 228, 240),
        TuiColor::White => srgb_u8(245, 246, 250),
        TuiColor::Indexed(index) => xterm_256(index),
    }
}

fn xterm_256(index: u8) -> WorkingColor {
    const ANSI_16: [[u8; 3]; 16] = [
        [20, 20, 24],
        [215, 75, 75],
        [75, 190, 110],
        [225, 185, 75],
        [80, 145, 240],
        [190, 110, 225],
        [70, 195, 210],
        [185, 190, 198],
        [110, 115, 125],
        [245, 115, 115],
        [115, 225, 145],
        [248, 220, 120],
        [125, 180, 252],
        [220, 150, 250],
        [120, 228, 240],
        [245, 246, 250],
    ];
    if index < 16 {
        let [r, g, b] = ANSI_16[usize::from(index)];
        return srgb_u8(r, g, b);
    }
    if index >= 232 {
        let gray = 8 + (index - 232) * 10;
        return srgb_u8(gray, gray, gray);
    }
    let idx = index - 16;
    let r = idx / 36;
    let g = (idx % 36) / 6;
    let b = idx % 6;
    let level = |v: u8| if v == 0 { 0 } else { 55 + v * 40 };
    srgb_u8(level(r), level(g), level(b))
}

fn single_char(sym: &str) -> Option<char> {
    let mut chars = sym.chars();
    let ch = chars.next()?;
    chars.next().is_none().then_some(ch)
}

fn is_geometric_symbol(sym: &str) -> bool {
    let Some(ch) = single_char(sym) else {
        return false;
    };
    matches!(
        ch,
        '▀' | '▁'
            | '▂'
            | '▃'
            | '▄'
            | '▅'
            | '▆'
            | '▇'
            | '█'
            | '▉'
            | '▊'
            | '▋'
            | '▌'
            | '▍'
            | '▎'
            | '▏'
            | '▐'
            | '░'
            | '▒'
            | '▓'
            | '─'
            | '━'
            | '│'
            | '┃'
            | '┌'
            | '┐'
            | '└'
            | '┘'
            | '├'
            | '┤'
            | '┬'
            | '┴'
            | '┼'
            | '╭'
            | '╮'
            | '╰'
            | '╯'
            | '═'
            | '║'
            | '╔'
            | '╗'
            | '╚'
            | '╝'
            | '╠'
            | '╣'
            | '╦'
            | '╩'
            | '╬'
    )
}

/// Draws exact pixel-aligned block elements and box-drawing glyphs. Returns
/// `true` if `sym` was drawn geometrically.
fn draw_geometric_symbol<D>(
    draw: &mut D,
    sym: &str,
    rect: Rect,
    fg: WorkingColor,
    scale: f32,
) -> bool
where
    D: Draw,
    D::Value<Rect>: From<Rect>,
    D::Value<Paint>: From<Paint>,
{
    let Some(ch) = single_char(sym) else {
        return false;
    };
    let w = rect.width();
    let h = rect.height();
    let mid_x = rect.x0 + w * 0.5;
    let mid_y = rect.y0 + h * 0.5;
    let paint = Paint::from(fg);

    // Block elements.
    match ch {
        '▀' => {
            draw.fill(Rect::new(rect.x0, rect.y0, rect.x1, mid_y), paint);
            return true;
        }
        '▄' => {
            draw.fill(Rect::new(rect.x0, mid_y, rect.x1, rect.y1), paint);
            return true;
        }
        '█' => {
            draw.fill(rect, paint);
            return true;
        }
        '▌' => {
            draw.fill(Rect::new(rect.x0, rect.y0, mid_x, rect.y1), paint);
            return true;
        }
        '▐' => {
            draw.fill(Rect::new(mid_x, rect.y0, rect.x1, rect.y1), paint);
            return true;
        }
        '▁'..='▇' => {
            let eighths = f64::from((ch as u32) - ('▁' as u32) + 1) / 8.0;
            let top = rect.y1 - h * eighths;
            draw.fill(Rect::new(rect.x0, top, rect.x1, rect.y1), paint);
            return true;
        }
        '▉' | '▊' | '▋' | '▍' | '▎' | '▏' => {
            let eighths = match ch {
                '▉' => 7.0 / 8.0,
                '▊' => 6.0 / 8.0,
                '▋' => 5.0 / 8.0,
                '▍' => 3.0 / 8.0,
                '▎' => 2.0 / 8.0,
                _ => 1.0 / 8.0,
            };
            draw.fill(
                Rect::new(rect.x0, rect.y0, rect.x0 + w * eighths, rect.y1),
                paint,
            );
            return true;
        }
        '░' | '▒' | '▓' => {
            let factor = match ch {
                '░' => 0.25,
                '▒' => 0.50,
                _ => 0.75,
            };
            draw.fill(rect, Paint::from(fg.with_alpha(fg.components[3] * factor)));
            return true;
        }
        _ => {}
    }

    // Box drawing lines (up, right, down, left) with stroke thickness.
    let light = f64::from(scale.max(1.0));
    let heavy = f64::from((scale * 2.0).max(2.0));

    let arms: Option<(f64, f64, f64, f64)> = match ch {
        '─' => Some((0.0, light, 0.0, light)),
        '━' => Some((0.0, heavy, 0.0, heavy)),
        '│' => Some((light, 0.0, light, 0.0)),
        '┃' => Some((heavy, 0.0, heavy, 0.0)),
        '┌' | '╭' => Some((0.0, light, light, 0.0)),
        '┐' | '╮' => Some((0.0, 0.0, light, light)),
        '└' | '╰' => Some((light, light, 0.0, 0.0)),
        '┘' | '╯' => Some((light, 0.0, 0.0, light)),
        '├' => Some((light, light, light, 0.0)),
        '┤' => Some((light, 0.0, light, light)),
        '┬' => Some((0.0, light, light, light)),
        '┴' => Some((light, light, 0.0, light)),
        '┼' => Some((light, light, light, light)),
        '═' | '║' | '╔' | '╗' | '╚' | '╝' | '╠' | '╣' | '╦' | '╩' | '╬' => {
            draw_double_box(draw, ch, rect, paint, light);
            return true;
        }
        _ => None,
    };

    if let Some((up, right, down, left)) = arms {
        let max_v = up.max(down);
        let max_h = left.max(right);
        let half_v = (max_v * 0.5).max(0.5);
        let half_h = (max_h * 0.5).max(0.5);

        if up > 0.0 {
            let t = up * 0.5;
            draw.fill(
                Rect::new(mid_x - t, rect.y0, mid_x + t, mid_y + half_h),
                paint.clone(),
            );
        }
        if down > 0.0 {
            let t = down * 0.5;
            draw.fill(
                Rect::new(mid_x - t, mid_y - half_h, mid_x + t, rect.y1),
                paint.clone(),
            );
        }
        if left > 0.0 {
            let t = left * 0.5;
            draw.fill(
                Rect::new(rect.x0, mid_y - t, mid_x + half_v, mid_y + t),
                paint.clone(),
            );
        }
        if right > 0.0 {
            let t = right * 0.5;
            draw.fill(
                Rect::new(mid_x - half_v, mid_y - t, rect.x1, mid_y + t),
                paint,
            );
        }
        return true;
    }

    false
}

fn draw_double_box<D>(draw: &mut D, ch: char, rect: Rect, paint: Paint, thickness: f64)
where
    D: Draw,
    D::Value<Rect>: From<Rect>,
    D::Value<Paint>: From<Paint>,
{
    let mid_x = rect.x0 + rect.width() * 0.5;
    let mid_y = rect.y0 + rect.height() * 0.5;
    let gap = (thickness * 1.25).max(1.5);
    let half = thickness * 0.5;

    let (up, right, down, left) = match ch {
        '═' => (false, true, false, true),
        '║' => (true, false, true, false),
        '╔' => (false, true, true, false),
        '╗' => (false, false, true, true),
        '╚' => (true, true, false, false),
        '╝' => (true, false, false, true),
        '╠' => (true, true, true, false),
        '╣' => (true, false, true, true),
        '╦' => (false, true, true, true),
        '╩' => (true, true, false, true),
        '╬' => (true, true, true, true),
        _ => return,
    };

    for offset in [-gap, gap] {
        if up {
            draw.fill(
                Rect::new(
                    mid_x + offset - half,
                    rect.y0,
                    mid_x + offset + half,
                    mid_y + gap + half,
                ),
                paint.clone(),
            );
        }
        if down {
            draw.fill(
                Rect::new(
                    mid_x + offset - half,
                    mid_y - gap - half,
                    mid_x + offset + half,
                    rect.y1,
                ),
                paint.clone(),
            );
        }
        if left {
            draw.fill(
                Rect::new(
                    rect.x0,
                    mid_y + offset - half,
                    mid_x + gap + half,
                    mid_y + offset + half,
                ),
                paint.clone(),
            );
        }
        if right {
            draw.fill(
                Rect::new(
                    mid_x - gap - half,
                    mid_y + offset - half,
                    rect.x1,
                    mid_y + offset + half,
                ),
                paint.clone(),
            );
        }
    }
}
