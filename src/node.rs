//! The retained terminal node tree.
//!
//! [`crate::TuiRenderer`] dispatches WaterUI views into `Node`s. A node is both
//! a layout leaf — it implements [`SubView`] so shared layout algorithms can
//! measure and place it — and a drawable cell region. Layout happens in logical
//! points; the cell rect is materialized by [`Node::set_frame`].

use std::cell::{Cell, RefCell};
use std::num::NonZeroUsize;
use std::ops::RangeInclusive;
use std::rc::Rc;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use nami::watcher::BoxWatcherGuard;
use nami::{Binding, Computed, Signal};
use ratatui::buffer::Buffer;
use ratatui::layout::Rect as CellRect;
use ratatui::style::{Modifier, Style};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};
use waterui_backend_core::Child;
use waterui_controls::badge::BadgeValue;
use waterui_controls::button::ButtonStyle;
use waterui_controls::progress::ProgressStyle;
use waterui_controls::slider::snap as snap_slider;
use waterui_controls::toggle::ToggleStyle;
use waterui_core::Environment;
use waterui_core::Retain;
use waterui_core::handler::{BoxedAction, SharedAction};
use waterui_core::id::Id;
use waterui_core::layout::{
    HorizontalAlignment, Layout, LayoutError, Point, ProposalSize, Rect as PtRect, ResolvedExtent,
    Size, StretchAxis, SubView, ViewDimensions, measure_layout, resolve_layout_extent,
};
use waterui_core::views::SharedAnyViews;
use waterui_form::secure::Secure;
use waterui_graphics::WorkingColor;
use waterui_graphics::backend::draw::Paint;
use waterui_layout::scroll::Axis as ScrollAxis;
use waterui_layout::stack::Axis;
use waterui_text::styled::StyledStr;

use crate::gpu::GpuState;
use crate::gradient::draw_paint;
use crate::renderer::TuiBackend;
use crate::style::{Theme, chunk_style, tui_color};
use crate::units::{LINE_HEIGHT, PT_PER_COL, PT_PER_ROW, cols_for, rows_for, to_cells};

/// Everything a frame draw needs that nodes cannot own themselves.
pub struct DrawCtx<'a> {
    /// The environment the subtree was dispatched in.
    pub env: &'a Environment,
    /// Theme slots resolved for this frame.
    pub theme: &'a Theme,
    /// The currently focused node id, if any.
    pub focused: Option<u32>,
    /// Receives the terminal cursor position when a focused field draws.
    pub cursor: &'a Cell<Option<(u16, u16)>>,
    /// Terminal graphics protocol picker, when the terminal supports one.
    /// `None` (headless buffers, terminals without graphics) falls back to
    /// half-block rendering.
    pub picker: Option<&'a ratatui_image::picker::Picker>,
    /// Animation frame counter, advanced by the event loop while animated
    /// nodes (spinners) exist.
    pub tick: u64,
    /// Collects scroll-region deltas discovered while rendering; the
    /// presentation step replays them as hardware scrolls.
    pub scroll_ops: &'a RefCell<Vec<crate::scroll::ScrollOp>>,
    /// Collects `(cell rect, url)` pairs for OSC 8 hyperlink wrapping; the
    /// presentation step rewrites those rows bracketed in link escapes.
    pub links: &'a RefCell<Vec<(CellRect, String)>>,
}

/// A live editable [`TextField`](waterui_controls::text_field::TextField) node.
pub struct FieldState {
    /// Semantic label, drawn plain before the editable text.
    pub label: Computed<StyledStr>,
    /// The bound value; edits write back through the binding.
    pub value: Binding<StyledStr>,
    /// Placeholder shown while the value is empty.
    pub prompt: Computed<StyledStr>,
    /// Cursor position as a char index into the plain text.
    pub cursor: Cell<usize>,
    /// Optional submit action configured on the field itself.
    pub on_submit: Option<SharedAction>,
}

/// A live editable `SecureField` node — like [`FieldState`] but the binding
/// carries a zeroizing [`Secure`] and the display is masked.
pub struct SecureState {
    /// Semantic label, drawn plain before the editable text.
    pub label: Computed<StyledStr>,
    /// The bound secret; edits write back through the binding.
    pub value: Binding<Secure>,
    /// Cursor position as a char index into the secret.
    pub cursor: Cell<usize>,
    /// Optional submit action configured on the field itself.
    pub on_submit: Option<SharedAction>,
}

/// Per-tab chrome state for a [`Kind::Tabs`] node.
pub struct TabEntry {
    /// Stable tab identifier matched against the selection binding.
    pub id: Id,
    /// Whether the tab can be selected.
    pub enabled: Computed<bool>,
    /// Optional badge indicator drawn after the label.
    pub badge: Option<Computed<BadgeValue>>,
}

/// A lazily populated container (`LazyContainer`) node.
pub struct LazyState {
    /// The layout algorithm placing the children.
    pub layout: Box<dyn Layout>,
    /// The view collection; retained so updates can rebuild children.
    pub contents: SharedAnyViews<Child<TuiBackend>>,
    /// The materialized children, rebuilt in place on collection updates.
    pub children: Rc<RefCell<Vec<Node>>>,
}

/// A scrollable viewport (`ScrollView`) node.
///
/// The child keeps its frame in *content* coordinates (unshifted); `offset`
/// is applied as a draw-time shift and a hit-test translation, so cell rects
/// never need negative coordinates.
pub struct ScrollState {
    /// Which directions scroll.
    pub axis: ScrollAxis,
    /// Current scroll offset in cell columns/rows.
    pub offset: Cell<(i32, i32)>,
    /// Content extent in cell columns/rows, refreshed by `set_frame`.
    pub extent: Cell<(u16, u16)>,
    /// Programmatic scroll target in cells, set by a `ScrollController` watch.
    pub requested: Rc<Cell<Option<(i32, i32)>>>,
    /// The binding the view reads the content offset from, if one is
    /// connected; written in points whenever the offset changes.
    pub binding: Option<Binding<Point>>,
    /// The offset and on-screen region as last presented. Rendering compares
    /// the new offset against it and reports the delta as a
    /// [`crate::scroll::ScrollOp`] so the terminal can hardware-scroll the
    /// region instead of repainting every cell.
    pub drawn: Cell<Option<((i32, i32), CellRect)>>,
}

/// The terminal pointer icon a hovered node requests.
///
/// Mapped to the kitty pointer-shape escape (`OSC 22`); terminals without
/// support ignore it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointerShape {
    /// Hand — buttons, links, toggles, tabs, anything activatable.
    Pointer,
    /// I-beam — editable text.
    Text,
}

impl PointerShape {
    /// The CSS-style name `OSC 22` carries.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Pointer => "pointer",
            Self::Text => "text",
        }
    }
}

/// The rendering payload of a node.
pub enum Kind {
    /// Nothing to draw; still participates in layout.
    Empty,
    /// A text paragraph.
    Text {
        /// The (possibly styled) contents.
        content: Computed<StyledStr>,
        /// Per-line paragraph alignment.
        alignment: Computed<HorizontalAlignment>,
        /// Maximum number of rendered lines.
        line_limit: Computed<Option<NonZeroUsize>>,
    },
    /// A clickable button. `children[0]` is the label node.
    Button {
        /// The action invoked on activation.
        action: RefCell<BoxedAction>,
        /// The requested button style.
        style: ButtonStyle,
    },
    /// A tappable link (`OSC 8` hyperlink). `children[0]` is the label node.
    Link {
        /// The destination URL string.
        url: Computed<String>,
    },
    /// An expandable disclosure section. `children[0]` is the header,
    /// `children[1]` is the body content.
    Disclosure {
        /// Whether the content is expanded.
        expanded: Binding<bool>,
    },
    /// A boolean toggle. `children[0]` is the label node.
    Toggle {
        /// The bound value.
        value: Binding<bool>,
        /// The requested toggle style.
        style: ToggleStyle,
    },
    /// A single-line text field.
    Field(FieldState),
    /// A masked text field (`SecureField`); same editing, `•` display.
    Secure(SecureState),
    /// A value slider. `children[0..2]` are label/min/max label nodes;
    /// `track` is the cell column range written by `set_frame`.
    Slider {
        /// The bound value.
        value: Binding<f64>,
        /// Allowed range.
        range: Computed<RangeInclusive<f64>>,
        /// Optional step increment.
        step: Computed<Option<f64>>,
        /// Track cell columns `[start, end)`, assigned during `set_frame`.
        track: Cell<(u16, u16)>,
    },
    /// A `[-] v [+]` stepper. `children[0]` is the label node.
    Stepper {
        /// The bound value.
        value: Binding<i64>,
        /// Increment per activation.
        step: Computed<i64>,
        /// Allowed range.
        range: Computed<RangeInclusive<i64>>,
        /// Optional formatted display value layered over the raw number.
        formatter: Option<Computed<StyledStr>>,
    },
    /// A progress indicator. `children[0..1]` are label and value-label nodes;
    /// `bar` is the cell column range written by `set_frame`.
    Progress {
        /// Determinate fraction `0.0..=1.0`.
        value: Computed<f64>,
        /// Linear bar, circular spinner, or morphing loader.
        style: ProgressStyle,
        /// Bar cell columns `[start, end)`, assigned during `set_frame`.
        bar: Cell<(u16, u16)>,
    },
    /// A scrollable viewport; `children[0]` is the content root.
    Scroll(ScrollState),
    /// A tab container: `children[0..n]` are tab label nodes and
    /// `children[n..]` the matching content roots; only the selected content
    /// is laid out and drawn.
    Tabs {
        /// The selected tab id.
        selection: Binding<Id>,
        /// The tabs in bar order.
        tabs: Vec<TabEntry>,
    },
    /// A `NavigationView` bar: `children[0]` is the title, `children[1]` the
    /// content. The bar row collapses when `hidden` holds.
    NavBar {
        /// Whether the title row is hidden.
        hidden: Computed<bool>,
    },
    /// A separating line; `vertical` selects `│` over `─`.
    Divider {
        /// Draw a vertical instead of horizontal rule.
        vertical: bool,
    },
    /// Fills its frame with a color.
    Fill(Computed<WorkingColor>),
    /// A fixed container: `layout` places `children`.
    Container(Box<dyn Layout>),
    /// A lazy container: `state.children` holds materialized nodes.
    Lazy(LazyState),
    /// A view slot that is re-dispatched when its signal updates.
    Dynamic(Rc<RefCell<Node>>),
    /// Paints `children[0]`'s frame with a background color underneath.
    Background(Computed<WorkingColor>),
    /// A resolved paint (gradient or shape fill) sampled into half-block cells.
    Gradient(Computed<Paint>),
    /// GPU or engine-rendered content (images, gradients, shader surfaces,
    /// canvases) rasterized into the cell grid.
    Gpu(Box<GpuState>),
    /// A flexible gap with a minimum main-axis length.
    Spacer {
        /// The shortest extent the enclosing stack keeps on its main axis.
        min_length: f32,
    },
}

/// A dispatched view: layout leaf, drawable region, and event target.
///
/// Nodes are retained for the lifetime of their parent; dropping a node drops
/// its watcher guards and retained metadata.
pub struct Node {
    /// The rendering payload.
    pub kind: Kind,
    /// Fixed children (containers, control labels, metadata content).
    pub children: Vec<Node>,
    /// The stretch axis reported to parent layouts.
    pub stretch: StretchAxis,
    /// Layout priority from `Metadata<LayoutPriority>`.
    pub priority: i32,
    /// The quantized cell frame assigned by [`Node::set_frame`].
    pub frame: Cell<CellRect>,
    /// The proposal the node's last `measure` ran against; `Layout::place`
    /// wants the same proposal the layout was measured with.
    measured: Cell<Option<ProposalSize>>,
    /// Focus id for interactive kinds.
    pub focus: Option<u32>,
    /// Two-way `.focused()` binding; written when the subtree gains or loses
    /// focus, watched to request focus from code.
    pub focus_signal: Option<Binding<bool>>,
    /// Visual offset in points from `Metadata<Offset>`; shifts the whole
    /// subtree without affecting layout.
    pub offset: Cell<(f32, f32)>,
    /// Watcher guards keeping signal subscriptions alive.
    pub guards: Vec<BoxWatcherGuard>,
    /// `Retain` metadata values kept alive with the node.
    pub retained: Vec<Retain>,
    /// The environment the subtree was dispatched in (for actions/hooks).
    pub env: Environment,
}

impl Node {
    /// Creates an empty leaf node.
    pub fn empty(env: &Environment) -> Self {
        Self {
            kind: Kind::Empty,
            children: Vec::new(),
            stretch: StretchAxis::None,
            priority: 0,
            frame: Cell::new(CellRect::ZERO),
            measured: Cell::new(None),
            focus: None,
            focus_signal: None,
            offset: Cell::new((0.0, 0.0)),
            guards: Vec::new(),
            retained: Vec::new(),
            env: env.clone(),
        }
    }

    /// Creates a node with the given payload.
    pub fn new(kind: Kind, env: &Environment) -> Self {
        let mut node = Self::empty(env);
        node.kind = kind;
        node
    }

    fn child_refs(children: &[Node]) -> Vec<&dyn SubView> {
        children.iter().map(|child| child as &dyn SubView).collect()
    }

    /// Assigns the point-space frame, quantizes it to cells, and places children.
    ///
    /// `Layout::place` works in the parent's coordinate space, so frames are
    /// absolute point coordinates; every child quantizes independently.
    /// `self.offset` shifts the whole subtree visually without affecting
    /// layout (`Metadata<Offset>`).
    pub fn set_frame(&mut self, frame: PtRect) {
        let offset = self.offset.get();
        let frame = PtRect::new(
            Point::new(frame.x() + offset.0, frame.y() + offset.1),
            Size::new(frame.width(), frame.height()),
        );
        self.frame.set(to_cells(frame));
        match &mut self.kind {
            Kind::Container(layout) => {
                let refs = Self::child_refs(&self.children);
                let proposal = self
                    .measured
                    .get()
                    .unwrap_or_else(|| ProposalSize::new(frame.width(), frame.height()));
                let frames = layout.place(frame, proposal, &refs);
                for (child, placement) in self.children.iter_mut().zip(frames) {
                    child.set_frame(placement.frame);
                }
            }
            Kind::Lazy(state) => {
                let frames = {
                    let children = state.children.borrow();
                    let refs = Self::child_refs(&children);
                    state.layout.place(
                        frame,
                        self.measured
                            .get()
                            .unwrap_or_else(|| ProposalSize::new(frame.width(), frame.height())),
                        &refs,
                    )
                };
                let mut children = state.children.borrow_mut();
                for (child, placement) in children.iter_mut().zip(frames) {
                    child.set_frame(placement.frame);
                }
            }
            Kind::Dynamic(slot) => slot.borrow_mut().set_frame(frame),
            Kind::Background(_) => {
                for child in &mut self.children {
                    child.set_frame(frame);
                }
            }
            Kind::Button { style, .. } => {
                if let Some(label) = self.children.first_mut() {
                    let inset = if bordered(*style) { 2.0 } else { 0.0 };
                    label.set_frame(frame.inset(0.0, inset, 0.0, inset));
                }
            }
            Kind::Link { .. } => {
                if let Some(label) = self.children.first_mut() {
                    label.set_frame(frame);
                }
            }
            Kind::Disclosure { expanded } => {
                if let Some(header) = self.children.first_mut() {
                    header.set_frame(PtRect::new(
                        Point::new(frame.x() + 2.0, frame.y()),
                        Size::new((frame.width() - 2.0).max(0.0), LINE_HEIGHT),
                    ));
                }
                if let Some(content) = self.children.get_mut(1) {
                    if expanded.snapshot() {
                        content.set_frame(PtRect::new(
                            Point::new(frame.x() + 2.0, frame.y() + LINE_HEIGHT),
                            Size::new(
                                (frame.width() - 2.0).max(0.0),
                                (frame.height() - LINE_HEIGHT).max(0.0),
                            ),
                        ));
                    } else {
                        content.set_frame(PtRect::new(
                            Point::new(frame.x(), frame.y() + LINE_HEIGHT),
                            Size::zero(),
                        ));
                    }
                }
            }
            Kind::Toggle { .. } => {
                if let Some(label) = self.children.first_mut() {
                    label.set_frame(frame.inset(0.0, 4.0, 0.0, 0.0));
                }
            }
            Kind::Slider { track, .. } => {
                // label [min] ──track── [max]: the trailing child hugs the
                // right edge, the rest flow from the left, and the track
                // takes whatever remains between them.
                let n = self.children.len();
                let widths: Vec<f32> = self
                    .children
                    .iter()
                    .map(|child| {
                        child
                            .measure(ProposalSize::new(None, Some(LINE_HEIGHT)))
                            .size
                            .width
                    })
                    .collect();
                let mut x = frame.x();
                for (index, child) in self
                    .children
                    .iter_mut()
                    .enumerate()
                    .take(n.saturating_sub(1))
                {
                    child.set_frame(PtRect::new(
                        Point::new(x, frame.y()),
                        Size::new(widths[index], LINE_HEIGHT),
                    ));
                    x += widths[index] + 1.0;
                }
                let last_w = widths.last().copied().unwrap_or(0.0);
                let lx = (frame.x() + frame.width() - last_w).max(x);
                if let Some(last) = self.children.last_mut() {
                    last.set_frame(PtRect::new(
                        Point::new(lx, frame.y()),
                        Size::new(last_w, LINE_HEIGHT),
                    ));
                }
                track.set((cols_for(x), cols_for(lx).max(cols_for(x))));
            }
            Kind::Progress { style, bar, .. } if !matches!(*style, ProgressStyle::Linear) => {
                // Spinner/ring glyph at the leading cell; labels flow after it.
                let mut x = frame.x() + 2.0;
                for child in &mut self.children {
                    let natural = child
                        .measure(ProposalSize::new(None, Some(LINE_HEIGHT)))
                        .size
                        .width;
                    child.set_frame(PtRect::new(
                        Point::new(x, frame.y()),
                        Size::new(natural, LINE_HEIGHT),
                    ));
                    x += natural + 1.0;
                }
                bar.set((0, 0));
            }
            Kind::Progress { bar: track, .. } => {
                // label ──bar── [value]: the trailing child hugs the right
                // edge and the bar takes whatever remains.
                let n = self.children.len();
                let widths: Vec<f32> = self
                    .children
                    .iter()
                    .map(|child| {
                        child
                            .measure(ProposalSize::new(None, Some(LINE_HEIGHT)))
                            .size
                            .width
                    })
                    .collect();
                let mut x = frame.x();
                for (index, child) in self
                    .children
                    .iter_mut()
                    .enumerate()
                    .take(n.saturating_sub(1))
                {
                    child.set_frame(PtRect::new(
                        Point::new(x, frame.y()),
                        Size::new(widths[index], LINE_HEIGHT),
                    ));
                    x += widths[index] + 1.0;
                }
                let last_w = widths.last().copied().unwrap_or(0.0);
                let lx = (frame.x() + frame.width() - last_w).max(x);
                if let Some(last) = self.children.last_mut() {
                    last.set_frame(PtRect::new(
                        Point::new(lx, frame.y()),
                        Size::new(last_w, LINE_HEIGHT),
                    ));
                }
                track.set((cols_for(x), cols_for(lx).max(cols_for(x))));
            }
            Kind::Stepper { .. } => {
                if let Some(label) = self.children.first_mut() {
                    let natural = label
                        .measure(ProposalSize::new(None, Some(LINE_HEIGHT)))
                        .size
                        .width;
                    label.set_frame(PtRect::new(
                        Point::new(frame.x(), frame.y()),
                        Size::new(natural, LINE_HEIGHT),
                    ));
                }
            }
            Kind::Secure(_) | Kind::Field(_) => {}
            Kind::Scroll(scroll) => {
                // Content is measured with the scroll axis unbounded and keeps
                // its frame in content coordinates; the offset is applied as
                // a draw-time shift.
                let proposal = match scroll.axis {
                    ScrollAxis::Vertical => ProposalSize::new(Some(frame.width()), None),
                    ScrollAxis::Horizontal => ProposalSize::new(None, Some(frame.height())),
                    _ => ProposalSize::new(None, None),
                };
                if let Some(child) = self.children.first_mut() {
                    let natural = child.measure(proposal).size;
                    let horizontal = !matches!(scroll.axis, ScrollAxis::Vertical);
                    let vertical = !matches!(scroll.axis, ScrollAxis::Horizontal);
                    let size = Size::new(
                        if horizontal {
                            natural.width.max(frame.width())
                        } else {
                            frame.width()
                        },
                        if vertical {
                            natural.height.max(frame.height())
                        } else {
                            frame.height()
                        },
                    );
                    child.set_frame(PtRect::new(Point::new(frame.x(), frame.y()), size));
                    scroll
                        .extent
                        .set((cols_for(size.width), rows_for(size.height)));
                    // The reachable range changed even when the offset did
                    // not — a grown transcript raises `max`, which follow-mode
                    // listeners need to re-evaluate.
                    self.notify_scroll();
                }
            }
            Kind::Tabs { selection, tabs } => {
                let n = tabs.len();
                let mut x = frame.x();
                for label in self.children.iter_mut().take(n) {
                    let natural = label
                        .measure(ProposalSize::new(None, Some(LINE_HEIGHT)))
                        .size
                        .width;
                    label.set_frame(PtRect::new(
                        Point::new(x, frame.y()),
                        Size::new(natural, LINE_HEIGHT),
                    ));
                    x += natural + 2.0;
                }
                let selected = tabs
                    .iter()
                    .position(|tab| tab.id == selection.snapshot())
                    .unwrap_or(0);
                let content = PtRect::new(
                    Point::new(frame.x(), frame.y() + LINE_HEIGHT),
                    Size::new(frame.width(), (frame.height() - LINE_HEIGHT).max(0.0)),
                );
                for (index, child) in self.children.iter_mut().enumerate().skip(n) {
                    child.set_frame(if index - n == selected {
                        content
                    } else {
                        PtRect::new(
                            Point::new(frame.x(), frame.y() + LINE_HEIGHT),
                            Size::new(0.0, 0.0),
                        )
                    });
                }
            }
            Kind::NavBar { hidden } => {
                let bar = if hidden.snapshot() {
                    0.0
                } else {
                    2.0 * LINE_HEIGHT
                };
                if let Some(title) = self.children.first_mut() {
                    title.set_frame(PtRect::new(
                        Point::new(frame.x(), frame.y()),
                        Size::new(frame.width(), bar),
                    ));
                }
                if let Some(content) = self.children.get_mut(1) {
                    content.set_frame(PtRect::new(
                        Point::new(frame.x(), frame.y() + bar),
                        Size::new(frame.width(), (frame.height() - bar).max(0.0)),
                    ));
                }
            }
            _ => {}
        }
    }

    /// Draws the node into the buffer. Children draw after their chrome.
    pub fn render(&self, buf: &mut Buffer, ctx: &DrawCtx) {
        self.render_shifted(buf, ctx, buf.area, (0, 0));
    }

    /// Draws the node shifted by `shift` cell columns/rows and clipped to
    /// `clip`. Scrolling applies a negative shift to content; everything else
    /// passes `(0, 0)` and the parent's clip straight through.
    fn render_shifted(&self, buf: &mut Buffer, ctx: &DrawCtx, clip: CellRect, shift: (i32, i32)) {
        // Content can legitimately overflow the screen or a scroll viewport;
        // cell access panics out of bounds, so clip first. Sampled paints
        // (gradient/GPU) still need the unclipped frame to keep their
        // coordinates anchored to the full node, not the window.
        let frame = self.frame.get();
        let fx = i32::from(frame.x) + shift.0;
        let fy = i32::from(frame.y) + shift.1;
        let area = visible(fx, fy, frame.width, frame.height, clip);
        if area.is_empty() && !matches!(self.kind, Kind::Container(_) | Kind::Lazy(_)) {
            return;
        }
        let focused = self.focus.is_some() && self.focus == ctx.focused;
        match &self.kind {
            Kind::Text {
                content,
                alignment,
                line_limit,
            } => {
                draw_text(
                    &content.snapshot(),
                    alignment.snapshot(),
                    line_limit.snapshot().map(NonZeroUsize::get),
                    &TextGeometry {
                        origin: (fx, fy),
                        frame_width: frame.width,
                        clip: area,
                    },
                    ctx.theme.text(),
                    buf,
                    ctx,
                );
            }
            Kind::Fill(color) => {
                buf.set_style(area, Style::default().bg(tui_color(color.snapshot())));
            }
            Kind::Divider { vertical } => {
                let style = Style::default().fg(ctx.theme.border);
                if *vertical {
                    for y in area.top()..area.bottom() {
                        buf.set_stringn(area.x, y, "│", 1, style);
                    }
                } else {
                    buf.set_stringn(
                        area.x,
                        area.y,
                        "─".repeat(area.width as usize),
                        area.width as usize,
                        style,
                    );
                }
            }
            Kind::Button { style, .. } => {
                draw_button_chrome(*style, focused, area, buf, ctx);
            }
            Kind::Link { url } => {
                draw_button_chrome(ButtonStyle::Link, focused, area, buf, ctx);
                ctx.links.borrow_mut().push((area, url.snapshot()));
            }
            Kind::Disclosure { expanded } => {
                let glyph = if expanded.snapshot() { "▾" } else { "▸" };
                let mut style = ctx.theme.text();
                if focused {
                    style = style.fg(ctx.theme.accent).add_modifier(Modifier::BOLD);
                }
                buf.set_stringn(area.x, area.y, glyph, 1, style);
            }
            Kind::Toggle { value, style } => {
                let on = value.snapshot();
                let glyph = match style {
                    ToggleStyle::Switch => {
                        if on {
                            "(*)"
                        } else {
                            "( )"
                        }
                    }
                    _ => {
                        if on {
                            "[x]"
                        } else {
                            "[ ]"
                        }
                    }
                };
                let mut style = ctx.theme.text();
                if focused {
                    style = style.fg(ctx.theme.accent).add_modifier(Modifier::BOLD);
                }
                buf.set_stringn(area.x, area.y, glyph, 3, style);
            }
            Kind::Field(field) => {
                draw_field(field, focused, area, buf, ctx);
            }
            Kind::Secure(state) => {
                draw_secure(state, focused, area, buf, ctx);
            }
            Kind::Slider {
                value,
                range,
                track,
                ..
            } => {
                let range = range.snapshot();
                let (x0, x1) = track.get();
                let span = *range.end() - *range.start();
                let frac = if span.abs() > f64::EPSILON {
                    (value.snapshot() - range.start()) / span
                } else {
                    0.0
                }
                .clamp(0.0, 1.0);
                let width = x1.saturating_sub(x0);
                let thumb = x0 + (f32::from(width.saturating_sub(1)) * frac as f32).round() as u16;
                let mut style = ctx.theme.text();
                if focused {
                    style = style.fg(ctx.theme.accent).add_modifier(Modifier::BOLD);
                }
                if area.y < clip.bottom() && width > 0 {
                    buf.set_stringn(
                        x0,
                        area.y,
                        "─".repeat(width as usize),
                        width as usize,
                        Style::default().fg(ctx.theme.muted),
                    );
                    buf.set_stringn(thumb, area.y, "●", 1, style);
                }
            }
            Kind::Stepper {
                value,
                range,
                formatter,
                ..
            } => {
                let range = range.snapshot();
                let shown = formatter
                    .as_ref()
                    .map(|f| f.snapshot().to_plain().into_string())
                    .unwrap_or_else(|| format!("{}", value.snapshot()));
                let digits = (shown.width() as u16).max(stepper_digits(&range));
                let cluster = 3 + 1 + digits + 1 + 3;
                let cx = (area.x + area.width).saturating_sub(cluster);
                let mut style = ctx.theme.text();
                if focused {
                    style = style.fg(ctx.theme.accent).add_modifier(Modifier::BOLD);
                }
                buf.set_stringn(cx, area.y, "[-]", 3, style);
                buf.set_stringn(cx + 4, area.y, shown, digits as usize, ctx.theme.text());
                buf.set_stringn(cx + 4 + digits + 1, area.y, "[+]", 3, style);
            }
            Kind::Progress {
                value,
                style: progress_style,
                bar,
            } => {
                draw_progress(*progress_style, value.snapshot(), bar.get(), area, ctx, buf);
            }
            Kind::Empty
            | Kind::Container(_)
            | Kind::Lazy(_)
            | Kind::Dynamic(_)
            | Kind::Spacer { .. } => {}
            Kind::Background(color) => {
                buf.set_style(area, Style::default().bg(tui_color(color.snapshot())));
            }
            Kind::Gradient(paint) => {
                draw_paint(
                    &paint.snapshot(),
                    (fx, fy),
                    (frame.width, frame.height),
                    area,
                    ctx.theme.background,
                    buf,
                );
            }
            Kind::Gpu(state) => {
                state.draw(
                    (fx, fy),
                    (frame.width, frame.height),
                    area,
                    ctx.picker,
                    ctx.theme,
                    buf,
                );
            }
            Kind::Scroll(scroll) => {
                draw_scrollbar(scroll, frame, area, ctx, buf);
            }
            Kind::Tabs { selection, tabs } => {
                let selected = tabs
                    .iter()
                    .position(|tab| tab.id == selection.snapshot())
                    .unwrap_or(0);
                for (index, entry) in tabs.iter().enumerate() {
                    let label = self.children[index].frame.get();
                    if index == selected {
                        buf.set_style(
                            label,
                            Style::default()
                                .fg(ctx.theme.accent)
                                .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
                        );
                    } else if !entry.enabled.snapshot() {
                        buf.set_style(label, Style::default().fg(ctx.theme.muted));
                    }
                    if let Some(badge) = &entry.badge {
                        let text = match badge.snapshot() {
                            BadgeValue::Hidden => None,
                            BadgeValue::Dot => Some(" •".to_owned()),
                            BadgeValue::Count(0) => None,
                            BadgeValue::Count(n) => Some(format!(" {n}")),
                            BadgeValue::Text(t) => {
                                Some(format!(" {}", t.content().snapshot().to_plain()))
                            }
                        };
                        if let Some(text) = text {
                            buf.set_stringn(
                                label.x + label.width,
                                label.y,
                                text,
                                usize::from(area.right().saturating_sub(label.x + label.width)),
                                Style::default().fg(ctx.theme.muted),
                            );
                        }
                    }
                }
            }
            Kind::NavBar { hidden } => {
                if !hidden.snapshot() && area.height > 1 {
                    // Title row is children[0]; the second bar row is a rule.
                    buf.set_stringn(
                        area.x,
                        area.y + 1,
                        "─".repeat(area.width as usize),
                        area.width as usize,
                        Style::default().fg(ctx.theme.border),
                    );
                }
            }
        }

        match &self.kind {
            Kind::Lazy(state) => {
                for child in state.children.borrow().iter() {
                    child.render_shifted(buf, ctx, clip, shift);
                }
            }
            Kind::Dynamic(slot) => slot.borrow().render_shifted(buf, ctx, clip, shift),
            Kind::Scroll(scroll) => {
                // Apply a programmatic scroll request, then draw content
                // shifted by the offset and clipped to the visible viewport.
                if let Some(target) = scroll.requested.take() {
                    scroll.offset.set(self.clamp_offset(target));
                    self.notify_scroll();
                }
                let (ox, oy) = scroll.offset.get();
                // Report the offset delta to the presentation step — but only
                // when the node sits in the same spot it was drawn at last
                // frame; a moved viewport's cells hold unrelated content.
                if let Some(((dx, dy), region)) = scroll
                    .drawn
                    .replace(Some(((ox, oy), area)))
                    .filter(|(_, region)| *region == area)
                    && (dx, dy) != (ox, oy)
                {
                    ctx.scroll_ops.borrow_mut().push(crate::scroll::ScrollOp {
                        region,
                        delta: (ox - dx, oy - dy),
                    });
                }
                let inner = (shift.0 - ox, shift.1 - oy);
                for child in &self.children {
                    child.render_shifted(buf, ctx, area, inner);
                }
            }
            Kind::Disclosure { expanded } => {
                if let Some(header) = self.children.first() {
                    header.render_shifted(buf, ctx, clip, shift);
                }
                if expanded.snapshot()
                    && let Some(content) = self.children.get(1)
                {
                    content.render_shifted(buf, ctx, clip, shift);
                }
            }
            Kind::Tabs { selection, tabs } => {
                let n = tabs.len();
                let selected = tabs
                    .iter()
                    .position(|tab| tab.id == selection.snapshot())
                    .unwrap_or(0);
                for (index, child) in self.children.iter().enumerate() {
                    if index < n || index - n == selected {
                        child.render_shifted(buf, ctx, clip, shift);
                    }
                }
            }
            _ => {
                for child in &self.children {
                    child.render_shifted(buf, ctx, clip, shift);
                }
            }
        }
    }

    /// Collects focusable ids in pre-order.
    pub fn collect_focus(&self, out: &mut Vec<u32>) {
        if let Some(id) = self.focus {
            out.push(id);
        }
        for child in &self.children {
            child.collect_focus(out);
        }
        match &self.kind {
            Kind::Lazy(state) => {
                for child in state.children.borrow().iter() {
                    child.collect_focus(out);
                }
            }
            Kind::Dynamic(slot) => slot.borrow().collect_focus(out),
            _ => {}
        }
    }

    /// Returns the focus id of the topmost focusable node containing a cell.
    pub fn hit(&self, col: u16, row: u16) -> Option<u32> {
        self.hit_at(i32::from(col), i32::from(row))
    }

    /// Hit-test in the caller's coordinate space. Scroll content is stored in
    /// unshifted content coordinates, so a scroll node translates the point by
    /// its offset before recursing.
    fn hit_at(&self, col: i32, row: i32) -> Option<u32> {
        let area = self.frame.get();
        let inside = i32::from(area.x) <= col
            && col < i32::from(area.x) + i32::from(area.width)
            && i32::from(area.y) <= row
            && row < i32::from(area.y) + i32::from(area.height);
        if !inside {
            return None;
        }
        // Children draw above their parent; later children draw above earlier
        // ones, so hit-test in reverse order.
        match &self.kind {
            Kind::Lazy(state) => {
                for child in state.children.borrow().iter().rev() {
                    if let hit @ Some(_) = child.hit_at(col, row) {
                        return hit;
                    }
                }
            }
            Kind::Dynamic(slot) => {
                if let hit @ Some(_) = slot.borrow().hit_at(col, row) {
                    return hit;
                }
            }
            Kind::Scroll(scroll) => {
                let (ox, oy) = scroll.offset.get();
                for child in self.children.iter().rev() {
                    if let hit @ Some(_) = child.hit_at(col + ox, row + oy) {
                        return hit;
                    }
                }
                return self.focus;
            }
            _ => {
                for child in self.children.iter().rev() {
                    if let hit @ Some(_) = child.hit_at(col, row) {
                        return hit;
                    }
                }
            }
        }
        self.focus
    }

    /// Delivers a key press to the node owning `focused`.
    pub fn handle_key(&mut self, focused: u32, key: &KeyEvent) -> bool {
        if self.focus == Some(focused) {
            return match &mut self.kind {
                Kind::Button { action, .. }
                    if matches!(key.code, KeyCode::Enter | KeyCode::Char(' ')) =>
                {
                    if let Err(error) = (action.borrow_mut())(&self.env) {
                        tracing::warn!("button action extraction failed: {error}");
                    }
                    true
                }
                Kind::Disclosure { expanded }
                    if matches!(key.code, KeyCode::Enter | KeyCode::Char(' ')) =>
                {
                    expanded.set(!expanded.snapshot());
                    true
                }
                Kind::Toggle { value, .. }
                    if matches!(key.code, KeyCode::Enter | KeyCode::Char(' ')) =>
                {
                    value.set(!value.snapshot());
                    true
                }
                Kind::Field(field) => {
                    if key.code == KeyCode::Enter {
                        if let Some(submit) = &field.on_submit {
                            if let Err(error) = submit.call(&self.env) {
                                tracing::warn!("field submit extraction failed: {error}");
                            }
                            return true;
                        }
                        if let Some(submit) = self.env.get::<crate::OnSubmit>() {
                            (submit.0.borrow_mut())(&self.env);
                            return true;
                        }
                    }
                    field_key(field, key)
                }
                Kind::Secure(state) => {
                    if key.code == KeyCode::Enter {
                        if let Some(submit) = &state.on_submit {
                            if let Err(error) = submit.call(&self.env) {
                                tracing::warn!("secure field submit extraction failed: {error}");
                            }
                            return true;
                        }
                        if let Some(submit) = self.env.get::<crate::OnSubmit>() {
                            (submit.0.borrow_mut())(&self.env);
                            return true;
                        }
                    }
                    secure_key(state, key)
                }
                Kind::Slider {
                    value,
                    range,
                    step: slider_step,
                    ..
                } => {
                    let range = range.snapshot();
                    let configured_step = slider_step.snapshot();
                    let step =
                        configured_step.unwrap_or_else(|| (*range.end() - *range.start()) / 20.0);
                    match key.code {
                        KeyCode::Left | KeyCode::Down | KeyCode::Char('-') => {
                            value.set(snap_slider(
                                value.snapshot() - step,
                                &range,
                                configured_step,
                            ));
                            true
                        }
                        KeyCode::Right | KeyCode::Up | KeyCode::Char('+') => {
                            value.set(snap_slider(
                                value.snapshot() + step,
                                &range,
                                configured_step,
                            ));
                            true
                        }
                        KeyCode::Home => {
                            value.set(*range.start());
                            true
                        }
                        KeyCode::End => {
                            value.set(*range.end());
                            true
                        }
                        _ => false,
                    }
                }
                Kind::Stepper {
                    value, step, range, ..
                } => {
                    let range = range.snapshot();
                    match key.code {
                        KeyCode::Left | KeyCode::Char('-') => {
                            value.set((value.snapshot() - step.snapshot()).max(*range.start()));
                            true
                        }
                        KeyCode::Right | KeyCode::Char('+') => {
                            value.set((value.snapshot() + step.snapshot()).min(*range.end()));
                            true
                        }
                        _ => false,
                    }
                }
                Kind::Scroll(scroll) => {
                    let page = i32::from(self.frame.get().height.saturating_sub(1));
                    let v = matches!(scroll.axis, ScrollAxis::Vertical | ScrollAxis::All);
                    let h = matches!(scroll.axis, ScrollAxis::Horizontal | ScrollAxis::All);
                    match key.code {
                        KeyCode::Up if v => self.scroll_by(0, -1),
                        KeyCode::Down if v => self.scroll_by(0, 1),
                        KeyCode::Left if h => self.scroll_by(-1, 0),
                        KeyCode::Right if h => self.scroll_by(1, 0),
                        KeyCode::PageUp if v => self.scroll_by(0, -page),
                        KeyCode::PageDown if v => self.scroll_by(0, page),
                        KeyCode::Home => self.scroll_to(0, 0),
                        KeyCode::End => self.scroll_to(i32::MAX, i32::MAX),
                        _ => false,
                    }
                }
                Kind::Tabs { selection, tabs } => match key.code {
                    KeyCode::Left | KeyCode::Right => {
                        let current = tabs
                            .iter()
                            .position(|tab| tab.id == selection.snapshot())
                            .unwrap_or(0) as i32;
                        let dir = if key.code == KeyCode::Left { -1 } else { 1 };
                        let n = tabs.len() as i32;
                        for step in 1..=n {
                            let index = (current + dir * step).rem_euclid(n);
                            let tab = &tabs[index as usize];
                            if tab.enabled.snapshot() {
                                selection.set(tab.id);
                                return true;
                            }
                        }
                        false
                    }
                    _ => false,
                },
                _ => false,
            };
        }
        for child in &mut self.children {
            if child.handle_key(focused, key) {
                return true;
            }
        }
        match &mut self.kind {
            Kind::Lazy(state) => {
                let mut children = state.children.borrow_mut();
                children
                    .iter_mut()
                    .any(|child| child.handle_key(focused, key))
            }
            Kind::Dynamic(slot) => slot.borrow_mut().handle_key(focused, key),
            _ => false,
        }
    }

    /// Clamps a scroll offset (cells) to the content extent.
    fn clamp_offset(&self, target: (i32, i32)) -> (i32, i32) {
        let Kind::Scroll(scroll) = &self.kind else {
            return target;
        };
        let viewport = self.frame.get();
        let (cw, ch) = scroll.extent.get();
        (
            target.0.clamp(0, i32::from(cw) - i32::from(viewport.width)),
            target
                .1
                .clamp(0, i32::from(ch) - i32::from(viewport.height)),
        )
    }

    /// Scrolls the node by a cell delta, when it is a scroll viewport.
    fn scroll_by(&self, dx: i32, dy: i32) -> bool {
        let Kind::Scroll(scroll) = &self.kind else {
            return false;
        };
        let next = self.clamp_offset((scroll.offset.get().0 + dx, scroll.offset.get().1 + dy));
        if next == scroll.offset.get() {
            return false;
        }
        scroll.offset.set(next);
        self.notify_scroll();
        true
    }

    /// Scrolls the node to an absolute cell offset, when it is a scroll
    /// viewport.
    fn scroll_to(&self, x: i32, y: i32) -> bool {
        let Kind::Scroll(scroll) = &self.kind else {
            return false;
        };
        let next = self.clamp_offset((x, y));
        if next == scroll.offset.get() {
            return false;
        }
        scroll.offset.set(next);
        self.notify_scroll();
        true
    }

    /// Reports the current offset and reachable range to an [`crate::OnScroll`]
    /// installed on this scroll view's environment, if any.
    fn notify_scroll(&self) {
        let Kind::Scroll(scroll) = &self.kind else {
            return;
        };
        let viewport = self.frame.get();
        let (cw, ch) = scroll.extent.get();
        if let Some(binding) = &scroll.binding {
            let (ox, oy) = scroll.offset.get();
            binding.set(Point::new(ox as f32 * PT_PER_COL, oy as f32 * PT_PER_ROW));
        }
        let Some(callback) = self.env.get::<crate::OnScroll>() else {
            return;
        };
        (callback.0.borrow_mut())(crate::ScrollMetrics {
            offset: scroll.offset.get(),
            max: (
                (i32::from(cw) - i32::from(viewport.width)).max(0),
                (i32::from(ch) - i32::from(viewport.height)).max(0),
            ),
        });
    }

    /// Delivers a mouse wheel scroll at a screen cell; returns `true` when a
    /// scroll viewport under the point consumed it.
    pub fn scroll_at(&self, col: u16, row: u16, dx: i32, dy: i32) -> bool {
        self.scroll_at_inner(i32::from(col), i32::from(row), dx, dy)
    }

    fn scroll_at_inner(&self, col: i32, row: i32, dx: i32, dy: i32) -> bool {
        let area = self.frame.get();
        let inside = i32::from(area.x) <= col
            && col < i32::from(area.x) + i32::from(area.width)
            && i32::from(area.y) <= row
            && row < i32::from(area.y) + i32::from(area.height);
        if !inside {
            return false;
        }
        match &self.kind {
            Kind::Scroll(scroll) => {
                let (ox, oy) = scroll.offset.get();
                for child in self.children.iter().rev() {
                    if child.scroll_at_inner(col + ox, row + oy, dx, dy) {
                        return true;
                    }
                }
                self.scroll_by(dx, dy)
            }
            Kind::Lazy(state) => {
                for child in state.children.borrow().iter().rev() {
                    if child.scroll_at_inner(col, row, dx, dy) {
                        return true;
                    }
                }
                false
            }
            Kind::Dynamic(slot) => slot.borrow().scroll_at_inner(col, row, dx, dy),
            _ => {
                for child in self.children.iter().rev() {
                    if child.scroll_at_inner(col, row, dx, dy) {
                        return true;
                    }
                }
                false
            }
        }
    }

    /// The pointer icon the topmost interactive node under a screen cell
    /// wants — `None` means the terminal default. Mirrors `scroll_at`'s
    /// coordinate walk, including scroll offsets.
    pub fn pointer_shape_at(&self, col: u16, row: u16) -> Option<PointerShape> {
        self.pointer_shape_at_inner(i32::from(col), i32::from(row))
    }

    fn pointer_shape_at_inner(&self, col: i32, row: i32) -> Option<PointerShape> {
        let area = self.frame.get();
        let inside = i32::from(area.x) <= col
            && col < i32::from(area.x) + i32::from(area.width)
            && i32::from(area.y) <= row
            && row < i32::from(area.y) + i32::from(area.height);
        if !inside {
            return None;
        }
        let descend = |x: i32, y: i32| -> Option<PointerShape> {
            for child in self.children.iter().rev() {
                if let hit @ Some(_) = child.pointer_shape_at_inner(x, y) {
                    return hit;
                }
            }
            None
        };
        match &self.kind {
            Kind::Scroll(scroll) => {
                let (ox, oy) = scroll.offset.get();
                descend(col + ox, row + oy)
            }
            Kind::Lazy(state) => state
                .children
                .borrow()
                .iter()
                .rev()
                .find_map(|child| child.pointer_shape_at_inner(col, row)),
            Kind::Dynamic(slot) => slot.borrow().pointer_shape_at_inner(col, row),
            Kind::Field(_) | Kind::Secure(_) => descend(col, row).or(Some(PointerShape::Text)),
            Kind::Button { .. }
            | Kind::Link { .. }
            | Kind::Disclosure { .. }
            | Kind::Toggle { .. }
            | Kind::Slider { .. }
            | Kind::Stepper { .. }
            | Kind::Tabs { .. } => descend(col, row).or(Some(PointerShape::Pointer)),
            _ => descend(col, row),
        }
    }

    /// Delivers a mouse press (`drag = false`) or left-button drag at a screen
    /// cell. Returns the focus id the press landed on, if any.
    pub fn mouse(&mut self, col: u16, row: u16, drag: bool) -> Option<u32> {
        self.mouse_at(i32::from(col), i32::from(row), drag)
    }

    fn mouse_at(&mut self, col: i32, row: i32, drag: bool) -> Option<u32> {
        let area = self.frame.get();
        let inside = i32::from(area.x) <= col
            && col < i32::from(area.x) + i32::from(area.width)
            && i32::from(area.y) <= row
            && row < i32::from(area.y) + i32::from(area.height);
        if !inside {
            return None;
        }
        match &mut self.kind {
            Kind::Lazy(state) => {
                for child in state.children.borrow_mut().iter_mut().rev() {
                    if let hit @ Some(_) = child.mouse_at(col, row, drag) {
                        return hit;
                    }
                }
            }
            Kind::Dynamic(slot) => {
                if let hit @ Some(_) = slot.borrow_mut().mouse_at(col, row, drag) {
                    return hit;
                }
            }
            Kind::Scroll(scroll) => {
                let (ox, oy) = scroll.offset.get();
                for child in self.children.iter_mut().rev() {
                    if let hit @ Some(_) = child.mouse_at(col + ox, row + oy, drag) {
                        return hit;
                    }
                }
                return self.focus;
            }
            _ => {
                for child in self.children.iter_mut().rev() {
                    if let hit @ Some(_) = child.mouse_at(col, row, drag) {
                        return hit;
                    }
                }
            }
        }
        match &mut self.kind {
            Kind::Button { action, .. } if !drag => {
                if let Err(error) = (action.borrow_mut())(&self.env) {
                    tracing::warn!("button action extraction failed: {error}");
                }
            }
            Kind::Disclosure { expanded } if !drag && row == i32::from(area.y) => {
                expanded.set(!expanded.snapshot());
            }
            Kind::Toggle { value, .. } if !drag => value.set(!value.snapshot()),
            Kind::Slider {
                value,
                range,
                step,
                track,
            } => {
                let range = range.snapshot();
                let (x0, x1) = track.get();
                let width = i32::from(x1) - i32::from(x0);
                if width > 0 {
                    let frac =
                        ((col - i32::from(x0)) as f64 / f64::from(width - 1)).clamp(0.0, 1.0);
                    let raw = range.start() + frac * (range.end() - range.start());
                    value.set(snap_slider(raw, &range, step.snapshot()));
                }
            }
            Kind::Stepper {
                value,
                step,
                range,
                formatter,
            } if !drag => {
                let range = range.snapshot();
                let shown = formatter
                    .as_ref()
                    .map(|f| f.snapshot().to_plain().width() as u16)
                    .unwrap_or(0);
                let digits = shown.max(stepper_digits(&range));
                let cluster = 3 + 1 + digits + 1 + 3;
                let cx = i32::from(area.x) + i32::from(area.width) - i32::from(cluster);
                let minus = (cx..cx + 3).contains(&col);
                let plus = (cx + i32::from(cluster) - 3..cx + i32::from(cluster)).contains(&col);
                if minus {
                    value.set((value.snapshot() - step.snapshot()).max(*range.start()));
                } else if plus {
                    value.set((value.snapshot() + step.snapshot()).min(*range.end()));
                }
            }
            Kind::Tabs { selection, tabs } if !drag && row == i32::from(area.y) => {
                for (index, entry) in tabs.iter().enumerate() {
                    let label = self.children[index].frame.get();
                    if i32::from(label.x) <= col && col < i32::from(label.x + label.width) + 2 {
                        if entry.enabled.snapshot() {
                            selection.set(entry.id);
                        }
                        break;
                    }
                }
            }
            _ => {}
        }
        self.focus
    }

    /// Synchronizes `Metadata<Focused>` bindings with the focused id.
    /// Returns `true` when this subtree contains the focused node.
    pub fn sync_focused(&self, focused: Option<u32>) -> bool {
        let mut contains = self.focus.is_some() && self.focus == focused;
        for child in &self.children {
            contains |= child.sync_focused(focused);
        }
        match &self.kind {
            Kind::Lazy(state) => {
                for child in state.children.borrow().iter() {
                    contains |= child.sync_focused(focused);
                }
            }
            Kind::Dynamic(slot) => {
                contains |= slot.borrow().sync_focused(focused);
            }
            _ => {}
        }
        if let Some(binding) = &self.focus_signal {
            binding.set(contains);
        }
        contains
    }
}

impl SubView for Node {
    fn measure(&self, proposal: ProposalSize) -> ViewDimensions {
        self.measured.set(Some(proposal));
        let size = match &self.kind {
            Kind::Empty => Size::zero(),
            Kind::Text {
                content,
                line_limit,
                ..
            } => measure_text(
                &content.snapshot(),
                line_limit.snapshot().map(NonZeroUsize::get),
                proposal.width,
            ),
            Kind::Button { style, .. } => {
                let label = self
                    .children
                    .first()
                    .map(|child| child.measure(proposal).size)
                    .unwrap_or_default();
                if bordered(*style) {
                    Size::new(label.width + 4.0, label.height.max(LINE_HEIGHT))
                } else {
                    label
                }
            }
            Kind::Link { .. } => self
                .children
                .first()
                .map(|child| child.measure(proposal).size)
                .unwrap_or_default(),
            Kind::Disclosure { expanded } => {
                let header = self
                    .children
                    .first()
                    .map(|child| child.measure(proposal).size)
                    .unwrap_or_default();
                let header_w = header.width + 2.0;
                if expanded.snapshot()
                    && let Some(content) = self.children.get(1)
                {
                    let inner_proposal = ProposalSize::new(
                        proposal.width.map(|w| (w - 2.0).max(0.0)),
                        proposal.height.map(|h| (h - LINE_HEIGHT).max(0.0)),
                    );
                    let body = content.measure(inner_proposal).size;
                    Size::new(header_w.max(body.width + 2.0), LINE_HEIGHT + body.height)
                } else {
                    Size::new(header_w, header.height.max(LINE_HEIGHT))
                }
            }
            Kind::Toggle { .. } => {
                let label = self
                    .children
                    .first()
                    .map(|child| child.measure(proposal).size)
                    .unwrap_or_default();
                Size::new(label.width + 4.0, label.height.max(LINE_HEIGHT))
            }
            Kind::Field(field) => {
                let label_width = field.label.snapshot().to_plain().width() as f32;
                let content_width = (field
                    .value
                    .snapshot()
                    .to_plain()
                    .width()
                    .max(field.prompt.snapshot().to_plain().width())
                    as f32)
                    .max(8.0);
                Size::new(label_width + 2.0 + content_width, LINE_HEIGHT)
            }
            Kind::Secure(state) => {
                let label_width = state.label.snapshot().to_plain().width() as f32;
                let content_width =
                    (state.value.snapshot().expose().chars().count() as f32).max(8.0);
                Size::new(label_width + 2.0 + content_width, LINE_HEIGHT)
            }
            Kind::Slider { .. } => {
                let labels: f32 = self
                    .children
                    .iter()
                    .map(|child| {
                        child
                            .measure(ProposalSize::new(None, Some(LINE_HEIGHT)))
                            .size
                            .width
                    })
                    .sum();
                Size::new(labels + 3.0 + 8.0, LINE_HEIGHT)
            }
            Kind::Stepper { range, .. } => {
                let range = range.snapshot();
                let label = self
                    .children
                    .first()
                    .map(|child| {
                        child
                            .measure(ProposalSize::new(None, Some(LINE_HEIGHT)))
                            .size
                            .width
                    })
                    .unwrap_or(0.0);
                Size::new(
                    label + 2.0 + f32::from(stepper_digits(&range)) + 8.0,
                    LINE_HEIGHT,
                )
            }
            Kind::Progress { .. } => {
                let labels: f32 = self
                    .children
                    .iter()
                    .map(|child| {
                        child
                            .measure(ProposalSize::new(None, Some(LINE_HEIGHT)))
                            .size
                            .width
                    })
                    .sum();
                Size::new(labels + 2.0 + 10.0, LINE_HEIGHT)
            }
            Kind::Scroll(scroll) => {
                let proposal = match scroll.axis {
                    ScrollAxis::Vertical => ProposalSize::new(proposal.width, None),
                    ScrollAxis::Horizontal => ProposalSize::new(None, proposal.height),
                    _ => ProposalSize::new(None, None),
                };
                let natural = self
                    .children
                    .first()
                    .map(|child| child.measure(proposal).size)
                    .unwrap_or_default();
                Size::new(
                    proposal.width_or(natural.width),
                    proposal.height_or(natural.height),
                )
            }
            Kind::Tabs { tabs, .. } => {
                let n = tabs.len();
                let content = self.children[n..]
                    .iter()
                    .map(|child| child.measure(proposal).size)
                    .fold(Size::zero(), |a, b| {
                        Size::new(a.width.max(b.width), a.height.max(b.height))
                    });
                Size::new(
                    proposal.width_or(content.width),
                    proposal.height_or(content.height + LINE_HEIGHT),
                )
            }
            Kind::NavBar { hidden } => {
                let content = self
                    .children
                    .get(1)
                    .map(|child| child.measure(proposal).size)
                    .unwrap_or_default();
                let bar = if hidden.snapshot() {
                    0.0
                } else {
                    2.0 * LINE_HEIGHT
                };
                Size::new(
                    proposal.width_or(content.width),
                    proposal.height_or(content.height + bar),
                )
            }
            Kind::Divider { vertical } => {
                if *vertical {
                    Size::new(1.0, LINE_HEIGHT)
                } else {
                    Size::new(0.0, LINE_HEIGHT)
                }
            }
            Kind::Fill(_) | Kind::Gradient(_) | Kind::Gpu(_) => {
                Size::new(proposal.width_or(0.0), proposal.height_or(0.0))
            }
            Kind::Spacer { min_length } => {
                let horizontal = matches!(self.env.get::<Axis>(), Some(Axis::Horizontal));
                Size::new(
                    if horizontal { *min_length } else { 0.0 },
                    if horizontal { 0.0 } else { *min_length },
                )
            }
            Kind::Container(layout) => {
                return measure_layout(
                    layout.as_ref(),
                    proposal,
                    &Self::child_refs(&self.children),
                );
            }
            Kind::Lazy(state) => {
                let children = state.children.borrow();
                return measure_layout(
                    state.layout.as_ref(),
                    proposal,
                    &Self::child_refs(&children),
                );
            }
            Kind::Dynamic(slot) => return slot.borrow().measure(proposal),
            Kind::Background(_) => {
                return self
                    .children
                    .first()
                    .map(|child| child.measure(proposal))
                    .unwrap_or_default();
            }
        };
        ViewDimensions::new(size)
    }

    fn resolve_extent(
        &self,
        bounds: PtRect,
        proposal: ProposalSize,
    ) -> Result<ResolvedExtent, LayoutError> {
        match &self.kind {
            Kind::Container(layout) => resolve_layout_extent(
                layout.as_ref(),
                bounds,
                proposal,
                &Self::child_refs(&self.children),
            ),
            Kind::Lazy(state) => {
                let children = state.children.borrow();
                resolve_layout_extent(
                    state.layout.as_ref(),
                    bounds,
                    proposal,
                    &Self::child_refs(&children),
                )
            }
            Kind::Dynamic(slot) => slot.borrow().resolve_extent(bounds, proposal),
            Kind::Background(_) => self.children.first().map_or_else(
                || ResolvedExtent::centred(bounds, Size::zero()),
                |child| child.resolve_extent(bounds, proposal),
            ),
            _ => ResolvedExtent::centred(bounds, self.measure(proposal).size),
        }
    }

    fn stretch_axis(&self) -> StretchAxis {
        self.stretch
    }

    fn priority(&self) -> i32 {
        self.priority
    }
}

/// Whether a button style draws the `[ ... ]` chrome.
const fn bordered(style: ButtonStyle) -> bool {
    !matches!(
        style,
        ButtonStyle::Plain | ButtonStyle::Borderless | ButtonStyle::Link
    )
}

fn measure_text(
    content: &StyledStr,
    line_limit: Option<usize>,
    proposal_width: Option<f32>,
) -> Size {
    let plain = content.to_plain();
    // A bounded proposal wraps text to that width; report the wrapped height
    // so containers (scroll extents in particular) see the real row count.
    let wrap = proposal_width
        .filter(|w| w.is_finite() && *w > 0.0)
        .map(|w| (w / PT_PER_COL).floor() as usize);
    let mut width = 0usize;
    let mut lines = 0usize;
    for line in plain.split('\n') {
        let chars: Vec<char> = line.chars().collect();
        match wrap {
            Some(wrap) if wrap > 0 => {
                let mut visual = 0usize;
                let mut widest = 0usize;
                for_each_wrap(&chars, wrap, |start, end| {
                    visual += 1;
                    widest = widest.max(
                        chars[start..end]
                            .iter()
                            .map(|&ch| UnicodeWidthChar::width(ch).unwrap_or(0).max(1))
                            .sum::<usize>(),
                    );
                });
                lines += visual.max(1);
                width = width.max(widest);
            }
            _ => {
                width = width.max(line.width());
                lines += 1;
            }
        }
    }
    if let Some(limit) = line_limit {
        lines = lines.min(limit);
    }
    Size::new(width as f32, lines as f32 * LINE_HEIGHT)
}

/// Where a text node's content lives and which cells may receive it.
/// `origin` is the scroll-shifted content top-left (possibly negative);
/// `clip` is the intersection of the node frame and the ancestor clip.
struct TextGeometry {
    origin: (i32, i32),
    frame_width: u16,
    clip: CellRect,
}

fn draw_text(
    content: &StyledStr,
    alignment: HorizontalAlignment,
    line_limit: Option<usize>,
    geo: &TextGeometry,
    base: Style,
    buf: &mut Buffer,
    ctx: &DrawCtx,
) {
    // Split chunks into lines, keeping each piece's style.
    let mut lines: Vec<Vec<(String, Style)>> = vec![Vec::new()];
    for (chunk, style) in content.chunks() {
        let style = chunk_style(style, ctx.env, base);
        let mut first = true;
        for piece in chunk.split('\n') {
            if !first {
                lines.push(Vec::new());
            }
            first = false;
            if !piece.is_empty()
                && let Some(line) = lines.last_mut()
            {
                line.push((piece.to_owned(), style));
            }
        }
    }
    // Word-wrap each logical line to the frame width — text past the right
    // edge must land on the next row, not get clipped away.
    let wrap = usize::from(geo.frame_width);
    if wrap > 0 {
        let mut wrapped = Vec::with_capacity(lines.len());
        for line in &lines {
            wrap_line(line, wrap, &mut wrapped);
        }
        lines = wrapped;
    }
    // Lines anchor to the content `origin`, which scroll shifts out from
    // under `clip` — never to the clipped viewport, or scrolled content would
    // re-anchor at the window top instead of sliding past it.
    let clip_top = i32::from(geo.clip.y);
    let clip_bottom = i32::from(geo.clip.y + geo.clip.height);
    let clip_left = i32::from(geo.clip.x);
    let clip_right = i32::from(geo.clip.x + geo.clip.width);
    for (row, line) in lines
        .iter()
        .take(line_limit.unwrap_or(usize::MAX))
        .enumerate()
    {
        let y = geo.origin.1 + row as i32;
        if y < clip_top {
            continue;
        }
        if y >= clip_bottom {
            break;
        }
        let width: usize = line.iter().map(|(text, _)| text.width()).sum();
        let mut x = if alignment == HorizontalAlignment::Center {
            geo.origin.0 + (i32::from(geo.frame_width) - width as i32).max(0) / 2
        } else if alignment == HorizontalAlignment::Trailing {
            geo.origin.0 + (i32::from(geo.frame_width) - width as i32).max(0)
        } else {
            geo.origin.0
        };
        for (text, style) in line {
            let w = text.width() as i32;
            let start = x.max(clip_left);
            let end = (x + w).min(clip_right);
            if end > start {
                buf.set_stringn(
                    start as u16,
                    y as u16,
                    drop_cols(text, (start - x) as usize),
                    (end - start) as usize,
                    *style,
                );
            }
            x += w;
        }
    }
}

/// Greedy word wrap: calls `f` with the `(start, end)` char-index range of
/// each visual line of at most `width` display columns. Breaks after the last
/// space that fits; a run longer than `width` hard-breaks at the edge.
fn for_each_wrap(chars: &[char], width: usize, mut f: impl FnMut(usize, usize)) {
    let mut i = 0;
    while i < chars.len() {
        let mut col = 0;
        let mut end = i;
        let mut space = None;
        while end < chars.len() {
            let w = UnicodeWidthChar::width(chars[end]).unwrap_or(0).max(1);
            if col + w > width {
                break;
            }
            col += w;
            if chars[end] == ' ' {
                space = Some(end);
            }
            end += 1;
        }
        if end == chars.len() {
            f(i, end);
            break;
        }
        if let Some(space) = space {
            f(i, space);
            i = space + 1;
            // Collapse the run of spaces at the break onto this line.
            while i < chars.len() && chars[i] == ' ' {
                i += 1;
            }
        } else {
            f(i, end.max(i + 1));
            i = end.max(i + 1);
        }
    }
}

/// Word-wraps one styled logical line into visual lines of at most `width`
/// columns, preserving per-char styles.
fn wrap_line(line: &[(String, Style)], width: usize, out: &mut Vec<Vec<(String, Style)>>) {
    let flat: Vec<(char, Style)> = line
        .iter()
        .flat_map(|(text, style)| text.chars().map(move |ch| (ch, *style)))
        .collect();
    if flat.is_empty() {
        out.push(Vec::new());
        return;
    }
    let chars: Vec<char> = flat.iter().map(|(ch, _)| *ch).collect();
    for_each_wrap(&chars, width, |start, end| {
        // Coalesce consecutive same-styled chars back into runs.
        let mut visual: Vec<(String, Style)> = Vec::new();
        for &(ch, style) in &flat[start..end] {
            match visual.last_mut() {
                Some((text, s)) if *s == style => text.push(ch),
                _ => visual.push((ch.to_string(), style)),
            }
        }
        out.push(visual);
    });
}

/// Drops the first `cols` display columns of `text` — the leading edge of a
/// line that horizontal scrolling pushed out of the clip. A char wider than
/// the columns left to drop is removed whole; the gap stays empty.
fn drop_cols(text: &str, cols: usize) -> &str {
    if cols == 0 {
        return text;
    }
    let mut dropped = 0;
    for (index, ch) in text.char_indices() {
        if dropped >= cols {
            return &text[index..];
        }
        dropped += unicode_width::UnicodeWidthChar::width(ch)
            .unwrap_or(0)
            .max(1);
    }
    ""
}

fn draw_button_chrome(
    style: ButtonStyle,
    focused: bool,
    area: CellRect,
    buf: &mut Buffer,
    ctx: &DrawCtx,
) {
    match style {
        ButtonStyle::BorderedProminent => {
            let fill = Style::default()
                .fg(ctx.theme.accent_foreground)
                .bg(ctx.theme.accent);
            buf.set_style(area, fill);
            let accent = if focused {
                Style::default()
                    .fg(ctx.theme.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(ctx.theme.border)
            };
            buf.set_stringn(area.x, area.y, "▐", 1, accent);
            buf.set_stringn(area.x + area.width - 1, area.y, "▌", 1, accent);
        }
        _ if bordered(style) => {
            let accent = if focused {
                Style::default()
                    .fg(ctx.theme.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(ctx.theme.border)
            };
            buf.set_stringn(area.x, area.y, "[", 1, accent);
            buf.set_stringn(area.x + area.width - 1, area.y, "]", 1, accent);
        }
        ButtonStyle::Link => {
            buf.set_style(
                area,
                Style::default()
                    .fg(ctx.theme.accent)
                    .underline_color(ctx.theme.accent)
                    .add_modifier(Modifier::UNDERLINED),
            );
        }
        _ => {
            if focused {
                buf.set_style(
                    area,
                    Style::default()
                        .fg(ctx.theme.accent)
                        .add_modifier(Modifier::UNDERLINED),
                );
            }
        }
    }
}

/// Intersects a signed-origin rect with `clip`, returning the visible cell
/// rect. Scroll shifts push content origins negative; anything left or above
/// `clip` is simply not drawn.
fn visible(x: i32, y: i32, width: u16, height: u16, clip: CellRect) -> CellRect {
    let x0 = x.max(i32::from(clip.x));
    let y0 = y.max(i32::from(clip.y));
    let x1 = (x + i32::from(width)).min(i32::from(clip.x + clip.width));
    let y1 = (y + i32::from(height)).min(i32::from(clip.y + clip.height));
    if x1 <= x0 || y1 <= y0 {
        CellRect::ZERO
    } else {
        CellRect::new(x0 as u16, y0 as u16, (x1 - x0) as u16, (y1 - y0) as u16)
    }
}

/// Display width for a stepper's value: enough digits for both range ends.
fn stepper_digits(range: &RangeInclusive<i64>) -> u16 {
    let digits = |v: i64| v.unsigned_abs().checked_ilog10().unwrap_or(0) as u16 + 1;
    let sign = u16::from(*range.start() < 0 || *range.end() < 0);
    digits(*range.start()).max(digits(*range.end())) + sign
}

fn draw_field(field: &FieldState, focused: bool, area: CellRect, buf: &mut Buffer, ctx: &DrawCtx) {
    let label = field.label.snapshot();
    let label_text = label.to_plain();
    let label_width = label_text.width();
    let muted = Style::default().fg(ctx.theme.muted);
    let mut x = area.x;
    if label_width > 0 {
        x = buf
            .set_stringn(x, area.y, &label_text, label_width, muted)
            .0;
        x = buf.set_stringn(x, area.y, ": ", 2, muted).0;
    }

    let value = field.value.snapshot();
    let plain = value.to_plain();
    let text: &str = &plain;
    let empty = text.is_empty();
    let shown: String = if empty {
        field.prompt.snapshot().to_plain().into_string()
    } else {
        text.to_owned()
    };
    let style = if empty {
        muted.add_modifier(Modifier::ITALIC)
    } else if focused {
        ctx.theme.text().add_modifier(Modifier::UNDERLINED)
    } else {
        ctx.theme.text()
    };
    let max = (area.x + area.width).saturating_sub(x) as usize;
    buf.set_stringn(x, area.y, &shown, max, style);

    if focused {
        let cursor = field.cursor.get().min(shown.chars().count());
        let offset: usize = shown.chars().take(cursor).collect::<String>().width();
        ctx.cursor.set(Some((x + offset as u16, area.y)));
    }
}

fn draw_secure(
    state: &SecureState,
    focused: bool,
    area: CellRect,
    buf: &mut Buffer,
    ctx: &DrawCtx,
) {
    let label = state.label.snapshot();
    let label_text = label.to_plain();
    let label_width = label_text.width();
    let muted = Style::default().fg(ctx.theme.muted);
    let mut x = area.x;
    if label_width > 0 {
        x = buf
            .set_stringn(x, area.y, &label_text, label_width, muted)
            .0;
        x = buf.set_stringn(x, area.y, ": ", 2, muted).0;
    }

    let chars = state.value.snapshot().expose().chars().count();
    let shown = "•".repeat(chars);
    let style = if focused {
        ctx.theme.text().add_modifier(Modifier::UNDERLINED)
    } else {
        ctx.theme.text()
    };
    let max = (area.x + area.width).saturating_sub(x) as usize;
    buf.set_stringn(x, area.y, &shown, max, style);

    if focused {
        let cursor = state.cursor.get().min(chars);
        ctx.cursor.set(Some((x + cursor as u16, area.y)));
    }
}

/// Applies an edit/move key to `chars`/`cursor`; returns `true` when handled.
fn edit_chars(chars: &mut Vec<char>, cursor: &mut usize, key: &KeyEvent) -> bool {
    *cursor = (*cursor).min(chars.len());
    let mut edited = false;
    match key.code {
        KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
            chars.insert(*cursor, c);
            *cursor += 1;
            edited = true;
        }
        KeyCode::Backspace if *cursor > 0 => {
            chars.remove(*cursor - 1);
            *cursor -= 1;
            edited = true;
        }
        KeyCode::Delete if *cursor < chars.len() => {
            chars.remove(*cursor);
            edited = true;
        }
        KeyCode::Left => *cursor = cursor.saturating_sub(1),
        KeyCode::Right => *cursor = (*cursor + 1).min(chars.len()),
        KeyCode::Home => *cursor = 0,
        KeyCode::End => *cursor = chars.len(),
        _ => return false,
    }
    edited
}

fn field_key(field: &FieldState, key: &KeyEvent) -> bool {
    let mut chars: Vec<char> = field.value.snapshot().to_plain().chars().collect();
    let mut cursor = field.cursor.get();
    if edit_chars(&mut chars, &mut cursor, key) {
        field
            .value
            .set(StyledStr::plain(chars.iter().collect::<String>()));
        field.cursor.set(cursor);
        true
    } else {
        false
    }
}

fn secure_key(state: &SecureState, key: &KeyEvent) -> bool {
    let mut chars: Vec<char> = state.value.snapshot().expose().chars().collect();
    let mut cursor = state.cursor.get();
    if edit_chars(&mut chars, &mut cursor, key) {
        state
            .value
            .set(Secure::new(chars.iter().collect::<String>()));
        state.cursor.set(cursor);
        true
    } else {
        false
    }
}

/// Spinner frames for indeterminate progress; indexed by the draw tick.
const SPINNER: &[char] = &['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

/// Quarter-circle fill glyphs for determinate circular progress.
const CIRCLE: &[char] = &['○', '◔', '◑', '◕', '●'];

fn draw_progress(
    style: ProgressStyle,
    value: f64,
    bar: (u16, u16),
    area: CellRect,
    ctx: &DrawCtx,
    buf: &mut Buffer,
) {
    let frac = value.clamp(0.0, 1.0);
    match style {
        ProgressStyle::Linear => {
            let (x0, x1) = bar;
            let width = x1.saturating_sub(x0);
            if width == 0 {
                return;
            }
            let filled = (f32::from(width) * frac as f32).round() as u16;
            if filled > 0 {
                buf.set_stringn(
                    x0,
                    area.y,
                    "█".repeat(filled as usize),
                    filled as usize,
                    Style::default().fg(ctx.theme.accent),
                );
            }
            if width > filled {
                buf.set_stringn(
                    x0 + filled,
                    area.y,
                    "░".repeat((width - filled) as usize),
                    (width - filled) as usize,
                    Style::default().fg(ctx.theme.muted),
                );
            }
        }
        ProgressStyle::Circular => {
            let glyph = CIRCLE[(frac * 4.0).round() as usize];
            buf.set_stringn(area.x, area.y, glyph.to_string(), 1, ctx.theme.text());
        }
        ProgressStyle::Loading => {
            let glyph = SPINNER[(ctx.tick % SPINNER.len() as u64) as usize];
            buf.set_stringn(
                area.x,
                area.y,
                glyph.to_string(),
                1,
                Style::default().fg(ctx.theme.accent),
            );
        }
        _ => {}
    }
}

/// Draws a scrollbar on the viewport's right edge when content overflows.
fn draw_scrollbar(
    scroll: &ScrollState,
    frame: CellRect,
    area: CellRect,
    ctx: &DrawCtx,
    buf: &mut Buffer,
) {
    let (_, oy) = scroll.offset.get();
    let (_, ch) = scroll.extent.get();
    if i32::from(ch) <= i32::from(frame.height) {
        return;
    }
    let track = i32::from(area.height);
    let thumb = (track * track / i32::from(ch)).max(1);
    let max_offset = i32::from(ch) - i32::from(frame.height);
    let top = area.y + (oy * (track - thumb) / max_offset.max(1)) as u16;
    let x = area.x + area.width - 1;
    for y in area.top()..area.bottom() {
        let (glyph, color) = if (top..top + thumb as u16).contains(&y) {
            ("┃", ctx.theme.muted)
        } else {
            ("│", ctx.theme.border)
        };
        buf.set_stringn(x, y, glyph, 1, Style::default().fg(color));
    }
}

/// Converts a cell-space area into the point rect a root node is placed in.
#[must_use]
pub fn screen_points(cols: u16, rows: u16) -> PtRect {
    PtRect::new(
        Point::zero(),
        Size::new(
            f32::from(cols) * crate::units::PT_PER_COL,
            f32::from(rows) * PT_PER_ROW,
        ),
    )
}
