# waterui-tui

Experimental terminal (TUI) backend for [WaterUI](https://github.com/water-rs/waterui).

Maps WaterUI's declarative view tree onto a terminal cell grid: views realize
into a retained node tree through `NativeBackend`, measure and place with the
shared `waterui-layout` algorithms in logical points, then quantize to whole
cells (8pt = 1 row, 1pt = 1 column) and draw with [ratatui](https://ratatui.rs).
Input comes from [crossterm](https://github.com/crossterm-rs/crossterm).

## Status

Experiment — not integrated into the WaterUI CLI, not published.

Supported: `Text`/`StyledStr` (styled spans, alignment, `line_limit`), all
`Layout`-driven containers (`vstack`, `hstack`, `padding`, `frame`, `spacer`,
scroll-less `LazyContainer`), `Button`, `Link` (OSC 8 hyperlinks), `Disclosure`,
`Toggle`, `TextField`, `SecureField`, `Slider`, `Stepper`, `Progress` (linear
`█░` bar, `◔◑◕●` circular, braille spinner for `loading()`), `ScrollView`
(viewport clipping, `┃` scrollbar, wheel and `↑`/`↓`/`PageUp`/`PageDown`/
`Home`/`End`, `ScrollController`), `Tabs` (label bar, `←`/`→` switching,
per-tab navigation), `NavigationView` (title bar + rule), `Divider`, `Color`
fills, `Gradient` (linear/radial/angular), `GpuView` and `Canvas` content
(images, mesh gradients, shader surfaces, vector scenes),
`Metadata<Environment>`/`LayoutPriority`/`Retain`/`LifeCycleHook(Appear)`,
`Focused` two-way focus binding, `Offset` visual translation, `Dynamic` subtree
rebuilds, keyboard focus (`Tab`/`Shift-Tab`, `Enter`/`Space`), mouse
click/drag/wheel, terminal resize, theme color tokens.

Other `MetadataKey` wrappers pass through their child so common modifiers
(`.opacity()`, `.shadow()`, `.rotation()`, `.context_menu()`, safe-area,
navigation hints, HDR flags, drag/drop, cursor, secure-flag) realize without
panicking; they simply have no visual realization on a cell grid.

**Gradients** are sampled per cell in the gradient's normalized space and
drawn as `▀` half blocks: the foreground carries the top half's color, the
background the bottom half's, giving two gradient rows per terminal row.

**GPU surfaces** (`Image`, `Gradient::mesh`, `ShaderSurface`, any `GpuView`)
are rendered once into an offscreen wgpu texture at the node's cell size and
read back as `RGBA8`. On terminals with a graphics protocol the pixels are
encoded once via [ratatui-image](https://crates.io/crates/ratatui-image) and
drawn as a real image — Kitty, Sixel, and iTerm2 are probed with
`Picker::from_query_stdio` when the app starts. On terminals without graphics
support (or when the node is partially off-screen) the pixels map onto `▀`
half-block cells — two source pixel rows per terminal row, alpha-composited
over the cell underneath. Rasterization is a snapshot: animated `GpuView`s
show their first frame. Hosts without a usable GPU adapter draw a `[gpu]`
placeholder instead of panicking.

Not supported (by design): video, camera preview, maps, web views — a terminal
has no such primitives.

## Try it

```sh
cargo run --example demo
```

`Tab`/`Shift-Tab` move focus, `Enter`/`Space` activate, mouse clicks focus and
activate, `Esc`/`Ctrl-C` quit.

## Using it

```rust
use waterui_controls::button;
use waterui_layout::stack::vstack;
use waterui_text::text::text;

fn main() -> std::io::Result<()> {
    waterui_tui::run(|| {
        vstack((
            text("Hello"),
            button("Quit").action(|| std::process::exit(0)),
        ))
    })
}
```

For embedding, drive `TuiRenderer` + `Node` directly: `dispatch` a view into a
root `Node` (or use `TuiBackend` with `waterui_backend_core::Realize`), call
`Node::set_frame` per resize, `Node::render` into a ratatui `Buffer`, forward
key/mouse events to `Node::handle_key`/`Node::mouse`/`Node::scroll_at`, drain
`TuiRenderer::take_focus_requests` and feed `Node::sync_focused`, and watch
`TuiRenderer::dirty()` for redraw requests.

For headless offscreen rendering and `water preview --all --backend tui`,
enable the optional `preview` feature (`TuiOffscreenRenderer` + `preview::run`),
which rasterizes the terminal buffer into RGBA frames using Cherenkov's CPU
engine and `waterui-text`'s system font collection.

## Layout contract

| points | cells |
| ------ | ----- |
| 1pt    | 1 column |
| 8pt    | 1 row |

A line of text measures exactly one row; the default 10pt stack spacing snaps
to one empty row. Frames quantize per-node at placement: column edges round to
the nearest cell, row tops floor, heights round (minimum one row).
