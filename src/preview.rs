//! Headless offscreen preview host for `waterui-tui`.
//!
//! Realizes a WaterUI view tree into a retained terminal [`Node`] tree, draws
//! it onto a [`ratatui::buffer::Buffer`], and rasterizes the cell grid into
//! RGBA pixels through [`BufferRasterizer`].
//!
//! `water preview --all --backend tui` invokes [`run`], which installs the
//! terminal theme matching [`PreviewRunConfig::color_scheme`], mounts the view
//! through [`TuiOffscreenRenderer`], and hands the live [`TuiOffscreenSession`]
//! to [`waterui_preview_host::drive`].

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::pin::pin;
use std::rc::Rc;
use std::sync::mpsc;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

use accesskit::ActionRequest;
use crossterm::event::{KeyCode as CrosstermKeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use executor_core::LocalExecutor;
use executor_core::async_task::{self, AsyncTask, Runnable};
use nami::Signal as _;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use waterui_backend_core::input::{InputEvent, KeyCode as InputKeyCode, KeyState, PointerButton};
use waterui_backend_core::offscreen::{
    Capture, CaptureColor, CapturedFrame, FrameAlpha, MountRequest, MountedSession, OffscreenMount,
    OffscreenSession, PumpOutcome,
};
use waterui_capture::content_ledger::{ContentError, ContentLedger};
use waterui_capture::view_renderer::RenderError;
use waterui_core::env::Store;
use waterui_core::handler::ViewBuilder;
use waterui_core::{AnyView, Environment};
use waterui_graphics::color::ColorScheme;
use waterui_preview_host::PreviewHostError;
use waterui_preview_protocol::run::{PreviewColorScheme, PreviewRunConfig};
use waterui_resources::ResourceContext;
use waterui_text::{FontCollection, install_system_font_collection};

use crate::node::{DrawCtx, Node, screen_points};
use crate::raster::{BufferRasterizer, GridGeometry};
pub use crate::renderer::TuiOffscreenRenderer;
use crate::renderer::TuiRenderer;
use crate::scroll::ScrollOp;
use crate::style::Theme;
use crate::theme::install_terminal_theme_for_scheme;

/// Maximum local-executor runnables drained in a single [`OffscreenSession::pump_at`] pass.
const MAX_TASKS_PER_PUMP: usize = 256;

/// Maximum layout/tree settle iterations per [`MountedSession::await_content`] drain.
const MAX_SETTLE_PASSES: usize = 16;

/// Thread-local runnable queue for `spawn_local` tasks created during offscreen
/// preview sessions.
struct PreviewTaskQueue {
    rx: RefCell<mpsc::Receiver<Runnable>>,
    ready: RefCell<VecDeque<Runnable>>,
}

impl PreviewTaskQueue {
    fn drain(&self) -> usize {
        let mut ran = 0;
        while ran < MAX_TASKS_PER_PUMP {
            let next = {
                let mut ready = self.ready.borrow_mut();
                ready
                    .pop_front()
                    .or_else(|| self.rx.borrow().try_recv().ok())
            };
            let Some(runnable) = next else {
                break;
            };
            runnable.run();
            ran += 1;
        }
        ran
    }

    fn has_pending(&self) -> bool {
        if !self.ready.borrow().is_empty() {
            return true;
        }
        if let Ok(runnable) = self.rx.borrow().try_recv() {
            self.ready.borrow_mut().push_back(runnable);
            return true;
        }
        false
    }

    fn wait(&self, timeout: Duration) -> bool {
        if self.has_pending() {
            return true;
        }
        match self.rx.borrow().recv_timeout(timeout) {
            Ok(runnable) => {
                self.ready.borrow_mut().push_back(runnable);
                true
            }
            Err(_) => false,
        }
    }
}

struct PreviewLocalExecutor {
    tx: mpsc::Sender<Runnable>,
}

impl LocalExecutor for PreviewLocalExecutor {
    type Task<T: 'static> = AsyncTask<T>;

    fn spawn_local<Fut>(&self, fut: Fut) -> Self::Task<Fut::Output>
    where
        Fut: Future + 'static,
    {
        let tx = self.tx.clone();
        let (runnable, task) = async_task::spawn_local(fut, move |runnable: Runnable| {
            if let Err(unsent) = tx.send(runnable) {
                std::mem::forget(unsent.0);
            }
        });
        runnable.schedule();
        task
    }
}

thread_local! {
    static THREAD_TASK_QUEUE: OnceCell<Rc<PreviewTaskQueue>> = const { OnceCell::new() };
}

fn ensure_executors() -> Rc<PreviewTaskQueue> {
    let _ = executor_core::try_init_global_executor(native_executor::NativeExecutor::new());
    THREAD_TASK_QUEUE.with(|cell| {
        Rc::clone(cell.get_or_init(|| {
            let (tx, rx) = mpsc::channel();
            let _ = executor_core::try_init_local_executor(
                waterui_backend_core::task::monitored_local_executor(
                    PreviewLocalExecutor { tx },
                    waterui_backend_core::task::RefreshRate::HEADLESS,
                ),
            );
            Rc::new(PreviewTaskQueue {
                rx: RefCell::new(rx),
                ready: RefCell::new(VecDeque::new()),
            })
        }))
    })
}

/// Per-frame timing and grid summary returned by [`TuiOffscreenSession::pump_at`].
#[derive(Debug, Clone, Copy, Default)]
pub struct TuiFrameProfile {
    /// Rendered terminal viewport columns.
    pub cols: u16,
    /// Rendered terminal viewport rows.
    pub rows: u16,
}

/// Failure raised when a [`TuiOffscreenSession`] cannot rasterize or read back
/// its frame.
#[derive(Debug, thiserror::Error)]
#[error("TUI offscreen capture failed: {0}")]
pub struct TuiCaptureFailure(String);

/// Why a TUI preview run failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum PreviewError {
    /// Mounting the view into an offscreen TUI session failed.
    #[error(transparent)]
    Mount(#[from] RenderError),
    /// The preview host failed to settle, capture, or write the output.
    #[error(transparent)]
    Host(#[from] PreviewHostError<TuiCaptureFailure>),
}

/// Renders a single view to an SDR premultiplied RGBA8 frame for
/// [`waterui_capture::ViewRenderer`].
#[cfg(waterui_feature = "capture")]
pub(crate) fn render_view_to_rgba<V: waterui_core::View>(
    view: V,
    env: &Environment,
    request: waterui_capture::RenderRequest,
) -> Result<waterui_capture::RenderResult, RenderError> {
    let view = RefCell::new(Some(AnyView::new(view)));
    let mut session = TuiOffscreenRenderer::new().mount(
        move || {
            view.borrow_mut()
                .take()
                .expect("render_view_to_rgba mounts the view once")
        },
        env,
        MountRequest::new(request.size(), 1.0),
    )?;
    let at = Instant::now();
    session
        .await_content(at, request.content_deadline())
        .map_err(|error| RenderError::Host(error.to_string()))?;
    let capture = session
        .capture_at(at)
        .map_err(|error| RenderError::Host(error.to_string()))?;
    match capture.frame {
        CapturedFrame::Sdr(frame) => Ok(frame),
        CapturedFrame::Hdr(_) => unreachable!("SDR mount request captures SDR frames"),
    }
}

fn resolve_scheme(env: &Environment) -> ColorScheme {
    env.get::<Store<ColorScheme, nami::Computed<ColorScheme>>>()
        .map_or(ColorScheme::Dark, |store| store.value().snapshot())
}

fn ensure_preview_env(caller_env: &Environment) -> (Environment, ContentLedger) {
    let mut env = caller_env.clone();
    if env
        .get::<Store<
            waterui_graphics::color::token::Background,
            nami::Computed<waterui_graphics::color::WorkingColor>,
        >>()
        .is_none()
    {
        let scheme = resolve_scheme(&env);
        install_terminal_theme_for_scheme(&mut env, scheme);
    }
    if env.get::<FontCollection>().is_none() {
        install_system_font_collection(&mut env);
    }
    let ledger = if let Some(existing) = env.get::<ContentLedger>() {
        existing.clone()
    } else {
        let ledger = ContentLedger::new();
        env.insert(ledger.clone());
        ledger
    };
    (env, ledger)
}

impl OffscreenMount for TuiOffscreenRenderer {
    type Session = TuiOffscreenSession;

    fn mount(
        &self,
        content: impl ViewBuilder,
        env: &Environment,
        request: MountRequest,
    ) -> Result<Self::Session, RenderError> {
        let tasks = ensure_executors();
        let (env, ledger) = ensure_preview_env(env);
        let fonts = FontCollection::from_env(&env);
        let geometry = GridGeometry::from_request(request.size(), request.scale());
        let rasterizer = BufferRasterizer::new(geometry, fonts).map_err(RenderError::Host)?;

        let mut renderer = TuiRenderer::new();
        let mut root = renderer.dispatch(content.build(), &env);
        root.set_frame(screen_points(geometry.cols, geometry.rows));
        let theme = Theme::resolve(&env);

        Ok(TuiOffscreenSession {
            env,
            theme,
            renderer,
            root,
            rasterizer,
            color: request.color(),
            ledger,
            tasks,
            pending_events: VecDeque::new(),
            focused: None,
            pointer_down: false,
            dirty: true,
        })
    }
}

/// A live offscreen TUI view tree driven by [`waterui_preview_host::drive`] or
/// tests.
pub struct TuiOffscreenSession {
    env: Environment,
    theme: Theme,
    renderer: TuiRenderer,
    root: Node,
    rasterizer: BufferRasterizer,
    color: CaptureColor,
    ledger: ContentLedger,
    tasks: Rc<PreviewTaskQueue>,
    pending_events: VecDeque<InputEvent>,
    focused: Option<u32>,
    pointer_down: bool,
    dirty: bool,
}

impl TuiOffscreenSession {
    fn fire_appear_hooks(&mut self) {
        for (hook, hook_env) in self.renderer.take_appear_hooks() {
            hook.handle(&hook_env);
        }
    }

    fn drain_focus_requests(&mut self) {
        for target in self.renderer.take_focus_requests() {
            self.focused = Some(target);
            self.root.sync_focused(self.focused);
            self.dirty = true;
        }
    }

    fn apply_input_events(&mut self) -> bool {
        let geom = self.rasterizer.geometry();
        let mut handled_any = false;
        while let Some(event) = self.pending_events.pop_front() {
            handled_any = true;
            match event {
                InputEvent::PointerDown {
                    x,
                    y,
                    button: PointerButton::Primary,
                    ..
                } => {
                    self.pointer_down = true;
                    let (col, row) = geom.point_to_cell(x, y);
                    if let Some(id) = self.root.mouse(col, row, false) {
                        self.focused = Some(id);
                        self.root.sync_focused(self.focused);
                    }
                    self.dirty = true;
                }
                InputEvent::PointerMove { x, y, .. } if self.pointer_down => {
                    let (col, row) = geom.point_to_cell(x, y);
                    if let Some(id) = self.root.mouse(col, row, true) {
                        self.focused = Some(id);
                        self.root.sync_focused(self.focused);
                    }
                    self.dirty = true;
                }
                InputEvent::Moved { x, y } => {
                    let (col, row) = geom.point_to_cell(x, y);
                    if let Some(id) = self.root.mouse(col, row, true) {
                        self.focused = Some(id);
                        self.root.sync_focused(self.focused);
                    }
                    self.dirty = true;
                }
                InputEvent::PointerUp {
                    button: PointerButton::Primary,
                    ..
                }
                | InputEvent::PointerCancel { .. } => {
                    self.pointer_down = false;
                }
                InputEvent::Scroll {
                    x,
                    y,
                    dx,
                    dy,
                    is_line_delta,
                } => {
                    let (col, row) = geom.point_to_cell(x, y);
                    let scale = if is_line_delta { 1.0 } else { 1.0 / 16.0 };
                    let dx_cells = (-dx * scale).round() as i32;
                    let dy_cells = (-dy * scale).round() as i32;
                    if (dx_cells != 0 || dy_cells != 0)
                        && self.root.scroll_at(col, row, dx_cells, dy_cells)
                    {
                        self.dirty = true;
                    }
                }
                InputEvent::Key {
                    state: KeyState::Pressed,
                    key,
                    modifiers,
                    ..
                } => {
                    if let Some(key_event) = translate_key(&key, modifiers) {
                        self.dispatch_key(key_event);
                    }
                }
                InputEvent::TextInput { text } => {
                    for ch in text.chars() {
                        let key_event = KeyEvent::new_with_kind(
                            CrosstermKeyCode::Char(ch),
                            KeyModifiers::NONE,
                            KeyEventKind::Press,
                        );
                        self.dispatch_key(key_event);
                    }
                }
                _ => {}
            }
        }
        handled_any
    }

    fn dispatch_key(&mut self, key: KeyEvent) {
        if key.code == CrosstermKeyCode::Tab {
            let mut chain = Vec::new();
            self.root.collect_focus(&mut chain);
            if !chain.is_empty() {
                let next = match self
                    .focused
                    .and_then(|f| chain.iter().position(|&x| x == f))
                {
                    Some(idx) if key.modifiers.contains(KeyModifiers::SHIFT) => {
                        chain[(idx + chain.len() - 1) % chain.len()]
                    }
                    Some(idx) => chain[(idx + 1) % chain.len()],
                    None => chain[0],
                };
                self.focused = Some(next);
                self.root.sync_focused(self.focused);
                self.dirty = true;
            }
            return;
        }
        if let Some(target) = self.focused {
            if self.root.handle_key(target, &key) {
                self.dirty = true;
            }
        } else {
            let mut chain = Vec::new();
            self.root.collect_focus(&mut chain);
            if let Some(&first) = chain.first()
                && self.root.handle_key(first, &key)
            {
                self.focused = Some(first);
                self.root.sync_focused(self.focused);
                self.dirty = true;
            }
        }
    }

    fn render_buffer(&mut self) -> Buffer {
        let geom = self.rasterizer.geometry();
        self.root.set_frame(screen_points(geom.cols, geom.rows));
        let mut buf = Buffer::empty(Rect::new(0, 0, geom.cols, geom.rows));
        let cursor = Cell::new(None);
        let scroll_ops = RefCell::new(Vec::<ScrollOp>::new());
        let links = RefCell::new(Vec::<(Rect, String)>::new());
        let ctx = DrawCtx {
            env: &self.env,
            theme: &self.theme,
            focused: self.focused,
            cursor: &cursor,
            picker: None,
            tick: self.renderer.tick(),
            scroll_ops: &scroll_ops,
            links: &links,
        };
        self.root.render(&mut buf, &ctx);
        buf
    }

    fn capture_buffer(&mut self, buf: &Buffer) -> Result<CapturedFrame, TuiCaptureFailure> {
        self.rasterizer
            .rasterize(buf, &self.theme, self.color)
            .map_err(TuiCaptureFailure)
    }
}

impl OffscreenSession for TuiOffscreenSession {
    type Profile = TuiFrameProfile;

    fn pump_at(&mut self, _at: Instant, capture: bool) -> PumpOutcome<Self::Profile> {
        let ran = self.tasks.drain();
        self.fire_appear_hooks();
        let input = self.apply_input_events();
        self.drain_focus_requests();

        let renderer_dirty = self.renderer.dirty().replace(false);
        let rebuilt = self.dirty || renderer_dirty || ran > 0 || input;
        self.dirty = false;

        let buf = self.render_buffer();
        let geom = self.rasterizer.geometry();
        let (frame, hdr_frame) = if capture {
            match self.capture_buffer(&buf) {
                Ok(CapturedFrame::Sdr(sdr)) => (Some(sdr), None),
                Ok(CapturedFrame::Hdr(hdr)) => (None, Some(hdr)),
                Err(error) => {
                    tracing::error!("{error}");
                    (None, None)
                }
            }
        } else {
            (None, None)
        };

        PumpOutcome {
            rebuilt,
            profile: TuiFrameProfile {
                cols: geom.cols,
                rows: geom.rows,
            },
            tree_update: None,
            content_types: BTreeMap::new(),
            frame,
            hdr_frame,
            device_lost: false,
            ui_focus: None,
        }
    }

    fn is_settled(&self) -> bool {
        !self.dirty
            && !self.renderer.dirty().get()
            && self.pending_events.is_empty()
            && !self.tasks.has_pending()
    }

    fn is_settled_except_perpetual(&self) -> bool {
        self.is_settled()
    }

    fn has_pending_semantic_update(&self) -> bool {
        false
    }

    fn perform_accessibility_action(&mut self, _request: ActionRequest) -> bool {
        false
    }

    fn push_input_event(&mut self, event: InputEvent) {
        self.pending_events.push_back(event);
        self.dirty = true;
    }

    fn request_redraw(&mut self) {
        self.dirty = true;
    }

    fn clear_ui_focus(&mut self) -> bool {
        if self.focused.take().is_some() {
            self.root.sync_focused(None);
            self.dirty = true;
            true
        } else {
            false
        }
    }

    fn wait_for_local_work(&self, timeout: Duration) -> bool {
        self.tasks.wait(timeout)
    }
}

impl MountedSession for TuiOffscreenSession {
    type Failure = TuiCaptureFailure;

    fn frame_alpha(&self) -> FrameAlpha {
        FrameAlpha::Premultiplied
    }

    fn await_content(&mut self, at: Instant, deadline: Duration) -> Result<(), ContentError> {
        let deadline_end = Instant::now() + deadline;
        let ledger = self.ledger.clone();
        let tasks = Rc::clone(&self.tasks);
        let mut wait_fut = pin!(ledger.wait(
            deadline,
            std::future::poll_fn(|_| {
                if Instant::now() >= deadline_end {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            }),
            || {
                for _ in 0..MAX_SETTLE_PASSES {
                    let outcome = self.pump_at(at, false);
                    if !outcome.rebuilt && self.is_settled_except_perpetual() {
                        break;
                    }
                }
                std::future::ready(())
            },
        ));

        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        loop {
            let _ = tasks.drain();
            match wait_fut.as_mut().poll(&mut cx) {
                Poll::Ready(result) => return result,
                Poll::Pending => {
                    let remaining = deadline_end.saturating_duration_since(Instant::now());
                    let step = remaining.min(Duration::from_millis(5));
                    if !step.is_zero() {
                        let _ = tasks.wait(step);
                    }
                }
            }
        }
    }

    fn capture_at(&mut self, at: Instant) -> Result<Capture, Self::Failure> {
        let _ = self.pump_at(at, false);
        let buf = self.render_buffer();
        let frame = self.capture_buffer(&buf)?;
        Ok(Capture {
            frame,
            alpha: self.frame_alpha(),
        })
    }
}

/// Runs one preview capture on `waterui-tui` and writes its output according
/// to `config`.
///
/// This is the entry point generated preview binaries call for
/// `water preview --backend tui`.
///
/// # Errors
/// Returns [`PreviewError`] if mounting, settling owed content, rasterizing,
/// or writing the preview output fails.
pub fn run(
    compose: impl FnOnce(Environment) -> Environment,
    view: impl Fn() -> AnyView + 'static,
    resources: ResourceContext,
    config: PreviewRunConfig,
) -> Result<(), PreviewError> {
    let _ = ensure_executors();
    let mut env = Environment::new();
    let scheme = match config.color_scheme() {
        Some(PreviewColorScheme::Light) => ColorScheme::Light,
        Some(PreviewColorScheme::Dark) | None => ColorScheme::Dark,
    };
    env.insert(resources);
    env.insert(ContentLedger::new());
    install_system_font_collection(&mut env);
    install_terminal_theme_for_scheme(&mut env, scheme);

    let env = compose(env);
    let mut session = TuiOffscreenRenderer::new().mount(
        view,
        &env,
        waterui_preview_host::mount_request(&config),
    )?;
    waterui_preview_host::drive(&mut session, config.mode(), config.content_deadline())?;
    Ok(())
}

fn translate_key(
    code: &InputKeyCode,
    modifiers: waterui_backend_core::input::Modifiers,
) -> Option<KeyEvent> {
    let mut mods = KeyModifiers::NONE;
    if modifiers.shift {
        mods |= KeyModifiers::SHIFT;
    }
    if modifiers.control {
        mods |= KeyModifiers::CONTROL;
    }
    if modifiers.alt {
        mods |= KeyModifiers::ALT;
    }
    if modifiers.super_key {
        mods |= KeyModifiers::SUPER;
    }
    let key_code = match code {
        InputKeyCode::Character(text) => {
            let mut chars = text.chars();
            let ch = chars.next()?;
            if chars.next().is_some() {
                return None;
            }
            CrosstermKeyCode::Char(ch)
        }
        InputKeyCode::Named(name) => match name.as_str() {
            "Enter" => CrosstermKeyCode::Enter,
            "Tab" => CrosstermKeyCode::Tab,
            "Backspace" => CrosstermKeyCode::Backspace,
            "Delete" => CrosstermKeyCode::Delete,
            "Escape" => CrosstermKeyCode::Esc,
            "ArrowLeft" => CrosstermKeyCode::Left,
            "ArrowRight" => CrosstermKeyCode::Right,
            "ArrowUp" => CrosstermKeyCode::Up,
            "ArrowDown" => CrosstermKeyCode::Down,
            "Home" => CrosstermKeyCode::Home,
            "End" => CrosstermKeyCode::End,
            "PageUp" => CrosstermKeyCode::PageUp,
            "PageDown" => CrosstermKeyCode::PageDown,
            "Space" => CrosstermKeyCode::Char(' '),
            _ => return None,
        },
        InputKeyCode::Unidentified => return None,
    };
    Some(KeyEvent::new_with_kind(key_code, mods, KeyEventKind::Press))
}
