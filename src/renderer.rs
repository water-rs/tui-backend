//! Realizes WaterUI views into the terminal [`Node`] tree through
//! [`NativeBackend`].
//!
//! Each native component and metadata wrapper routes statically through
//! [`Realize`] to its [`NativeBackend`] method on [`TuiBackend`]; composite
//! views expand through `View::body` until they reach a realized payload.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use nami::{Computed, Signal, SignalExt};
use waterui_accessibility::{
    AccessibilityAdjustable, AccessibilityChildren, AccessibilityCustomActions,
    AccessibilityGeometry, AccessibilityHidden, AccessibilityHint, AccessibilityIdentifier,
    AccessibilityLabel, AccessibilityLiveRegion, AccessibilityRole, AccessibilityState,
    AccessibilityStateSignal, AccessibilityValue,
};
use waterui_animation::animation::FrameRateVote;
use waterui_backend_core::{
    Child, ChildView, DynamicNode, NativeBackend, NativeBackendFamily, Realize, report_unprovided,
};
use waterui_controls::anchored_overlay::AnchoredOverlay;
use waterui_controls::badge::BadgeConfig;
use waterui_controls::button::ButtonConfig;
use waterui_controls::card::CardConfig;
use waterui_controls::disclosure::DisclosureConfig;
use waterui_controls::divider::Divider;
use waterui_controls::progress::{ProgressConfig, ProgressStyle};
use waterui_controls::secure::{DynamicRangeMetadata, Secure as SecureFlag};
use waterui_controls::sheet::Sheet;
use waterui_controls::tooltip::Tooltip;
use waterui_core::backend::ErasedPayload;
use waterui_core::layout::{HorizontalAlignment, LayoutPriority, StretchAxis};
use waterui_core::metadata::MetadataKey;
use waterui_core::views::SharedAnyViews;
use waterui_core::{Dynamic, Environment, Metadata, NativeView, Retain, Str, View};
use waterui_graphics::color::Color;
use waterui_graphics::{GpuRuntime, Gradient};
use waterui_interaction::cursor::Cursor;
use waterui_interaction::drag_drop::{Draggable, DropDestination};
use waterui_interaction::event::{LifeCycle, LifeCycleHook, OnEvent, TaskHook};
use waterui_interaction::focus::Focused;
use waterui_interaction::gesture::GestureObserver;
use waterui_interaction::interaction::{Hittable, Selected};
use waterui_interaction::key::OnKeyPress;
use waterui_layout::container::{FixedContainer, LazyContainer};
use waterui_layout::pager::PagerConfig;
use waterui_layout::report_size::ReportSize;
use waterui_layout::resizable_split::ResizableSplitConfig;
use waterui_layout::safe_area::IgnoreSafeArea;
use waterui_layout::scroll::{ScrollTarget, ScrollView};
use waterui_layout::spacer::Spacer;
use waterui_layout::stack::{Axis, VStackLayout};
use waterui_shape::background::{GlassBackground, MaterialBackground, MaterialGroup};
use waterui_shape::border::Border;
use waterui_shape::filter::Opacity;
use waterui_shape::floating::Floating;
use waterui_shape::style::{Offset, Rotation, Scale, Shadow};
use waterui_shape::{ClipShape, Mask, ResolvedShape, ResolvedStrokedShape};
use waterui_structural_transition::TransitionSpec;
use waterui_text::TextConfig;
use waterui_text::styled::StyledStr;

use crate::gpu::{GpuState, ImageUnderlay};
use crate::node::{FieldState, Kind, LazyState, Node, ScrollState, SecureState, TabEntry};
use crate::units::{PT_PER_COL, PT_PER_ROW};

/// Lazy `GpuRuntime` initialization: `Untried` until the first GPU leaf is
/// realized, then either `Ready` or `Unavailable` for the rest of the
/// renderer's life.
enum GpuInit {
    Untried,
    Ready(GpuRuntime),
    Unavailable,
}

/// Shared state carried by [`TuiBackend`] and [`TuiRenderer`].
pub struct TuiState {
    /// Set by signal watchers; the event loop redraws when raised.
    pub dirty: Rc<Cell<bool>>,
    /// Animation frame counter; the event loop advances it while `animated`
    /// holds so indeterminate progress spinners move.
    pub tick: Cell<u64>,
    /// Number of live animation sources — `Loading` spinners contribute once
    /// at realization; `GpuState` nodes enter and leave as their surface asks
    /// for frames. The event loop runs an 80 ms frame timer while it is nonzero.
    pub animated: Rc<Cell<u32>>,
    /// Wake target handed to GPU/scene redraw handles; installed by the event
    /// loop before dispatch.
    waker: RefCell<Option<Arc<dyn Fn() + Send + Sync>>>,
    next_focus: Cell<u32>,
    appear: RefCell<Vec<(LifeCycleHook, Environment)>>,
    focus_requests: Rc<RefCell<Vec<u32>>>,
    gpu: RefCell<GpuInit>,
}

impl Default for TuiState {
    fn default() -> Self {
        Self {
            dirty: Rc::new(Cell::new(true)),
            tick: Cell::new(0),
            animated: Rc::new(Cell::new(0)),
            waker: RefCell::new(None),
            next_focus: Cell::new(0),
            appear: RefCell::new(Vec::new()),
            focus_requests: Rc::new(RefCell::new(Vec::new())),
            gpu: RefCell::new(GpuInit::Untried),
        }
    }
}

impl TuiState {
    fn next_focus(&self) -> u32 {
        let id = self.next_focus.get();
        self.next_focus.set(id + 1);
        id
    }

    /// Subscribes `signal` to the dirty flag; the guard lives on `node`.
    fn watch<S: Signal>(&self, signal: &S, node: &mut Node) {
        let dirty = self.dirty.clone();
        node.guards
            .push(Box::new(signal.watch(move |_| dirty.set(true))));
    }

    fn waker(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        self.waker.borrow().clone()
    }

    /// Drains pending `Appear` lifecycle hooks.
    pub fn take_appear_hooks(&self) -> Vec<(LifeCycleHook, Environment)> {
        core::mem::take(&mut *self.appear.borrow_mut())
    }

    /// Drains focus ids queued by `.focused(true)` bindings.
    pub fn take_focus_requests(&self) -> Vec<u32> {
        core::mem::take(&mut *self.focus_requests.borrow_mut())
    }

    /// Returns the shared GPU runtime, initializing it on first use.
    ///
    /// `None` means no usable GPU adapter exists on this host; GPU-backed
    /// nodes then draw a placeholder instead of panicking.
    fn gpu(&self) -> Option<GpuRuntime> {
        {
            let mut init = self.gpu.borrow_mut();
            if matches!(*init, GpuInit::Untried) {
                *init = match pollster::block_on(GpuRuntime::new()) {
                    Ok(runtime) => GpuInit::Ready(runtime),
                    Err(error) => {
                        tracing::warn!("GPU runtime unavailable: {error}");
                        GpuInit::Unavailable
                    }
                };
            }
        }
        match &*self.gpu.borrow() {
            GpuInit::Ready(runtime) => Some(runtime.clone()),
            _ => None,
        }
    }
}

/// The TUI [`NativeBackend`] handle, shared across dynamic and lazy subtrees.
#[derive(Clone)]
pub struct TuiBackend {
    state: Rc<TuiState>,
}

impl TuiBackend {
    fn unrealized(&self, payload: &str, env: &Environment) -> Node {
        report_unprovided("waterui-tui", payload);
        Node::empty(env)
    }

    fn passthrough<C: ChildView<Self>>(&mut self, child: C, env: &Environment) -> Node {
        child.realize(self, env, ())
    }
}

impl NativeBackendFamily for TuiBackend {
    type Output = Node;
    type Ctx = ();
    type Backend<'a> = Self;

    fn reborrow(backend: &mut Self) -> Self {
        backend.clone()
    }
}

/// Offscreen renderer that mounts WaterUI views onto a terminal cell grid and
/// (with the `preview` feature) rasterizes them into RGBA pixel frames.
#[cfg(any(waterui_feature = "capture", feature = "preview"))]
#[derive(Debug, Default, Clone, Copy)]
pub struct TuiOffscreenRenderer;

#[cfg(any(waterui_feature = "capture", feature = "preview"))]
impl TuiOffscreenRenderer {
    /// Creates a new offscreen TUI renderer.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

#[cfg(all(waterui_feature = "capture", feature = "preview"))]
impl waterui_capture::ViewRenderer for TuiOffscreenRenderer {
    fn render_to_rgba<V: View>(
        &self,
        view: V,
        env: &Environment,
        request: waterui_capture::RenderRequest,
    ) -> impl core::future::Future<
        Output = Result<waterui_capture::RenderResult, waterui_capture::RenderError>,
    > {
        core::future::ready(crate::preview::render_view_to_rgba(view, env, request))
    }
}

#[cfg(all(waterui_feature = "capture", not(feature = "preview")))]
impl waterui_capture::ViewRenderer for TuiOffscreenRenderer {
    fn render_to_rgba<V: View>(
        &self,
        _view: V,
        _env: &Environment,
        _request: waterui_capture::RenderRequest,
    ) -> impl core::future::Future<
        Output = Result<waterui_capture::RenderResult, waterui_capture::RenderError>,
    > {
        core::future::ready(Err(waterui_capture::RenderError::Host(
            "enable the `preview` feature on `waterui-tui` for offscreen RGBA capture".to_owned(),
        )))
    }
}

struct TuiDynamicNode {
    backend: TuiBackend,
    slot: Rc<RefCell<Node>>,
    env: Environment,
}

impl<C: ChildView<TuiBackend>> DynamicNode<C> for TuiDynamicNode {
    fn update(&self, update: nami::watcher::Context<C>) {
        let mut backend = self.backend.clone();
        *self.slot.borrow_mut() = update.into_value().realize(&mut backend, &self.env, ());
        self.backend.state.dirty.set(true);
    }
}

macro_rules! passthrough_metadata {
    ($( $(#[cfg($cfg:meta)])* $method:ident: $ty:ty ),* $(,)?) => {
        $(
            $(#[cfg($cfg)])*
            fn $method<C: ChildView<Self>>(
                &mut self,
                metadata: Metadata<$ty, C>,
                env: &Environment,
                (): (),
            ) -> Node {
                self.passthrough(metadata.content, env)
            }
        )*
    };
}

macro_rules! passthrough_parent_metadata {
    ($( $(#[cfg($cfg:meta)])* $method:ident<$slot:ident>: $ty:ty ),* $(,)?) => {
        $(
            $(#[cfg($cfg)])*
            fn $method<$slot: ChildView<Self>, C: ChildView<Self>>(
                &mut self,
                metadata: Metadata<$ty, C>,
                env: &Environment,
                (): (),
            ) -> Node {
                self.passthrough(metadata.content, env)
            }
        )*
    };
}

impl NativeBackend for TuiBackend {
    type Output = Node;
    type Ctx = ();
    type Family = Self;
    #[cfg(waterui_feature = "webview")]
    type WebViewController = waterui_backend_core::webview::UnavailableWebViewController;
    #[cfg(waterui_feature = "capture")]
    type Offscreen = TuiOffscreenRenderer;

    fn with_family<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        f(self)
    }

    #[cfg(waterui_feature = "webview")]
    fn web_view_controller(&self) -> Self::WebViewController {
        waterui_backend_core::webview::UnavailableWebViewController
    }

    #[cfg(waterui_feature = "capture")]
    fn offscreen(&self, _env: &Environment) -> Self::Offscreen {
        TuiOffscreenRenderer
    }

    // ---- Leaves ---------------------------------------------------------

    fn empty(&mut self, (): (), env: &Environment, (): ()) -> Node {
        Node::empty(env)
    }

    fn label(&mut self, native: Str, env: &Environment, (): ()) -> Node {
        let stretch = native.stretch_axis();
        let mut node = Node::new(
            Kind::Text {
                content: Computed::constant(StyledStr::plain(native)),
                alignment: Computed::constant(HorizontalAlignment::Leading),
                line_limit: Computed::constant(None),
            },
            env,
        );
        node.stretch = stretch;
        node
    }

    fn text(&mut self, native: TextConfig, env: &Environment, (): ()) -> Node {
        let stretch = native.stretch_axis();
        let (content, alignment, line_limit, _selectable) = native.into_parts();
        let mut node = Node::new(
            Kind::Text {
                content: content.clone(),
                alignment: alignment.clone(),
                line_limit: line_limit.clone(),
            },
            env,
        );
        node.stretch = stretch;
        self.state.watch(&content, &mut node);
        self.state.watch(&alignment, &mut node);
        self.state.watch(&line_limit, &mut node);
        node
    }

    #[cfg(waterui_feature = "highlight")]
    fn code(&mut self, native: waterui_text::code::CodeConfig, env: &Environment, (): ()) -> Node {
        let stretch = native.stretch_axis();
        let content = native.highlighted(env);
        let mut node = Node::new(
            Kind::Text {
                content: content.clone(),
                alignment: Computed::constant(HorizontalAlignment::Leading),
                line_limit: Computed::constant(None),
            },
            env,
        );
        node.stretch = stretch;
        self.state.watch(&content, &mut node);
        node
    }

    fn spacer(&mut self, native: Spacer, env: &Environment, (): ()) -> Node {
        let stretch = native.stretch_axis();
        let mut node = Node::new(
            Kind::Spacer {
                min_length: native.min_length(),
            },
            env,
        );
        node.stretch = stretch;
        node.priority = Spacer::DEFAULT_LAYOUT_PRIORITY;
        node
    }

    fn divider(&mut self, _native: Divider, env: &Environment, (): ()) -> Node {
        // Stacks install their axis into the child environment; a divider
        // inside an `HStack` draws vertically.
        let vertical = matches!(env.get::<Axis>(), Some(Axis::Horizontal));
        let mut node = Node::new(Kind::Divider { vertical }, env);
        node.stretch = if vertical {
            StretchAxis::Vertical
        } else {
            StretchAxis::Horizontal
        };
        node
    }

    fn color(&mut self, native: Color, env: &Environment, (): ()) -> Node {
        let stretch = native.stretch_axis();
        let signal = native.resolve(env);
        let mut node = Node::new(Kind::Fill(signal.clone()), env);
        node.stretch = stretch;
        self.state.watch(&signal, &mut node);
        node
    }

    fn shape(&mut self, native: ResolvedShape, env: &Environment, (): ()) -> Node {
        let stretch = native.stretch_axis();
        let fill = native.fill().clone();
        let mut node = Node::new(Kind::Gradient(fill.clone()), env);
        node.stretch = stretch;
        self.state.watch(&fill, &mut node);
        node
    }

    fn stroked_shape(&mut self, native: ResolvedStrokedShape, env: &Environment, (): ()) -> Node {
        let stretch = native.stretch_axis();
        let paint = native.paint().clone();
        let mut node = Node::new(Kind::Gradient(paint.clone()), env);
        node.stretch = stretch;
        self.state.watch(&paint, &mut node);
        node
    }

    fn gradient(&mut self, native: Gradient, env: &Environment, (): ()) -> Node {
        let stretch = native.stretch_axis();
        let paint = native.resolve(env);
        let mut node = Node::new(Kind::Gradient(paint.clone()), env);
        node.stretch = stretch;
        self.state.watch(&paint, &mut node);
        node
    }

    #[cfg(any(waterui_feature = "gpu", waterui_feature = "cpu"))]
    fn shader_paint(
        &mut self,
        native: waterui_graphics::ShaderPaintView,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let mut node = Node::new(
            Kind::Gpu(Box::new(GpuState::shader_paint(
                native,
                env,
                self.state.waker(),
                self.state.animated.clone(),
            ))),
            env,
        );
        node.stretch = stretch;
        node
    }

    #[cfg(waterui_feature = "canvas")]
    fn canvas(
        &mut self,
        native: waterui_graphics::backend::CanvasView,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let mut node = Node::new(
            Kind::Gpu(Box::new(GpuState::canvas(
                native,
                env,
                self.state.waker(),
                self.state.animated.clone(),
            ))),
            env,
        );
        node.stretch = stretch;
        node
    }

    #[cfg(waterui_feature = "gpu")]
    fn gpu(
        &mut self,
        native: waterui_graphics::backend::GpuContentLeaf,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let mut node = Node::new(
            Kind::Gpu(Box::new(GpuState::new(
                native,
                self.state.gpu(),
                env,
                self.state.waker(),
                self.state.animated.clone(),
            ))),
            env,
        );
        node.stretch = stretch;
        node
    }

    #[cfg(waterui_feature = "gpu")]
    fn external_frame(
        &mut self,
        _native: waterui_graphics::gpu::external::ExternalFrameView,
        env: &Environment,
        (): (),
    ) -> Node {
        self.unrealized("waterui_graphics::ExternalFrameView", env)
    }

    #[cfg(waterui_feature = "video")]
    fn video(
        &mut self,
        _native: waterui_backend_core::video::video::NativeVideoConfig,
        env: &Environment,
        (): (),
    ) -> Node {
        self.unrealized("waterui_video::Video", env)
    }

    #[cfg(waterui_feature = "video")]
    fn video_player(
        &mut self,
        _native: waterui_backend_core::video::video::NativeVideoPlayerConfig,
        env: &Environment,
        (): (),
    ) -> Node {
        self.unrealized("waterui_video::VideoPlayer", env)
    }

    #[cfg(waterui_feature = "camera")]
    fn camera_preview(
        &mut self,
        _native: waterui_backend_core::media::camera::CameraPreviewConfig,
        env: &Environment,
        (): (),
    ) -> Node {
        self.unrealized("waterui_media::camera::CameraPreview", env)
    }

    #[cfg(waterui_feature = "webview")]
    fn web_view(
        &mut self,
        _native: waterui_backend_core::webview::WebViewOpen,
        env: &Environment,
        (): (),
    ) -> Node {
        self.unrealized("waterui_webview::WebView", env)
    }

    #[cfg(waterui_feature = "map")]
    fn map(
        &mut self,
        _native: waterui_backend_core::map::MapConfig,
        env: &Environment,
        (): (),
    ) -> Node {
        self.unrealized("waterui_map::Map", env)
    }

    // ---- Controls -------------------------------------------------------

    #[cfg(waterui_feature = "avatar")]
    fn avatar<C: ChildView<Self>>(
        &mut self,
        mut native: waterui_controls::avatar::AvatarConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        if let Some(fallback) = native.take_fallback() {
            return fallback.realize(self, env, ());
        }
        let text = native
            .monogram()
            .cloned()
            .unwrap_or_else(|| native.spoken().clone());
        let styled = text.map(StyledStr::plain).computed();
        let mut node = Node::new(
            Kind::Text {
                content: styled.clone(),
                alignment: Computed::constant(HorizontalAlignment::Center),
                line_limit: Computed::constant(std::num::NonZeroUsize::new(1)),
            },
            env,
        );
        self.state.watch(&styled, &mut node);
        node
    }

    fn button<C: ChildView<Self>>(
        &mut self,
        native: ButtonConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let (label, action, style, _size) = native.into_parts();
        let mut node = Node::new(
            Kind::Button {
                action: RefCell::new(action),
                style,
            },
            env,
        );
        node.children.push(label.build().realize(self, env, ()));
        node.focus = Some(self.state.next_focus());
        node.stretch = stretch;
        node
    }

    #[cfg(waterui_feature = "link")]
    fn link<C: ChildView<Self>>(
        &mut self,
        native: waterui_controls::link::LinkConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let (label, url) = native.into_parts();
        let url_str = url.map(|u| u.as_str().to_owned()).computed();
        let mut node = Node::new(
            Kind::Link {
                url: url_str.clone(),
            },
            env,
        );
        node.children.push(label.build().realize(self, env, ()));
        node.focus = Some(self.state.next_focus());
        node.stretch = stretch;
        self.state.watch(&url_str, &mut node);
        node
    }

    fn badge<C: ChildView<Self>>(
        &mut self,
        native: BadgeConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        native.content.realize(self, env, ())
    }

    fn card<C: ChildView<Self>>(
        &mut self,
        native: CardConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let mut children = Vec::new();
        if let Some(title) = native.title {
            children.push(Realize::child(self, title, env, ()));
        }
        if let Some(subtitle) = native.subtitle {
            children.push(Realize::child(self, subtitle, env, ()));
        }
        children.push(native.content.realize(self, env, ()));
        if children.len() == 1 {
            return children.pop().unwrap();
        }
        let mut node = Node::new(Kind::Container(Box::new(VStackLayout::default())), env);
        node.children = children;
        node
    }

    fn disclosure<C: ChildView<Self>>(
        &mut self,
        native: DisclosureConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let (header, content, expanded) = native.into_parts();
        let mut node = Node::new(
            Kind::Disclosure {
                expanded: expanded.clone(),
            },
            env,
        );
        node.children.push(header.build().realize(self, env, ()));
        node.children.push(content.build().realize(self, env, ()));
        node.focus = Some(self.state.next_focus());
        node.stretch = stretch;
        self.state.watch(&expanded, &mut node);
        node
    }

    fn progress<C: ChildView<Self>>(
        &mut self,
        native: ProgressConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let (label, value_label, value, style, _four_color) = native.into_parts();
        if matches!(style, ProgressStyle::Loading) {
            self.state.animated.set(self.state.animated.get() + 1);
        }
        let mut node = Node::new(
            Kind::Progress {
                value: value.clone(),
                style,
                bar: Cell::new((0, 0)),
            },
            env,
        );
        node.children.push(label.realize(self, env, ()));
        node.children.push(value_label.realize(self, env, ()));
        node.stretch = stretch;
        self.state.watch(&value, &mut node);
        node
    }

    #[cfg(waterui_feature = "toggle")]
    fn toggle<C: ChildView<Self>>(
        &mut self,
        native: waterui_controls::toggle::ToggleConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let label = native.label().build();
        let value = native.toggle().clone();
        let style = native.style();
        let mut node = Node::new(
            Kind::Toggle {
                value: value.clone(),
                style,
            },
            env,
        );
        node.children.push(label.realize(self, env, ()));
        node.focus = Some(self.state.next_focus());
        node.stretch = stretch;
        self.state.watch(&value, &mut node);
        node
    }

    #[cfg(waterui_feature = "slider")]
    fn slider<C: ChildView<Self>>(
        &mut self,
        native: waterui_controls::slider::SliderConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let (label, min_value_label, max_value_label, range, value, _size, _formatter, step) =
            native.into_parts();
        let mut node = Node::new(
            Kind::Slider {
                value: value.clone(),
                range: range.clone(),
                step: step.clone(),
                track: Cell::new((0, 0)),
            },
            env,
        );
        node.children.push(label.build().realize(self, env, ()));
        node.children.push(min_value_label.realize(self, env, ()));
        node.children.push(max_value_label.realize(self, env, ()));
        node.focus = Some(self.state.next_focus());
        node.stretch = stretch;
        self.state.watch(&value, &mut node);
        self.state.watch(&range, &mut node);
        node
    }

    #[cfg(waterui_feature = "stepper")]
    fn stepper<C: ChildView<Self>>(
        &mut self,
        native: waterui_controls::stepper::StepperConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let label = native.label().build();
        let value = native.value().clone();
        let step = native.step().clone();
        let range = native.range().clone();
        let formatter = native.value_formatter().cloned();
        let mut node = Node::new(
            Kind::Stepper {
                value: value.clone(),
                step: step.clone(),
                range: range.clone(),
                formatter: formatter.clone(),
            },
            env,
        );
        node.children.push(label.realize(self, env, ()));
        node.focus = Some(self.state.next_focus());
        node.stretch = stretch;
        self.state.watch(&value, &mut node);
        self.state.watch(&step, &mut node);
        self.state.watch(&range, &mut node);
        if let Some(formatter) = &formatter {
            self.state.watch(formatter, &mut node);
        }
        node
    }

    #[cfg(waterui_feature = "text-field")]
    fn text_field<C: ChildView<Self>>(
        &mut self,
        native: waterui_controls::text_field::TextFieldConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let label = native.label().accessibility_label();
        let value = native.value().clone();
        let prompt = native.prompt().content();
        let on_submit = native.on_submit().cloned();
        let cursor = value.snapshot().to_plain().chars().count();
        let mut node = Node::new(
            Kind::Field(FieldState {
                label: label.clone(),
                value: value.clone(),
                prompt: prompt.clone(),
                cursor: Cell::new(cursor),
                on_submit,
            }),
            env,
        );
        node.focus = Some(self.state.next_focus());
        node.stretch = stretch;
        self.state.watch(&value, &mut node);
        self.state.watch(&prompt, &mut node);
        self.state.watch(&label, &mut node);
        node
    }

    #[cfg(waterui_feature = "secure-field")]
    fn secure_field<C: ChildView<Self>>(
        &mut self,
        native: waterui_backend_core::form::secure::SecureFieldConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let label = native.label().accessibility_label();
        let value = native.value().clone();
        let on_submit = native.on_submit().cloned();
        let cursor = value.snapshot().expose().chars().count();
        let mut node = Node::new(
            Kind::Secure(SecureState {
                label: label.clone(),
                value: value.clone(),
                cursor: Cell::new(cursor),
                on_submit,
            }),
            env,
        );
        node.focus = Some(self.state.next_focus());
        node.stretch = stretch;
        self.state.watch(&value, &mut node);
        self.state.watch(&label, &mut node);
        node
    }

    #[cfg(waterui_feature = "picker")]
    fn picker<C: ChildView<Self>>(
        &mut self,
        native: waterui_backend_core::form::picker::PickerConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        native.label().build().realize(self, env, ())
    }

    #[cfg(waterui_feature = "color-picker")]
    fn color_picker<C: ChildView<Self>>(
        &mut self,
        native: waterui_backend_core::form::picker::color::ColorPickerConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        native.label().build().realize(self, env, ())
    }

    #[cfg(waterui_feature = "date-picker")]
    fn date_picker<C: ChildView<Self>>(
        &mut self,
        native: waterui_backend_core::form::picker::date::DatePickerConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        native.label().build().realize(self, env, ())
    }

    #[cfg(waterui_feature = "multi-date-picker")]
    fn multi_date_picker<C: ChildView<Self>>(
        &mut self,
        native: waterui_backend_core::form::picker::multi_date::MultiDatePickerConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        native.label().build().realize(self, env, ())
    }

    #[cfg(waterui_feature = "calendar")]
    fn calendar<C: ChildView<Self>>(
        &mut self,
        native: waterui_backend_core::form::calendar::CalendarConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        native.label().build().realize(self, env, ())
    }

    #[cfg(waterui_feature = "menu")]
    fn menu<C: ChildView<Self>>(
        &mut self,
        native: waterui_controls::menu::ResolvedMenu<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        native.label.build().realize(self, env, ())
    }

    // ---- Containers -----------------------------------------------------

    fn scroll<C: ChildView<Self>>(
        &mut self,
        native: ScrollView<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let (axis, content, controller, offset) = native.into_inner().into_parts();
        let requested = Rc::new(Cell::new(None));
        let guard = controller.map(|controller| {
            let generation = controller.generation();
            // `ScrollRequest::animation` is an engine hint a cell grid cannot
            // honor; the target alone is applied as a jump, the same way user
            // wheel scrolls land instantly.
            let request = controller.request();
            let slot = requested.clone();
            let dirty = self.state.dirty.clone();
            generation.watch(move |_| {
                if let ScrollTarget::Point(point) = request.snapshot().target() {
                    slot.set(Some((
                        (point.x / PT_PER_COL).round() as i32,
                        (point.y / PT_PER_ROW).round() as i32,
                    )));
                    dirty.set(true);
                }
            })
        });
        let mut node = Node::new(
            Kind::Scroll(ScrollState {
                axis,
                offset: Cell::new((0, 0)),
                extent: Cell::new((0, 0)),
                requested,
                binding: offset,
                drawn: Cell::new(None),
            }),
            env,
        );
        node.children.push(content.realize(self, env, ()));
        node.focus = Some(self.state.next_focus());
        node.stretch = stretch;
        if let Some(guard) = guard {
            node.guards.push(Box::new(guard));
        }
        node
    }

    fn pager<C: ChildView<Self>>(
        &mut self,
        native: PagerConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let (selection, pages, _show_indicator) = native.into_parts();
        let snapshot = pages.snapshot();
        let selected_id = selection.snapshot();
        if let Some(page) = snapshot
            .range()
            .find(|&index| snapshot.get_id(index) == Some(selected_id))
            .and_then(|index| snapshot.get_view(index))
            .or_else(|| snapshot.range().next().and_then(|i| snapshot.get_view(i)))
        {
            page.realize(self, env, ())
        } else {
            Node::empty(env)
        }
    }

    fn resizable_split<C: ChildView<Self>>(
        &mut self,
        native: ResizableSplitConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let (_axis, _divider, _policy, panes) = native.into_parts();
        let mut node = Node::new(Kind::Container(Box::new(VStackLayout::default())), env);
        node.children = panes
            .into_iter()
            .map(|pane| pane.content.realize(self, env, ()))
            .collect();
        node.stretch = stretch;
        node
    }

    fn fixed_container<C: ChildView<Self>>(
        &mut self,
        native: FixedContainer<Vec<C>>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let (layout, contents) = native.into_inner();
        let mut node = Node::new(Kind::Container(layout), env);
        // Z-order: every child but the topmost renders behind later siblings.
        // Marking them `ImageUnderlay` lets image nodes become real kitty
        // placements below the text layer — that is what `background(image)`
        // produces.
        let last = contents.len().saturating_sub(1);
        node.children = contents
            .into_iter()
            .enumerate()
            .map(|(i, view)| {
                if i < last {
                    let mut underlay = env.clone();
                    underlay.insert(ImageUnderlay);
                    view.realize(self, &underlay, ())
                } else {
                    view.realize(self, env, ())
                }
            })
            .collect();
        node.stretch = stretch;
        node
    }

    fn lazy_container<C: ChildView<Self>>(
        &mut self,
        native: LazyContainer<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let (layout, contents) = native.into_inner();
        let into_child: fn(C) -> Child<Self> = C::into_child;
        let contents = SharedAnyViews::from(contents.map_views(into_child));
        let children = Rc::new(RefCell::new(materialize(&contents, self, env)));

        // Rebuild materialized children in place when the collection changes.
        // Node state under the replaced range is discarded — the same
        // trade-off `Dynamic` makes.
        let children_slot = children.clone();
        let contents_slot = contents.clone();
        let env_slot = env.clone();
        let dirty = self.state.dirty.clone();
        let backend_slot = self.clone();
        let guard = contents.watch(.., move |_ctx, _change| {
            let mut backend = backend_slot.clone();
            *children_slot.borrow_mut() = materialize(&contents_slot, &mut backend, &env_slot);
            dirty.set(true);
        });

        let mut node = Node::new(
            Kind::Lazy(LazyState {
                layout,
                contents,
                children,
            }),
            env,
        );
        node.stretch = stretch;
        node.guards.push(Box::new(guard));
        node
    }

    fn dynamic<C: ChildView<Self>>(
        &mut self,
        native: Dynamic<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let slot = Rc::new(RefCell::new(Node::empty(env)));
        TuiDynamicNode {
            backend: self.clone(),
            slot: slot.clone(),
            env: env.clone(),
        }
        .connect(native);
        let mut node = Node::new(Kind::Dynamic(slot), env);
        node.stretch = stretch;
        node
    }

    #[cfg(waterui_feature = "effects")]
    fn filtered<C: ChildView<Self>>(
        &mut self,
        native: waterui_graphics::backend::FilteredView<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        // A terminal has no filter engine; the effect drops while the content
        // and its reactive subscriptions survive.
        let mut node = native.content.realize(self, env, ());
        node.retained.push(Retain::new(native.guards));
        node
    }

    #[cfg(waterui_feature = "list")]
    fn list<C: ChildView<Self>>(
        &mut self,
        native: waterui_controls::list::ListConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let snapshot = native.contents().snapshot();
        let mut node = Node::new(Kind::Container(Box::new(VStackLayout::default())), env);
        node.children = snapshot
            .range()
            .filter_map(|index| snapshot.get_view(index))
            .map(|child| child.realize(self, env, ()))
            .collect();
        node.stretch = stretch;
        node
    }

    #[cfg(waterui_feature = "list")]
    fn list_row<C: ChildView<Self>>(
        &mut self,
        native: waterui_controls::list::ListRowConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let (label, ..) = native.into_parts();
        label.build().realize(self, env, ())
    }

    #[cfg(waterui_feature = "table")]
    fn table<C: ChildView<Self>>(
        &mut self,
        native: waterui_controls::table::TableConfig<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let snapshot = native.rows().snapshot();
        let mut node = Node::new(Kind::Container(Box::new(VStackLayout::default())), env);
        node.children = snapshot
            .range()
            .filter_map(|index| snapshot.get_view(index))
            .flat_map(waterui_controls::table::TableRow::into_cells)
            .map(|cell| cell.realize(self, env, ()))
            .collect();
        node.stretch = stretch;
        node
    }

    #[cfg(waterui_feature = "navigation")]
    fn navigation_view<C: ChildView<Self>>(
        &mut self,
        native: waterui_backend_core::navigation::ResolvedNavigationView<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let (content, nav) = native.split_content();
        let bar = nav.into_bar();
        let hidden = bar.hidden.clone();
        let mut node = Node::new(
            Kind::NavBar {
                hidden: hidden.clone(),
            },
            env,
        );
        let title_node = match bar.title {
            Some(title) => Realize::child(self, title, env, ()),
            None => Node::empty(env),
        };
        node.children.push(title_node);
        node.children.push(content.realize(self, env, ()));
        node.stretch = stretch;
        self.state.watch(&hidden, &mut node);
        node
    }

    #[cfg(waterui_feature = "navigation")]
    fn navigation_stack<C: ChildView<Self>>(
        &mut self,
        native: waterui_backend_core::navigation::NavigationStackLayout<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let root = native.resolve(env);
        self.navigation_view(root, env, ())
    }

    #[cfg(waterui_feature = "navigation")]
    fn navigation_split<C: ChildView<Self>>(
        &mut self,
        native: waterui_backend_core::navigation::split::NavigationSplitLayout<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let (primary, placeholder, primary_sel, content, secondary_sel, detail, ..) =
            native.into_parts();
        let mut node = Node::new(Kind::Container(Box::new(VStackLayout::default())), env);
        node.children.push(primary.build().realize(self, env, ()));
        if let Some(selected) = primary_sel.snapshot() {
            if let Some(content) = &content {
                node.children
                    .push(self.navigation_view(content.build(selected), env, ()));
            }
            if secondary_sel.is_none() {
                node.children
                    .push(self.navigation_view(detail.build(selected), env, ()));
            }
        } else {
            node.children
                .push(placeholder.build().realize(self, env, ()));
        }
        if let Some(selected) = secondary_sel.as_ref().and_then(Signal::snapshot) {
            node.children
                .push(self.navigation_view(detail.build(selected), env, ()));
        }
        node.stretch = stretch;
        node
    }

    #[cfg(waterui_feature = "navigation")]
    fn tabs<C: ChildView<Self>>(
        &mut self,
        native: waterui_backend_core::navigation::tab::TabsLayout<C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let stretch = native.stretch_axis();
        let (selection, tabs, _style, _minimize, _accessory) = native.into_parts();
        let snapshot = tabs.snapshot();
        let mut entries = Vec::with_capacity(snapshot.len());
        let mut labels = Vec::with_capacity(snapshot.len());
        let mut contents = Vec::with_capacity(snapshot.len());
        for index in snapshot.range() {
            let (Some(id), Some(tab)) = (snapshot.get_id(index), snapshot.get_view(index)) else {
                continue;
            };
            entries.push(TabEntry {
                id,
                enabled: tab.enabled().clone(),
                badge: tab.badge().cloned(),
            });
            labels.push(tab.label().build().realize(self, env, ()));
            contents.push(tab.content().build().realize(self, env, ()));
        }
        let mut node = Node::new(
            Kind::Tabs {
                selection: selection.clone(),
                tabs: entries,
            },
            env,
        );
        node.children = labels.into_iter().chain(contents).collect();
        node.focus = Some(self.state.next_focus());
        node.stretch = stretch;
        self.state.watch(&selection, &mut node);
        node
    }

    // ---- Metadata -------------------------------------------------------

    fn environment<C: ChildView<Self>>(
        &mut self,
        metadata: Metadata<Environment, C>,
        _env: &Environment,
        (): (),
    ) -> Node {
        metadata.content.realize(self, &metadata.value, ())
    }

    fn layout_priority<C: ChildView<Self>>(
        &mut self,
        metadata: Metadata<LayoutPriority, C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let mut node = metadata.content.realize(self, env, ());
        node.priority = metadata.value.get();
        node
    }

    fn retain<C: ChildView<Self>>(
        &mut self,
        mut metadata: Metadata<Retain, C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let mut node = metadata.content.realize(self, env, ());
        metadata.value.resolve(&node.env);
        node.retained.push(metadata.value);
        node
    }

    fn lifecycle_hook<C: ChildView<Self>>(
        &mut self,
        metadata: Metadata<LifeCycleHook, C>,
        env: &Environment,
        (): (),
    ) -> Node {
        // `Appear` runs after the first drawn frame; `Disappear` hooks are
        // retained on the node and would need a drop-env to run — the TUI
        // backend keeps them alive but never fires them.
        if metadata.value.lifecycle() == LifeCycle::Appear {
            self.state
                .appear
                .borrow_mut()
                .push((metadata.value, env.clone()));
        }
        metadata.content.realize(self, env, ())
    }

    // `.focused(binding)` — two-way focus: the event loop writes the binding
    // when the subtree gains/loses focus (`sync_focused`), and a `true` write
    // queues a request to move focus to its first focusable descendant.
    fn focused<C: ChildView<Self>>(
        &mut self,
        metadata: Metadata<Focused, C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let mut node = metadata.content.realize(self, env, ());
        let binding = metadata.value.0;
        let mut ids = Vec::new();
        node.collect_focus(&mut ids);
        if let Some(&id) = ids.first() {
            let queue = self.state.focus_requests.clone();
            let dirty = self.state.dirty.clone();
            node.guards.push(Box::new(binding.watch(move |ctx| {
                if *ctx.value() {
                    queue.borrow_mut().push(id);
                    dirty.set(true);
                }
            })));
        }
        node.focus_signal = Some(binding);
        node
    }

    // `.offset(x, y)` — a visual translation; applied in `set_frame`.
    fn offset<C: ChildView<Self>>(
        &mut self,
        metadata: Metadata<Offset, C>,
        env: &Environment,
        (): (),
    ) -> Node {
        let node = metadata.content.realize(self, env, ());
        node.offset
            .set((metadata.value.x().snapshot(), metadata.value.y().snapshot()));
        node
    }

    // Accessibility metadata is recorded semantics: a terminal has no screen
    // reader, so it passes straight through to the content. The remaining
    // metadata keys are visual or platform semantics with no terminal
    // realization — a cell grid has no shadows, rotations, drag sessions,
    // context menus, or HDR — so they pass through to their wrapped content.
    passthrough_metadata!(
        report_size: ReportSize,
        frame_rate: FrameRateVote,
        task_hook: TaskHook,
        on_event: OnEvent,
        on_key_press: OnKeyPress,
        gesture_observer: GestureObserver,
        selected: Selected,
        accessibility_adjustable: AccessibilityAdjustable,
        accessibility_children: AccessibilityChildren,
        accessibility_custom_actions: AccessibilityCustomActions,
        accessibility_geometry: AccessibilityGeometry,
        accessibility_hidden: AccessibilityHidden,
        accessibility_hint: AccessibilityHint,
        accessibility_identifier: AccessibilityIdentifier,
        accessibility_label: AccessibilityLabel,
        accessibility_live_region: AccessibilityLiveRegion,
        accessibility_role: AccessibilityRole,
        accessibility_state: AccessibilityState,
        accessibility_state_signal: AccessibilityStateSignal,
        accessibility_value: AccessibilityValue,
        transition: TransitionSpec,
        opacity: Opacity,
        scale: Scale,
        rotation: Rotation,
        shadow: Shadow,
        border: Border,
        clip_shape: ClipShape,
        material_background: MaterialBackground,
        glass_background: GlassBackground,
        material_group: MaterialGroup,
        floating: Floating,
        ignore_safe_area: IgnoreSafeArea,
        cursor: Cursor,
        tooltip: Tooltip,
        draggable: Draggable,
        drop_destination: DropDestination,
        hittable: Hittable,
        secure: SecureFlag,
        dynamic_range: DynamicRangeMetadata,
        #[cfg(waterui_feature = "dialog")]
        dialog: waterui_controls::dialog::Dialog,
        #[cfg(waterui_feature = "navigation")]
        navigation_link_hint: waterui_backend_core::navigation::NavigationLinkHint,
        #[cfg(waterui_feature = "navigation")]
        navigation_transition_source: waterui_backend_core::navigation::NavigationTransitionSource,
        #[cfg(waterui_feature = "navigation")]
        navigation_transition_destination: waterui_backend_core::navigation::NavigationTransitionDestination,
    );

    passthrough_parent_metadata!(
        mask<S>: Mask<S>,
        anchored_overlay<S>: AnchoredOverlay<S>,
        sheet<S>: Sheet<S>,
        #[cfg(waterui_feature = "menu")]
        resolved_context_menu<S>: waterui_controls::context_menu::ResolvedContextMenu<S>,
        #[cfg(waterui_feature = "snackbar")]
        snackbar_host<S>: waterui_controls::snackbar::SnackbarHostConfig<S>,
    );

    fn provided<T: NativeView + 'static>(&mut self, _native: T, env: &Environment, (): ()) -> Node {
        self.unrealized(core::any::type_name::<T>(), env)
    }

    fn provided_dyn(&mut self, native: ErasedPayload<'_>, env: &Environment, (): ()) -> Node {
        self.unrealized(native.type_name(), env)
    }

    fn provided_metadata<K: MetadataKey, C: ChildView<Self>>(
        &mut self,
        _metadata: Metadata<K, C>,
        env: &Environment,
        (): (),
    ) -> Node {
        self.unrealized(core::any::type_name::<K>(), env)
    }

    fn provided_metadata_dyn(
        &mut self,
        metadata: ErasedPayload<'_>,
        env: &Environment,
        (): (),
    ) -> Node {
        self.unrealized(metadata.type_name(), env)
    }
}

/// The terminal renderer: realizes a view tree once through [`Realize`], then
/// lets nodes update themselves through nami signals.
pub struct TuiRenderer {
    backend: TuiBackend,
}

impl Default for TuiRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl TuiRenderer {
    /// Creates a renderer backed by [`TuiBackend`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            backend: TuiBackend {
                state: Rc::new(TuiState::default()),
            },
        }
    }

    /// The dirty flag raised by watchers.
    #[must_use]
    pub fn dirty(&self) -> Rc<Cell<bool>> {
        self.backend.state.dirty.clone()
    }

    /// Drains `Appear` lifecycle hooks collected during the last dispatch.
    pub fn take_appear_hooks(&mut self) -> Vec<(LifeCycleHook, Environment)> {
        self.backend.state.take_appear_hooks()
    }

    /// Whether this host can rasterize GPU content (images, mesh gradients,
    /// shader surfaces). `false` means those nodes draw a placeholder.
    pub fn gpu_available(&self) -> bool {
        self.backend.state.gpu().is_some()
    }

    /// Realizes a view into the root node through [`Realize`].
    pub fn dispatch<V: View>(&mut self, view: V, env: &Environment) -> Node {
        Realize::child(&mut self.backend, view, env, ())
    }

    /// Drains focus ids queued by `.focused(true)` bindings.
    pub fn take_focus_requests(&mut self) -> Vec<u32> {
        self.backend.state.take_focus_requests()
    }

    /// Whether animated nodes (loading spinners, animating GPU surfaces)
    /// exist.
    pub fn animated(&self) -> bool {
        self.backend.state.animated.get() > 0
    }

    /// Installs the wake target GPU/scene redraw handles call when they
    /// request a frame between event-loop iterations. Must be set before
    /// [`Self::dispatch`].
    pub fn set_waker(&mut self, waker: Arc<dyn Fn() + Send + Sync>) {
        *self.backend.state.waker.borrow_mut() = Some(waker);
    }

    /// The current animation frame counter.
    pub fn tick(&self) -> u64 {
        self.backend.state.tick.get()
    }

    /// Advances the animation frame counter.
    pub fn bump_tick(&self) {
        let tick = &self.backend.state.tick;
        tick.set(tick.get() + 1);
    }
}

fn materialize(
    contents: &SharedAnyViews<Child<TuiBackend>>,
    backend: &mut TuiBackend,
    env: &Environment,
) -> Vec<Node> {
    let snapshot = contents.snapshot();
    snapshot
        .range()
        .filter_map(|index| snapshot.get_view(index))
        .map(|view| view.realize(backend, env, ()))
        .collect()
}
