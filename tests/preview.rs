//! Headless offscreen preview tests (`--features preview`): verifies
//! `TuiOffscreenRenderer`, `TuiOffscreenSession`, `preview::run`, light and
//! dark color schemes, PNG encoding, HDR captures, and input replay.

#![cfg(feature = "preview")]

use std::time::{Duration, Instant};

use nami::{Signal as _, binding};
use waterui_backend_core::input::InputEvent;
use waterui_backend_core::offscreen::{
    CaptureColor, CapturedFrame, FrameAlpha, MountRequest, MountedSession as _,
    OffscreenMount as _, OffscreenSession as _,
};
use waterui_controls::divider::Divider;
use waterui_controls::{button, progress, toggle};
use waterui_core::layout::{Size, UnitPoint};
use waterui_core::{AnyView, Environment};
use waterui_graphics::Gradient;
use waterui_graphics::color::{Color, ColorScheme, Srgb};
use waterui_layout::stack::vstack;
use waterui_preview_protocol::run::{PreviewColorScheme, PreviewRunConfig, PreviewRunMode};
use waterui_resources::ResourceContext;
use waterui_text::text::text;
use waterui_tui::install_terminal_theme_for_scheme;
use waterui_tui::preview::{self, TuiOffscreenRenderer};

fn sample_view() -> AnyView {
    let checked = binding(true);
    let red = Color::from(Srgb::new(1.0, 0.0, 0.0));
    let blue = Color::from(Srgb::new(0.0, 0.0, 1.0));
    AnyView::new(vstack((
        text("WaterUI TUI Preview").bold(true),
        Divider,
        button("Primary").action(|| {}),
        toggle("Enabled", &checked),
        progress(0.65),
        Gradient::linear(
            vec![(0.0, red), (1.0, blue)],
            UnitPoint::new(0.0, 0.5),
            UnitPoint::new(1.0, 0.5),
        ),
    )))
}

fn count_distinct_pixels(rgba: &[u8]) -> usize {
    use std::collections::HashSet;
    rgba.as_chunks::<4>()
        .0
        .iter()
        .map(|&px| u32::from_ne_bytes(px))
        .collect::<HashSet<_>>()
        .len()
}

fn corner_luma(rgba: &[u8]) -> u16 {
    u16::from(rgba[0]) + u16::from(rgba[1]) + u16::from(rgba[2])
}

#[test]
fn offscreen_renderer_produces_crisp_light_and_dark_frames() {
    let renderer = TuiOffscreenRenderer::new();
    let request = MountRequest::new(Size::new(320.0, 240.0), 2.0);

    let mut dark_env = Environment::new();
    install_terminal_theme_for_scheme(&mut dark_env, ColorScheme::Dark);
    let mut dark_session = renderer
        .mount(sample_view, &dark_env, request)
        .expect("mount dark");
    let at = Instant::now();
    dark_session
        .await_content(at, Duration::from_secs(5))
        .expect("settle dark");
    let dark_capture = dark_session.capture_at(at).expect("capture dark");
    assert_eq!(dark_capture.alpha, FrameAlpha::Premultiplied);
    let CapturedFrame::Sdr(dark_frame) = dark_capture.frame else {
        panic!("expected SDR dark frame");
    };
    assert_eq!(dark_frame.width(), 640);
    assert_eq!(dark_frame.height(), 480);

    let mut light_env = Environment::new();
    install_terminal_theme_for_scheme(&mut light_env, ColorScheme::Light);
    let mut light_session = renderer
        .mount(sample_view, &light_env, request)
        .expect("mount light");
    light_session
        .await_content(at, Duration::from_secs(5))
        .expect("settle light");
    let light_capture = light_session.capture_at(at).expect("capture light");
    let CapturedFrame::Sdr(light_frame) = light_capture.frame else {
        panic!("expected SDR light frame");
    };
    assert_eq!(light_frame.width(), 640);
    assert_eq!(light_frame.height(), 480);

    assert!(
        count_distinct_pixels(dark_frame.rgba_data()) > 10,
        "dark frame should contain rendered glyphs, chrome, and gradient colors"
    );
    assert!(
        count_distinct_pixels(light_frame.rgba_data()) > 10,
        "light frame should contain rendered glyphs, chrome, and gradient colors"
    );
    assert!(
        corner_luma(light_frame.rgba_data()) > corner_luma(dark_frame.rgba_data()) + 300,
        "light background should be significantly brighter than dark background"
    );
}

#[test]
fn preview_run_writes_valid_png_for_light_and_dark() {
    let dir = std::env::temp_dir().join(format!("waterui-tui-preview-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");

    for (name, scheme) in [
        ("dark.png", PreviewColorScheme::Dark),
        ("light.png", PreviewColorScheme::Light),
    ] {
        let out_path = dir.join(name);
        let config = PreviewRunConfig::new(
            320.0,
            240.0,
            PreviewRunMode::Image {
                output: out_path.clone(),
            },
            Duration::from_secs(5),
        )
        .with_scale(2.0)
        .with_color_scheme(scheme);
        let resources = ResourceContext::new(dir.join("assets"), dir.join("fonts"));

        preview::run(|env| env, sample_view, resources, config).expect("preview::run");

        let bytes = std::fs::read(&out_path).expect("read PNG");
        assert!(!bytes.is_empty(), "PNG should be non-empty");
        let decoded = image::load_from_memory(&bytes)
            .expect("decode PNG")
            .to_rgba8();
        assert_eq!(decoded.dimensions(), (640, 480));
        assert!(count_distinct_pixels(decoded.as_raw()) > 10);
        let _ = std::fs::remove_file(&out_path);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn offscreen_session_supports_hdr_and_input_replay() {
    let checked = binding(false);
    let checked_view = checked.clone();
    let renderer = TuiOffscreenRenderer::new();
    let request =
        MountRequest::new(Size::new(240.0, 96.0), 1.0).with_color(CaptureColor::HdrDisplayP3);
    let env = Environment::new();
    let mut session = renderer
        .mount(
            move || AnyView::new(toggle("Interactive", &checked_view)),
            &env,
            request,
        )
        .expect("mount hdr");
    let at = Instant::now();
    session
        .await_content(at, Duration::from_secs(5))
        .expect("settle");
    let before = session.capture_at(at).expect("capture before");
    let CapturedFrame::Hdr(before_hdr) = before.frame else {
        panic!("expected HDR frame");
    };
    assert_eq!((before_hdr.width(), before_hdr.height()), (240, 96));

    session.push_input_event(InputEvent::TextInput {
        text: " ".to_owned(),
    });
    session
        .await_content(at, Duration::from_secs(5))
        .expect("settle after key");
    assert!(checked.snapshot(), "Space key should toggle binding");

    let after = session.capture_at(at).expect("capture after");
    let CapturedFrame::Hdr(after_hdr) = after.frame else {
        panic!("expected HDR frame");
    };
    assert_ne!(
        before_hdr.rgba(),
        after_hdr.rgba(),
        "toggling should visually change the captured pixels"
    );
}
