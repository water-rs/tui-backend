//! Verifies every enabled `waterui-catalog` preview case renders cleanly
//! through `TuiOffscreenRenderer` without panicking.

use std::time::{Duration, Instant};

use waterui_backend_core::offscreen::{
    CapturedFrame, MountRequest, MountedSession as _, OffscreenMount as _,
};
use waterui_core::layout::Size;
use waterui_core::{AnyView, Environment, View};
use waterui_tui::preview::TuiOffscreenRenderer;

fn render_case<V: View>(name: &str, build: impl Fn() -> V + 'static) {
    let renderer = TuiOffscreenRenderer::new();
    let request = MountRequest::new(Size::new(360.0, 240.0), 1.0);
    let env = Environment::new();
    let mut session = renderer
        .mount(move || AnyView::new(build()), &env, request)
        .unwrap_or_else(|err| panic!("{name}: mount failed: {err}"));
    let at = Instant::now();
    session
        .await_content(at, Duration::from_secs(5))
        .unwrap_or_else(|err| panic!("{name}: await_content failed: {err}"));
    let capture = session
        .capture_at(at)
        .unwrap_or_else(|err| panic!("{name}: capture failed: {err}"));
    match capture.frame {
        CapturedFrame::Sdr(frame) => {
            assert_eq!(
                (frame.width(), frame.height()),
                (360, 240),
                "{name}: unexpected frame size"
            );
            assert!(
                !frame.rgba_data().is_empty(),
                "{name}: captured frame was empty"
            );
        }
        CapturedFrame::Hdr(_) => panic!("{name}: expected SDR frame"),
    }
}

#[test]
fn all_enabled_catalog_cases_render_without_panicking() {
    use waterui_catalog::{containers, controls, effects, presentation, primitives, structure};

    type CatalogCase = (&'static str, fn() -> AnyView);
    let cases: &[CatalogCase] = &[
        ("primitives::text_multilingual", || {
            AnyView::new(primitives::text_multilingual())
        }),
        ("primitives::text_styles", || {
            AnyView::new(primitives::text_styles())
        }),
        ("primitives::color_swatches", || {
            AnyView::new(primitives::color_swatches())
        }),
        ("primitives::spacer_between", || {
            AnyView::new(primitives::spacer_between())
        }),
        ("primitives::divider_horizontal", || {
            AnyView::new(primitives::divider_horizontal())
        }),
        ("primitives::shape_basic", || {
            AnyView::new(primitives::shape_basic())
        }),
        ("effects::opacity_half", || {
            AnyView::new(effects::opacity_half())
        }),
        ("effects::scale_enlarged", || {
            AnyView::new(effects::scale_enlarged())
        }),
        ("effects::rotation_quarter", || {
            AnyView::new(effects::rotation_quarter())
        }),
        ("effects::offset_shifted", || {
            AnyView::new(effects::offset_shifted())
        }),
        ("effects::shadow_drop", || {
            AnyView::new(effects::shadow_drop())
        }),
        ("effects::border_outline", || {
            AnyView::new(effects::border_outline())
        }),
        ("effects::clip_shape_circle", || {
            AnyView::new(effects::clip_shape_circle())
        }),
        ("controls::overview", || AnyView::new(controls::overview())),
        ("controls::button_styles", || {
            AnyView::new(controls::button_styles())
        }),
        ("controls::link_basic", || {
            AnyView::new(controls::link_basic())
        }),
        ("controls::toggle_states", || {
            AnyView::new(controls::toggle_states())
        }),
        ("controls::slider_value", || {
            AnyView::new(controls::slider_value())
        }),
        ("controls::stepper_value", || {
            AnyView::new(controls::stepper_value())
        }),
        ("controls::text_field_filled", || {
            AnyView::new(controls::text_field_filled())
        }),
        ("controls::progress_styles", || {
            AnyView::new(controls::progress_styles())
        }),
        ("controls::button_sizes", || {
            AnyView::new(controls::button_sizes())
        }),
        ("controls::button_disabled", || {
            AnyView::new(controls::button_disabled())
        }),
        ("controls::text_field_multiline", || {
            AnyView::new(controls::text_field_multiline())
        }),
        ("containers::label_title", || {
            AnyView::new(containers::label_title())
        }),
        ("containers::gradient_linear", || {
            AnyView::new(containers::gradient_linear())
        }),
        ("containers::stroked_shape_outline", || {
            AnyView::new(containers::stroked_shape_outline())
        }),
        ("containers::badge_count", || {
            AnyView::new(containers::badge_count())
        }),
        ("containers::card_content", || {
            AnyView::new(containers::card_content())
        }),
        ("containers::disclosure_collapsed", || {
            AnyView::new(containers::disclosure_collapsed())
        }),
        ("containers::picker_menu", || {
            AnyView::new(containers::picker_menu())
        }),
        ("containers::picker_segmented", || {
            AnyView::new(containers::picker_segmented())
        }),
        ("containers::picker_radio", || {
            AnyView::new(containers::picker_radio())
        }),
        ("containers::picker_wheel", || {
            AnyView::new(containers::picker_wheel())
        }),
        ("containers::scroll_vertical", || {
            AnyView::new(containers::scroll_vertical())
        }),
        ("containers::material_background_regular", || {
            AnyView::new(containers::material_background_regular())
        }),
        ("containers::floating_surface", || {
            AnyView::new(containers::floating_surface())
        }),
        ("containers::ignore_safe_area_all", || {
            AnyView::new(containers::ignore_safe_area_all())
        }),
        ("containers::mask_text", || {
            AnyView::new(containers::mask_text())
        }),
        ("containers::avatar_initials", || {
            AnyView::new(containers::avatar_initials())
        }),
        ("containers::table_columns", || {
            AnyView::new(containers::table_columns())
        }),
        ("presentation::dialog_confirm", || {
            AnyView::new(presentation::dialog_confirm())
        }),
        ("presentation::snackbar_host_host", || {
            AnyView::new(presentation::snackbar_host_host())
        }),
        ("presentation::color_picker_accent", || {
            AnyView::new(presentation::color_picker_accent())
        }),
        ("presentation::date_picker_date", || {
            AnyView::new(presentation::date_picker_date())
        }),
        ("presentation::calendar_month", || {
            AnyView::new(presentation::calendar_month())
        }),
        ("presentation::multi_date_picker_selected", || {
            AnyView::new(presentation::multi_date_picker_selected())
        }),
        ("structure::secure_field_filled", || {
            AnyView::new(structure::secure_field_filled())
        }),
        ("structure::menu_items", || {
            AnyView::new(structure::menu_items())
        }),
        ("structure::pager_pages", || {
            AnyView::new(structure::pager_pages())
        }),
        ("structure::resizable_split_horizontal", || {
            AnyView::new(structure::resizable_split_horizontal())
        }),
        ("structure::list_rows", || {
            AnyView::new(structure::list_rows())
        }),
        ("structure::navigation_stack_root", || {
            AnyView::new(structure::navigation_stack_root())
        }),
        ("structure::tabs_three", || {
            AnyView::new(structure::tabs_three())
        }),
        ("structure::glass_background_regular", || {
            AnyView::new(structure::glass_background_regular())
        }),
        ("structure::sheet_presented", || {
            AnyView::new(structure::sheet_presented())
        }),
        ("structure::anchored_overlay_popover", || {
            AnyView::new(structure::anchored_overlay_popover())
        }),
        ("structure::fixed_container_stacks", || {
            AnyView::new(structure::fixed_container_stacks())
        }),
        ("structure::list_row_label_value", || {
            AnyView::new(structure::list_row_label_value())
        }),
        ("structure::navigation_view_titled", || {
            AnyView::new(structure::navigation_view_titled())
        }),
        ("structure::material_group_grouped", || {
            AnyView::new(structure::material_group_grouped())
        }),
        ("structure::dynamic_range_standard", || {
            AnyView::new(structure::dynamic_range_standard())
        }),
        ("structure::lazy_container_for_each", || {
            AnyView::new(structure::lazy_container_for_each())
        }),
        ("structure::filtered_blur", || {
            AnyView::new(structure::filtered_blur())
        }),
        ("structure::navigation_split_sidebar_detail", || {
            AnyView::new(structure::navigation_split_sidebar_detail())
        }),
    ];

    for &(name, build) in cases {
        render_case(name, build);
    }
}
