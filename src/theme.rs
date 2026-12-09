//! Terminal theme: installs WaterUI's theme slots into an [`Environment`].
//!
//! Components resolve colors through `Store<SomeColor, Computed<WorkingColor>>`
//! and fonts through `Store<SomeFontSlot, Computed<ResolvedFont>>`. The terminal
//! has no system palette to bridge, so this module installs dark and light
//! palettes mapped from the usual WaterUI defaults; applications can install a
//! custom `waterui` theme on top afterwards — the slots are ordinary
//! environment entries.

use nami::Computed;
use waterui_controls::toggle::ToggleStyle;
use waterui_core::Environment;
use waterui_core::env::Store;
use waterui_graphics::color::token::{
    Accent, AccentContainer, AccentForeground, Background, Border, DisabledForeground, Error,
    ErrorForeground, Foreground, MutedForeground, SelectionContainer, SelectionForeground, Surface,
    SurfaceVariant, Tertiary, TertiaryContainer, TertiaryForeground, UnemphasizedSelection,
};
use waterui_graphics::color::{ColorScheme, Srgb, WorkingColor};
use waterui_text::font::{Body, Caption, FontSlot, Footnote, Headline, Subheadline, Title};

fn color(red: u8, green: u8, blue: u8) -> Computed<WorkingColor> {
    Computed::constant(
        Srgb::new(
            f32::from(red) / 255.0,
            f32::from(green) / 255.0,
            f32::from(blue) / 255.0,
        )
        .resolve(),
    )
}

/// Installs the default dark terminal palette and font slots into `env`.
///
/// Interactive terminals are overwhelmingly dark-mode and a cell grid cannot
/// express subtle elevation anyway, so the default biases toward legible
/// foreground/accent contrast. For an explicit light or dark scheme (such as
/// offscreen preview renders), call [`install_terminal_theme_for_scheme`].
pub fn install_terminal_theme(env: &mut Environment) {
    install_terminal_theme_for_scheme(env, ColorScheme::Dark);
}

/// Installs the terminal palette for `scheme` and font slots into `env`.
pub fn install_terminal_theme_for_scheme(env: &mut Environment, scheme: ColorScheme) {
    match scheme {
        ColorScheme::Dark => {
            env.insert(Store::<Background, _>::new(color(24, 24, 28)));
            env.insert(Store::<Surface, _>::new(color(38, 38, 44)));
            env.insert(Store::<SurfaceVariant, _>::new(color(50, 50, 58)));
            env.insert(Store::<Border, _>::new(color(90, 90, 100)));
            env.insert(Store::<Foreground, _>::new(color(235, 235, 240)));
            env.insert(Store::<MutedForeground, _>::new(color(150, 150, 160)));
            env.insert(Store::<TertiaryForeground, _>::new(color(115, 115, 128)));
            env.insert(Store::<DisabledForeground, _>::new(color(95, 95, 108)));
            env.insert(Store::<Accent, _>::new(color(90, 160, 250)));
            env.insert(Store::<AccentContainer, _>::new(color(40, 80, 140)));
            env.insert(Store::<AccentForeground, _>::new(color(10, 14, 20)));
            env.insert(Store::<Tertiary, _>::new(color(180, 140, 250)));
            env.insert(Store::<TertiaryContainer, _>::new(color(70, 50, 100)));
            env.insert(Store::<SelectionContainer, _>::new(color(60, 110, 180)));
            env.insert(Store::<SelectionForeground, _>::new(color(245, 245, 250)));
            env.insert(Store::<UnemphasizedSelection, _>::new(color(54, 62, 76)));
            env.insert(Store::<Error, _>::new(color(240, 96, 96)));
            env.insert(Store::<ErrorForeground, _>::new(color(20, 10, 10)));
        }
        ColorScheme::Light => {
            env.insert(Store::<Background, _>::new(color(248, 248, 250)));
            env.insert(Store::<Surface, _>::new(color(236, 238, 242)));
            env.insert(Store::<SurfaceVariant, _>::new(color(222, 225, 232)));
            env.insert(Store::<Border, _>::new(color(156, 162, 174)));
            env.insert(Store::<Foreground, _>::new(color(24, 26, 32)));
            env.insert(Store::<MutedForeground, _>::new(color(96, 102, 116)));
            env.insert(Store::<TertiaryForeground, _>::new(color(126, 132, 146)));
            env.insert(Store::<DisabledForeground, _>::new(color(148, 154, 166)));
            env.insert(Store::<Accent, _>::new(color(24, 104, 212)));
            env.insert(Store::<AccentContainer, _>::new(color(208, 226, 250)));
            env.insert(Store::<AccentForeground, _>::new(color(250, 252, 255)));
            env.insert(Store::<Tertiary, _>::new(color(116, 68, 204)));
            env.insert(Store::<TertiaryContainer, _>::new(color(232, 220, 252)));
            env.insert(Store::<SelectionContainer, _>::new(color(186, 214, 248)));
            env.insert(Store::<SelectionForeground, _>::new(color(18, 24, 36)));
            env.insert(Store::<UnemphasizedSelection, _>::new(color(214, 220, 230)));
            env.insert(Store::<Error, _>::new(color(204, 42, 42)));
            env.insert(Store::<ErrorForeground, _>::new(color(255, 250, 250)));
        }
    }

    env.insert(Store::<ColorScheme, _>::new(Computed::constant(scheme)));
    ToggleStyle::install_default(ToggleStyle::Checkbox, env);

    // Graphics bookkeeping: nodes allocate kitty image ids and queue protocol
    // bytes here; the event loop drains them into each presented frame.
    if env.get::<crate::kitty::KittyChannel>().is_none() {
        env.insert(crate::kitty::KittyChannel::default());
    }

    // Terminals render every face in the same cell grid; the type scale still
    // matters because weight is the one axis a terminal can express.
    env.insert(Store::<Body, _>::new(Computed::constant(Body::DEFAULT)));
    env.insert(Store::<Title, _>::new(Computed::constant(Title::DEFAULT)));
    env.insert(Store::<Headline, _>::new(Computed::constant(
        Headline::DEFAULT,
    )));
    env.insert(Store::<Subheadline, _>::new(Computed::constant(
        Subheadline::DEFAULT,
    )));
    env.insert(Store::<Caption, _>::new(Computed::constant(
        Caption::DEFAULT,
    )));
    env.insert(Store::<Footnote, _>::new(Computed::constant(
        Footnote::DEFAULT,
    )));
}
