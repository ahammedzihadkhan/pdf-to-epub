//! Calm, flat theme: hairline borders, no shadows or glow. Teal primary chosen for 4.5:1+ text contrast.
use iced::theme::Palette;
use iced::widget::{button, container, pick_list, progress_bar, scrollable, text};
use iced::{color, Background, Border, Color, Shadow, Theme};

pub struct Colors {
    pub bg: Color,
    pub sidebar: Color,
    pub card: Color,
    pub track: Color,
    pub border: Color,
    pub text: Color,
    pub muted: Color,
    pub primary: Color,
    pub primary_hi: Color,
    pub on_primary: Color,
    pub soft: Color,
    pub success: Color,
    pub warn: Color,
    pub danger: Color,
}

pub const LIGHT: Colors = Colors {
    bg: color!(0xF8FAFC),
    sidebar: color!(0xF1F5F9),
    card: color!(0xFFFFFF),
    track: color!(0xE9EEF4),
    border: color!(0xE2E8F0),
    text: color!(0x0F172A),
    muted: color!(0x475569),
    primary: color!(0x0F766E),
    primary_hi: color!(0x115E59),
    on_primary: color!(0xFFFFFF),
    soft: color!(0xF0FDFA),
    success: color!(0x15803D),
    warn: color!(0xB45309),
    danger: color!(0xB91C1C),
};

pub const DARK: Colors = Colors {
    bg: color!(0x0F1419),
    sidebar: color!(0x0B0F14),
    card: color!(0x161B22),
    track: color!(0x1F252E),
    border: color!(0x2A313C),
    text: color!(0xE6EDF3),
    muted: color!(0x9AA4B2),
    primary: color!(0x2DD4BF),
    primary_hi: color!(0x5EEAD4),
    on_primary: color!(0x042F2E),
    soft: color!(0x12302D),
    success: color!(0x4ADE80),
    warn: color!(0xFBBF24),
    danger: color!(0xF87171),
};

pub fn themes() -> (Theme, Theme) {
    let mk = |name: &str, c: &Colors| {
        Theme::custom(
            name.to_string(),
            Palette { background: c.bg, text: c.text, primary: c.primary, success: c.success, danger: c.danger },
        )
    };
    (mk("Calm Light", &LIGHT), mk("Calm Dark", &DARK))
}

pub fn pal(t: &Theme) -> &'static Colors {
    if t.extended_palette().is_dark { &DARK } else { &LIGHT }
}

fn bordered(bg: Color, border: Color, radius: f32) -> container::Style {
    container::Style {
        background: Some(bg.into()),
        border: Border { color: border, width: 1.0, radius: radius.into() },
        ..Default::default()
    }
}

pub fn page(t: &Theme) -> container::Style {
    container::Style { background: Some(pal(t).bg.into()), text_color: Some(pal(t).text), ..Default::default() }
}

pub fn sidebar(t: &Theme) -> container::Style {
    container::Style { background: Some(pal(t).sidebar.into()), ..Default::default() }
}

pub fn card(t: &Theme) -> container::Style {
    bordered(pal(t).card, pal(t).border, 12.0)
}

/// Read-only value box, same frame as a text input.
pub fn field(t: &Theme) -> container::Style {
    container::Style { text_color: Some(pal(t).text), ..bordered(pal(t).card, pal(t).border, 8.0) }
}

pub fn pick(t: &Theme, status: pick_list::Status) -> pick_list::Style {
    let c = pal(t);
    let hover = matches!(status, pick_list::Status::Hovered | pick_list::Status::Opened);
    pick_list::Style {
        text_color: c.text,
        placeholder_color: c.muted,
        handle_color: c.muted,
        background: Background::Color(if hover { c.soft } else { c.card }),
        border: Border { color: c.border, width: 1.0, radius: 6.0.into() },
    }
}

pub fn thin_scrollbar(t: &Theme, status: scrollable::Status) -> scrollable::Style {
    let mut s = scrollable::default(t, status);
    let c = pal(t);
    s.vertical_rail.background = None;
    s.vertical_rail.border = Border::default();
    s.vertical_rail.scroller.color = if matches!(status, scrollable::Status::Active) { c.border } else { c.muted };
    s.vertical_rail.scroller.border = Border { radius: 3.0.into(), ..Default::default() };
    s
}

/// A message that needs the user: soft accent ground, accent hairline.
pub fn notice(t: &Theme) -> container::Style {
    container::Style { text_color: Some(pal(t).text), ..bordered(pal(t).soft, pal(t).primary, 12.0) }
}

pub fn tile(t: &Theme) -> container::Style {
    bordered(pal(t).bg, pal(t).border, 8.0)
}

/// Background track behind segmented buttons.
pub fn track(t: &Theme) -> container::Style {
    bordered(pal(t).track, pal(t).track, 8.0)
}

#[derive(Clone, Copy, PartialEq)]
pub enum Chip {
    Done,
    Current,
    Pending,
}

/// A step of the run as a flat card; the current one gets the accent border, the others stay quiet.
pub fn step(kind: Chip) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |t, status| {
        let c = pal(t);
        let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
        let (bg, fg, border) = match kind {
            Chip::Current => (c.soft, c.text, c.primary),
            Chip::Done => (if hover { c.soft } else { c.card }, c.text, c.border),
            Chip::Pending => (if hover { c.soft } else { c.card }, c.muted, c.border),
        };
        button::Style {
            background: Some(bg.into()),
            text_color: fg,
            border: Border { color: border, width: 1.0, radius: 8.0.into() },
            shadow: Shadow::default(),
        }
    }
}

pub fn muted(t: &Theme) -> text::Style {
    text::Style { color: Some(pal(t).muted) }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Tone {
    Primary,
    Success,
    Warn,
    Danger,
    Muted,
    Text,
}

fn tone(c: &Colors, tone: Tone) -> Color {
    match tone {
        Tone::Muted => c.muted,
        Tone::Text => c.text,
        Tone::Primary => c.primary,
        Tone::Success => c.success,
        Tone::Warn => c.warn,
        Tone::Danger => c.danger,
    }
}

pub fn tone_text(t: Tone) -> impl Fn(&Theme) -> text::Style {
    move |th| text::Style { color: Some(tone(pal(th), t)) }
}

pub fn bar(t: Tone) -> impl Fn(&Theme) -> progress_bar::Style {
    move |th| progress_bar::Style {
        background: Background::Color(pal(th).track),
        bar: Background::Color(tone(pal(th), t)),
        border: Border { radius: 4.0.into(), ..Default::default() },
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Btn {
    /// Filled main action.
    Primary,
    /// Outline, neutral.
    Secondary,
    /// Outline with coloured text (pause / stop).
    Outline(Tone),
    /// Segment of a segmented control.
    Segment(bool),
}

pub fn btn(kind: Btn) -> impl Fn(&Theme, button::Status) -> button::Style {
    move |t, status| {
        let c = pal(t);
        let hover = matches!(status, button::Status::Hovered | button::Status::Pressed);
        let disabled = status == button::Status::Disabled && !matches!(kind, Btn::Segment(_));
        let (bg, fg, border) = if disabled {
            (c.track, c.muted, Color::TRANSPARENT)
        } else {
            match kind {
                Btn::Primary => (if hover { c.primary_hi } else { c.primary }, c.on_primary, Color::TRANSPARENT),
                Btn::Secondary => (if hover { c.soft } else { c.card }, c.text, c.border),
                Btn::Outline(tn) => (if hover { c.soft } else { c.card }, tone(c, tn), c.border),
                Btn::Segment(true) => (c.card, c.text, c.border),
                Btn::Segment(false) => (if hover { c.card } else { Color::TRANSPARENT }, c.muted, Color::TRANSPARENT),
            }
        };
        button::Style {
            background: Some(bg.into()),
            text_color: fg,
            border: Border { color: border, width: 1.0, radius: 8.0.into() },
            shadow: Shadow::default(),
        }
    }
}
