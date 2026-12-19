// SPDX-License-Identifier: GPL-3.0-only
//! `weathr`: Animated ASCII weather & city gallery TUI for Spindle,
//! adapted from `veirt/weathr` (`DEFAULT_CITIES`, `GALLERY`, animated weather scenes).
//! Pure `#![no_std]` + `alloc`.

use alloc::format;
use alloc::string::String;
use core::fmt::Write;

use crate::tui::widgets::{
    box_bot, box_row, box_top, push_fg, AMBER, BORDER, CYAN, EMERALD, FROST, LAVENDER, ROSE,
};
use crate::tui::{TuiExit, TuiKey, TuiOutput};

#[derive(Clone, Copy)]
struct City {
    name: &'static str,
    scene: Scene,
    temp_c: i32,
    wind_kmh: u16,
    humidity: u8,
    default_cond: Condition,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scene {
    World,
    City,
    Farm,
    Beach,
    SantaCruz,
    Mountain,
}

impl Scene {
    fn next(self) -> Self {
        match self {
            Scene::World => Scene::City,
            Scene::City => Scene::Farm,
            Scene::Farm => Scene::Beach,
            Scene::Beach => Scene::SantaCruz,
            Scene::SantaCruz => Scene::Mountain,
            Scene::Mountain => Scene::World,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Scene::World => "Countryside",
            Scene::City => "City Skyline",
            Scene::Farm => "Farm",
            Scene::Beach => "Beach",
            Scene::SantaCruz => "Santa Cruz Boardwalk",
            Scene::Mountain => "Mountain",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Condition {
    Clear,
    Cloudy,
    Rain,
    Thunderstorm,
    Snow,
    Fog,
    ClearNight,
}

impl Condition {
    fn next(self) -> Self {
        match self {
            Condition::Clear => Condition::Cloudy,
            Condition::Cloudy => Condition::Rain,
            Condition::Rain => Condition::Thunderstorm,
            Condition::Thunderstorm => Condition::Snow,
            Condition::Snow => Condition::Fog,
            Condition::Fog => Condition::ClearNight,
            Condition::ClearNight => Condition::Clear,
        }
    }
    fn prev(self) -> Self {
        match self {
            Condition::Clear => Condition::ClearNight,
            Condition::Cloudy => Condition::Clear,
            Condition::Rain => Condition::Cloudy,
            Condition::Thunderstorm => Condition::Rain,
            Condition::Snow => Condition::Thunderstorm,
            Condition::Fog => Condition::Snow,
            Condition::ClearNight => Condition::Fog,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Condition::Clear => "Clear Sky",
            Condition::Cloudy => "Partly Cloudy",
            Condition::Rain => "Rain Showers",
            Condition::Thunderstorm => "Thunderstorm",
            Condition::Snow => "Snowfall",
            Condition::Fog => "Coastal Fog",
            Condition::ClearNight => "Clear Night",
        }
    }
}

const CITIES: &[City] = &[
    City { name: "Santa Cruz, CA", scene: Scene::SantaCruz, temp_c: 19, wind_kmh: 14, humidity: 68, default_cond: Condition::Clear },
    City { name: "New York, NY", scene: Scene::City, temp_c: 12, wind_kmh: 18, humidity: 58, default_cond: Condition::Cloudy },
    City { name: "London, UK", scene: Scene::City, temp_c: 9, wind_kmh: 22, humidity: 82, default_cond: Condition::Rain },
    City { name: "Paris, France", scene: Scene::City, temp_c: 11, wind_kmh: 12, humidity: 74, default_cond: Condition::Cloudy },
    City { name: "Tokyo, Japan", scene: Scene::City, temp_c: 16, wind_kmh: 15, humidity: 61, default_cond: Condition::ClearNight },
    City { name: "Miami Beach, FL", scene: Scene::Beach, temp_c: 28, wind_kmh: 16, humidity: 75, default_cond: Condition::Clear },
    City { name: "Honolulu, HI", scene: Scene::Beach, temp_c: 27, wind_kmh: 19, humidity: 70, default_cond: Condition::Clear },
    City { name: "Maldives", scene: Scene::Beach, temp_c: 30, wind_kmh: 11, humidity: 78, default_cond: Condition::Clear },
    City { name: "Rio de Janeiro", scene: Scene::Beach, temp_c: 29, wind_kmh: 13, humidity: 72, default_cond: Condition::Clear },
    City { name: "Denver, CO", scene: Scene::Mountain, temp_c: 6, wind_kmh: 21, humidity: 35, default_cond: Condition::Clear },
    City { name: "Zermatt, CH", scene: Scene::Mountain, temp_c: -3, wind_kmh: 17, humidity: 65, default_cond: Condition::Snow },
    City { name: "Innsbruck, AT", scene: Scene::Mountain, temp_c: 1, wind_kmh: 12, humidity: 70, default_cond: Condition::Snow },
    City { name: "Banff, AB", scene: Scene::Mountain, temp_c: -5, wind_kmh: 14, humidity: 62, default_cond: Condition::Snow },
    City { name: "Kansas, USA", scene: Scene::Farm, temp_c: 15, wind_kmh: 26, humidity: 48, default_cond: Condition::Thunderstorm },
    City { name: "Tuscany, Italy", scene: Scene::Farm, temp_c: 21, wind_kmh: 9, humidity: 54, default_cond: Condition::Clear },
    City { name: "Sydney, AU", scene: Scene::City, temp_c: 24, wind_kmh: 20, humidity: 63, default_cond: Condition::Clear },
    City { name: "Dubai, UAE", scene: Scene::City, temp_c: 33, wind_kmh: 15, humidity: 38, default_cond: Condition::Clear },
    City { name: "Chicago, IL", scene: Scene::City, temp_c: 7, wind_kmh: 29, humidity: 66, default_cond: Condition::Cloudy },
    City { name: "Minneapolis, MN", scene: Scene::City, temp_c: 2, wind_kmh: 18, humidity: 71, default_cond: Condition::Snow },
    City { name: "Berlin, Germany", scene: Scene::City, temp_c: 8, wind_kmh: 14, humidity: 77, default_cond: Condition::Fog },
    City { name: "Amsterdam, NL", scene: Scene::City, temp_c: 10, wind_kmh: 24, humidity: 84, default_cond: Condition::Rain },
];

pub struct WeathrApp {
    city_idx: usize,
    scene: Scene,
    cond: Condition,
    frame: usize,
    last_tick_ms: u64,
}

impl WeathrApp {
    pub fn new(query: Option<&str>, now_ms: u64) -> Self {
        let idx = query
            .and_then(|q| {
                let ql = q.to_lowercase();
                CITIES.iter().position(|c| c.name.to_lowercase().contains(&ql))
            })
            .unwrap_or(0);
        let c = CITIES[idx];
        Self {
            city_idx: idx,
            scene: c.scene,
            cond: c.default_cond,
            frame: 0,
            last_tick_ms: now_ms,
        }
    }

    fn select_city(&mut self, idx: usize) {
        self.city_idx = idx % CITIES.len();
        let c = CITIES[self.city_idx];
        self.scene = c.scene;
        self.cond = c.default_cond;
    }

    pub fn init(&mut self, cols: usize, rows: usize, now_ms: u64) -> TuiOutput {
        self.last_tick_ms = now_ms;
        let mut s = String::from("\x1b[?1049h\x1b[?25l");
        s.push_str(&self.render(cols, rows));
        TuiOutput::frame(s)
    }

    pub fn tick(&mut self, cols: usize, rows: usize, now_ms: u64) -> TuiOutput {
        if now_ms.saturating_sub(self.last_tick_ms) < 160 {
            return TuiOutput::none();
        }
        self.last_tick_ms = now_ms;
        self.frame = self.frame.wrapping_add(1);
        TuiOutput::frame(self.render(cols, rows))
    }

    pub fn key(&mut self, key: TuiKey, cols: usize, rows: usize) -> TuiOutput {
        match key {
            TuiKey::Char('q') | TuiKey::Escape | TuiKey::CtrlC => {
                return TuiOutput::finish(String::from("\x1b[?25h\x1b[?1049l"), TuiExit::Done);
            }
            TuiKey::Right | TuiKey::Char('l') => self.select_city(self.city_idx + 1),
            TuiKey::Left | TuiKey::Char('h') => {
                self.select_city((self.city_idx + CITIES.len() - 1) % CITIES.len());
            }
            TuiKey::Up | TuiKey::Char('k') => self.cond = self.cond.next(),
            TuiKey::Down | TuiKey::Char('j') => self.cond = self.cond.prev(),
            TuiKey::Char('s') => self.scene = self.scene.next(),
            _ => {}
        }
        TuiOutput::frame(self.render(cols, rows))
    }

    pub fn render(&self, cols: usize, rows: usize) -> String {
        let cols = cols.max(56);
        let rows = rows.max(16);
        let city = CITIES[self.city_idx];
        let mut out = String::from("\x1b[H\x1b[2J");

        let badge = format!("{} · {}°C · {} km/h · {}%", self.cond.label(), city.temp_c, city.wind_kmh, city.humidity);
        out.push_str(&box_top(&format!("weathr · {} ({})", city.name, self.scene.label()), &badge, cols, BORDER, CYAN, AMBER));
        out.push('\n');

        let inner_w = cols.saturating_sub(4);
        let sky_rows = rows.saturating_sub(8).max(5);

        // Sky + animated weather particles
        for r in 0..sky_rows {
            let mut line = String::new();
            for c in 0..inner_w {
                let ch = self.sky_char(r, c, inner_w);
                match ch {
                    '☀' | '*' | '⚡' => push_fg(&mut line, AMBER),
                    '☾' | '✦' | '·' => push_fg(&mut line, LAVENDER),
                    '☁' | '░' => push_fg(&mut line, FROST),
                    '/' | '|' => push_fg(&mut line, CYAN),
                    '❄' => push_fg(&mut line, FROST),
                    _ => {}
                }
                line.push(ch);
            }
            line.push_str("\x1b[0m");
            out.push_str(&box_row(&line, cols, BORDER));
            out.push('\n');
        }

        // Ground / Scene art
        let ground = scene_art(self.scene);
        for (idx, gline) in ground.iter().enumerate() {
            let mut line = String::new();
            let color = match self.scene {
                Scene::Beach | Scene::SantaCruz if idx >= 2 => CYAN,
                Scene::Mountain if idx == 0 => FROST,
                Scene::City => LAVENDER,
                _ => EMERALD,
            };
            push_fg(&mut line, color);
            let _ = write!(line, "{}", gline.chars().take(inner_w).collect::<String>());
            line.push_str("\x1b[0m");
            out.push_str(&box_row(&line, cols, BORDER));
            out.push('\n');
        }

        out.push_str(&box_bot("←/→: city | ↑/↓: weather | s: scene | q: quit", cols, BORDER, ROSE));
        out
    }

    fn sky_char(&self, r: usize, c: usize, w: usize) -> char {
        let f = self.frame;
        match self.cond {
            Condition::Clear => {
                if (r == 1 && c == 6) || (r == 2 && c == 5) { return '☀'; }
                if r == 2 && (c == (f % w) || c == ((f + 18) % w)) { return '~'; }
                ' '
            }
            Condition::ClearNight => {
                if r == 1 && c == 6 { return '☾'; }
                if ((r * 31 + c * 17 + f / 4) % 29) == 0 { return '✦'; }
                if ((r * 13 + c * 23) % 37) == 0 { return '·'; }
                ' '
            }
            Condition::Cloudy => {
                let shift = (c + f / 2) % w.max(1);
                if (r == 1 || r == 2) && ((shift % 24) < 6) { return '☁'; }
                ' '
            }
            Condition::Rain => {
                if r == 0 && ((c + f / 3) % 16) < 5 { return '☁'; }
                if ((c + r * 2 + f * 2) % 11) == 0 { return '/'; }
                ' '
            }
            Condition::Thunderstorm => {
                if r == 0 && ((c + f / 2) % 14) < 6 { return '☁'; }
                if (f % 9 == 0) && r > 0 && r < 4 && c == (w / 2 + r) { return '⚡'; }
                if ((c + r * 3 + f * 2) % 9) == 0 { return '/'; }
                ' '
            }
            Condition::Snow => {
                if ((c * 7 + r * 11 + f) % 17) == 0 { return '❄'; }
                if ((c * 13 + r * 5 + f) % 23) == 0 { return '*'; }
                ' '
            }
            Condition::Fog => {
                if (r + (c + f) / 6) % 3 == 0 { return '░'; }
                ' '
            }
        }
    }
}

fn scene_art(scene: Scene) -> [&'static str; 4] {
    match scene {
        Scene::World => [
            "        /\\      /\\            ╭───╮                              ",
            "   /\\  /  \\    /  \\   /\\      │ ⌂ │   🌲     🌲                  ",
            "  /  \\/    \\__/    \\_/  \\_____│___│______________________________",
            "~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~",
        ],
        Scene::City => [
            "   ┌─┐  ┌───┐     ┌──┐   ┌────┐   ┌─┐     ┌───┐                  ",
            "   │▪│  │▪▪▪│ ┌─┐ │▪▪│   │▪▪▪▪│   │▪│ ┌─┐ │▪▪▪│                  ",
            "  ┌┴─┴──┴───┴─┴─┴─┴──┴───┴────┴───┴─┴─┴─┴─┴───┴──────────────────",
            "══════════════════════════════════════════════════════════════════",
        ],
        Scene::Farm => [
            "      ___               /\\                                        ",
            "     /   \\    🌾  🌾   /  \\  🏠    🐄      🌾  🌾                ",
            "  ___|___|____________/____\\_____________________________________",
            "──────────────────────────────────────────────────────────────────",
        ],
        Scene::Beach => [
            "          🌴         🌴                                           ",
            "          /|         |\\          ⛵                              ",
            "  _______/_|_________/_|__________________________________________",
            "  ≈≈≈ ≈≈≈≈ ≈≈≈ ≈≈≈≈ ≈≈≈ ≈≈≈≈ ≈≈≈ ≈≈≈≈ ≈≈≈ ≈≈≈≈ ≈≈≈ ≈≈≈≈ ≈≈≈ ≈≈≈≈ ",
        ],
        Scene::SantaCruz => [
            "       🎡          🎢  Santa Cruz Boardwalk                       ",
            "      ╱  ╲   ╭─╮  ╱  ╲    🌴       ⛵                            ",
            "  ───┴────┴──┴─┴─┴────┴───────────────────────────────────────────",
            "  ≈≈≈ ≈≈≈≈ ≈≈≈ ≈≈≈≈ ≈≈≈ ≈≈≈≈ ≈≈≈ ≈≈≈≈ ≈≈≈ ≈≈≈≈ ≈≈≈ ≈≈≈≈ ≈≈≈ ≈≈≈≈ ",
        ],
        Scene::Mountain => [
            "          /\\            /\\        /\\                              ",
            "         /  \\    /\\    /  \\  /\\  /  \\                             ",
            "   /\\   /    \\  /  \\  /    \\/  \\/    \\   🌲   🌲                 ",
            "  /  \\_/      \\/    \\/                \\___________________________",
        ],
    }
}
