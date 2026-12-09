//! Terminal look: the app's palette (theme.css) as 24-bit ANSI colours,
//! the chrome UTWO wordmark, rustup-style option lists, spinner and progress bar.

use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub type Rgb = (u8, u8, u8);

pub const FG: Rgb = (0xf2, 0xf2, 0xf3);
pub const FG2: Rgb = (0xd6, 0xd6, 0xdb);
pub const SOFT: Rgb = (0xa4, 0xa4, 0xac);
pub const MUTED: Rgb = (0x8e, 0x8e, 0x96);
pub const FAINT: Rgb = (0x6e, 0x6e, 0x76);
pub const TRACK: Rgb = (0x2a, 0x2a, 0x30);
pub const SHADOW: Rgb = (0x3c, 0x3c, 0x44);
pub const OK: Rgb = (0x7c, 0xe0, 0xa3);
pub const WARN: Rgb = (0xff, 0xd2, 0x57);
pub const BAD: Rgb = (0xff, 0x8a, 0x80);
/// vocals, drums, bass, guitar, piano, instrumental
pub const STEMS: [Rgb; 6] = [
    (0x8b, 0xc8, 0xf5),
    (0xff, 0x8a, 0x80),
    (0xff, 0xd2, 0x57),
    (0xf6, 0x6b, 0xb0),
    (0xc0, 0x84, 0xfc),
    (0x7c, 0xe0, 0xa3),
];

pub const RESET: &str = "\x1b[0m";
pub const BOLD: &str = "\x1b[1m";
const CLEAR_LINE: &str = "\r\x1b[2K";

pub fn fg(c: Rgb) -> String {
    format!("\x1b[38;2;{};{};{}m", c.0, c.1, c.2)
}

pub fn paint(c: Rgb, s: &str) -> String {
    format!("{}{}{}", fg(c), s, RESET)
}

pub fn bold(c: Rgb, s: &str) -> String {
    format!("{}{}{}{}", BOLD, fg(c), s, RESET)
}

/// Columns a string takes in the terminal (Thai vowel/tone marks are zero-width).
pub fn width(s: &str) -> usize {
    s.chars()
        .filter(|&c| !matches!(c as u32, 0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E))
        .count()
}

pub fn out(s: &str) {
    let mut o = io::stdout().lock();
    let _ = o.write_all(s.as_bytes());
    let _ = o.flush();
}

pub fn line(s: &str) {
    out(&format!("{s}\n"));
}

// ── wordmark ────────────────────────────────────────────────────────────

const WORDMARK: [&str; 6] = [
    "██╗   ██╗████████╗██╗    ██╗ ██████╗ ",
    "██║   ██║╚══██╔══╝██║    ██║██╔═══██╗",
    "██║   ██║   ██║   ██║ █╗ ██║██║   ██║",
    "██║   ██║   ██║   ██║███╗██║██║   ██║",
    "╚██████╔╝   ██║   ╚███╔███╔╝╚██████╔╝",
    " ╚═════╝    ╚═╝    ╚══╝╚══╝  ╚═════╝ ",
];

/// The `.logo` chrome gradient from theme.css (115deg).
fn chrome(t: f32) -> Rgb {
    const STOPS: [(f32, Rgb); 6] = [
        (0.00, (0x9a, 0x9a, 0xa2)),
        (0.30, (0xe9, 0xe9, 0xec)),
        (0.42, (0xff, 0xff, 0xff)),
        (0.52, (0x8a, 0x8a, 0x92)),
        (0.70, (0xd8, 0xd8, 0xdc)),
        (1.00, (0x7a, 0x7a, 0x82)),
    ];
    let t = t.clamp(0.0, 1.0);
    for w in STOPS.windows(2) {
        let ((a, ca), (b, cb)) = (w[0], w[1]);
        if t <= b {
            let k = (t - a) / (b - a);
            let mix = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * k).round() as u8;
            return (mix(ca.0, cb.0), mix(ca.1, cb.1), mix(ca.2, cb.2));
        }
    }
    STOPS[5].1
}

pub fn banner(tagline: &str, version: &str) {
    let w = WORDMARK[0].chars().count() as f32;
    let h = WORDMARK.len() as f32;
    let side: [String; 6] = [
        String::new(),
        bold(FG, "UVR Studio"),
        format!("{}  {}", paint(MUTED, tagline), paint(FAINT, &format!("v{version}"))),
        String::new(),
        STEMS.iter().map(|c| paint(*c, "●")).collect::<Vec<_>>().join(" "),
        String::new(),
    ];
    let mut s = String::from("\n");
    for (y, row) in WORDMARK.iter().enumerate() {
        s.push_str("  ");
        for (x, ch) in row.chars().enumerate() {
            match ch {
                '█' => {
                    let t = 0.82 * (x as f32 / w) + 0.18 * (y as f32 / h);
                    s.push_str(&fg(chrome(t)));
                    s.push(ch);
                }
                ' ' => s.push(' '),
                _ => {
                    s.push_str(&fg(SHADOW));
                    s.push(ch);
                }
            }
        }
        s.push_str(RESET);
        s.push_str("   ");
        s.push_str(&side[y]);
        s.push('\n');
    }
    line(&s);
}

// ── blocks ──────────────────────────────────────────────────────────────

pub fn heading(s: &str) {
    line(&format!("  {}", bold(FG, s)));
}

pub fn para(s: &str) {
    for l in s.lines() {
        line(&format!("  {}", paint(SOFT, l)));
    }
}

/// rustup-style aligned "label  value" list.
pub fn options(rows: &[(&str, String)]) {
    let pad = rows.iter().map(|(l, _)| width(l)).max().unwrap_or(0);
    for (label, value) in rows {
        let gap = " ".repeat(pad - width(label));
        line(&format!("    {gap}{}   {}", paint(MUTED, label), paint(FG, value)));
    }
}

pub fn menu(items: &[&str]) {
    for (i, it) in items.iter().enumerate() {
        line(&format!("  {} {}", bold(FG, &format!("{})", i + 1)), paint(FG2, it)));
    }
}

pub fn step(n: usize, total: usize, title: &str) {
    line(&format!(
        "\n  {} {}",
        paint(FAINT, &format!("[{n}/{total}]")),
        bold(FG, title)
    ));
}

pub fn ok(s: &str) {
    line(&format!("        {} {}", paint(OK, "✓"), paint(FG2, s)));
}

pub fn info(s: &str) {
    line(&format!("        {}", paint(MUTED, s)));
}

pub fn warn(s: &str) {
    line(&format!("  {} {}", bold(WARN, "warning:"), paint(FG2, s)));
}

pub fn error(prefix: &str, s: &str) {
    line(&format!("  {} {}", bold(BAD, prefix), paint(FG2, s)));
}

pub fn prompt(q: &str) -> String {
    if !q.is_empty() {
        line(&format!("\n  {}", paint(FG, q)));
    }
    out(&format!("  {} ", paint(SOFT, ">")));
    let mut s = String::new();
    let _ = io::stdin().lock().read_line(&mut s);
    s.trim().to_string()
}

/// Y/n style question; `default` is used for an empty answer.
pub fn ask_yes(q: &str, default: bool) -> bool {
    loop {
        let a = prompt(q).to_lowercase();
        match a.as_str() {
            "" => return default,
            "y" | "yes" | "ใช่" => return true,
            "n" | "no" | "ไม่" => return false,
            _ => {}
        }
    }
}

pub fn wait_enter(msg: &str) {
    out(&format!("\n  {} ", paint(MUTED, msg)));
    let mut s = String::new();
    let _ = io::stdin().lock().read_line(&mut s);
}

pub fn bytes(n: u64) -> String {
    let n = n as f64;
    if n >= 1024.0 * 1024.0 * 1024.0 {
        format!("{:.1} GB", n / (1024.0 * 1024.0 * 1024.0))
    } else {
        format!("{:.1} MB", n / (1024.0 * 1024.0))
    }
}

pub fn elapsed(d: Duration) -> String {
    let s = d.as_secs();
    if s >= 60 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

// ── progress bar ────────────────────────────────────────────────────────

pub fn bar(done: u64, total: u64) {
    let cols = 32usize;
    let frac = if total == 0 { 1.0 } else { done as f64 / total as f64 };
    let fill = ((frac * cols as f64).round() as usize).min(cols);
    out(&format!(
        "{CLEAR_LINE}        {}{}  {}  {}",
        paint(FG, &"━".repeat(fill)),
        paint(TRACK, &"━".repeat(cols - fill)),
        bold(FG, &format!("{:>3}%", (frac * 100.0) as u32)),
        paint(MUTED, &format!("{} / {}", bytes(done), bytes(total))),
    ));
}

pub fn bar_end() {
    out("\n");
}

// ── live log with a spinner pinned under it ─────────────────────────────

pub struct Live {
    state: Arc<Mutex<(String, Instant)>>,
    running: Arc<AtomicBool>,
    ticker: Mutex<Option<thread::JoinHandle<()>>>,
}

const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

fn draw_status(status: &str, since: Instant, frame: usize) {
    out(&format!(
        "{CLEAR_LINE}        {} {}  {}",
        paint(FG, FRAMES[frame % FRAMES.len()]),
        paint(FG2, status),
        paint(FAINT, &elapsed(since.elapsed())),
    ));
}

impl Live {
    pub fn start(status: &str) -> Self {
        let state = Arc::new(Mutex::new((status.to_string(), Instant::now())));
        let running = Arc::new(AtomicBool::new(true));
        let (st, run) = (state.clone(), running.clone());
        let ticker = thread::spawn(move || {
            let mut f = 0;
            while run.load(Ordering::Relaxed) {
                {
                    let g = st.lock().unwrap();
                    draw_status(&g.0, g.1, f);
                }
                f += 1;
                thread::sleep(Duration::from_millis(90));
            }
        });
        Live { state, running, ticker: Mutex::new(Some(ticker)) }
    }

    /// Print one log line above the spinner.
    pub fn log(&self, text: &str, max: usize) {
        let g = self.state.lock().unwrap();
        let mut t: String = text.trim_end().chars().filter(|c| !c.is_control()).collect();
        if width(&t) > max {
            t = t.chars().take(max.saturating_sub(1)).collect::<String>() + "…";
        }
        out(&format!("{CLEAR_LINE}        {} {}\n", paint(TRACK, "│"), paint(FAINT, &t)));
        draw_status(&g.0, g.1, 0);
    }

    pub fn elapsed(&self) -> Duration {
        self.state.lock().unwrap().1.elapsed()
    }

    pub fn stop(&self) -> Duration {
        self.running.store(false, Ordering::Relaxed);
        if let Some(t) = self.ticker.lock().unwrap().take() {
            let _ = t.join();
        }
        out(CLEAR_LINE);
        self.elapsed()
    }
}
