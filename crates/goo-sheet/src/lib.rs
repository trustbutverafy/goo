//! A sheet: what a step of work did, as one page of pictures, charts and tables that a person can judge at a glance.
//!
//! A sheet is written as one HTML file with everything inside it (its pictures as PNGs in base 64, its charts as
//! drawings, its style), from the standard library alone, so that a kernel crate's study can make one with no
//! dependency. It reads in a light and in a dark theme and at a phone's width.
//!
//! Two kinds of picture are told apart on the page, because only one of them is a picture of paint: a *look* is
//! what goo's light makes of a panel; a *map* is a reading of amounts, drawn. `Plate::look` and `Plate::map` mark
//! which, and the page says it beside each.
//!
//! A chart is a line for each series against two straight or logarithmic scales, with its numbers in a table
//! under it (a chart's colours are not the only way to tell its lines apart: each is named at its end).
//!
//! A field is a map with axes: a reading over two scales as colours, lines over it, and a key to the colours.
//!
//! Not here: anything that moves, any reading of the page back, bars, and more than four series to a chart.

pub mod png;

#[cfg(test)]
mod tests;

/// Text as a page may hold it.
pub fn escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// A number in as few digits as say it: three significant ones, a power of ten where it is far from one.
pub fn number(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let a = x.abs();
    if !(1e-3..1e5).contains(&a) {
        let e = a.log10().floor() as i32;
        return format!("{:.2}e{}", x / 10f64.powi(e), e);
    }
    let decimals = (2 - a.log10().floor() as i32).clamp(0, 5) as usize;
    let s = format!("{x:.decimals$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/// A picture on a sheet.
pub struct Plate {
    look: bool,
    width: usize,
    cells: Vec<[u8; 3]>,
    caption: String,
}

impl Plate {
    /// What goo's light makes of a panel: `width` cells wide, in rows, as a display takes them.
    pub fn look(width: usize, cells: Vec<[u8; 3]>, caption: &str) -> Plate {
        Plate {
            look: true,
            width,
            cells,
            caption: caption.into(),
        }
    }
    /// A reading of amounts, drawn: not a picture of paint, and the page says so.
    pub fn map(width: usize, cells: Vec<[u8; 3]>, caption: &str) -> Plate {
        Plate {
            look: false,
            width,
            cells,
            caption: caption.into(),
        }
    }
}

/// One line of a chart.
pub struct Series {
    pub name: String,
    pub points: Vec<(f64, f64)>,
}

/// Lines against two scales.
pub struct Chart {
    /// What the chart shows, as a finding.
    pub title: String,
    pub x: String,
    pub y: String,
    pub log_x: bool,
    pub log_y: bool,
    pub series: Vec<Series>,
}

/// A reading over two scales, drawn as colours inside its axes: a map of what would be, not of what is on a panel.
pub struct Field {
    /// What it shows, as a finding.
    pub caption: String,
    pub x: String,
    pub y: String,
    /// What the picture's left and right edges stand at, and its bottom and top.
    pub across: (f64, f64),
    pub up: (f64, f64),
    /// The picture: `width` cells wide, in rows from the top.
    pub width: usize,
    pub cells: Vec<[u8; 3]>,
    /// Lines drawn over it, in the scales' own units; each says its name when pointed at.
    pub lines: Vec<Series>,
}

/// A map's colour for an amount from 0 (near white) to 1 (ultramarine), straight between the two; and its colour
/// for a state that is no amount (hematite).
pub fn ramp(t: f64) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let mix = |a: f64, b: f64| (a + (b - a) * t).round() as u8;
    [mix(244.0, 42.0), mix(245.0, 63.0), mix(248.0, 199.0)]
}
pub const MARK: [u8; 3] = [138, 74, 53];

struct Scale {
    lo: f64,
    hi: f64,
    log: bool,
    from: f64,
    to: f64,
    ticks: Vec<f64>,
}

impl Scale {
    fn of(values: impl Iterator<Item = f64>, log: bool, from: f64, to: f64) -> Scale {
        let (mut lo, mut hi) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(v), h.max(v)));
        let mut ticks = Vec::new();
        if log {
            let (a, b) = (lo.log10().floor() as i32, hi.log10().ceil() as i32);
            (lo, hi) = (10f64.powi(a), 10f64.powi(b.max(a + 1)));
            ticks.extend((a..=b.max(a + 1)).map(|e| 10f64.powi(e)));
        } else {
            if hi <= lo {
                hi = lo + 1.0;
            }
            // steps of 1, 2 or 5 times a power of ten, about five of them
            let rough = (hi - lo) / 5.0;
            let power = 10f64.powf(rough.log10().floor());
            let step = [1.0, 2.0, 5.0, 10.0]
                .iter()
                .map(|m| m * power)
                .find(|s| *s >= rough)
                .unwrap_or(10.0 * power);
            (lo, hi) = ((lo / step).floor() * step, (hi / step).ceil() * step);
            let count = ((hi - lo) / step).round() as usize;
            ticks.extend((0..=count).map(|n| lo + n as f64 * step));
        }
        Scale {
            lo,
            hi,
            log,
            from,
            to,
            ticks,
        }
    }
    fn at(&self, v: f64) -> f64 {
        let t = if self.log {
            (v.log10() - self.lo.log10()) / (self.hi.log10() - self.lo.log10())
        } else {
            (v - self.lo) / (self.hi - self.lo)
        };
        self.from + t * (self.to - self.from)
    }
}

/// A page being written.
pub struct Sheet {
    body: String,
    open: bool,
}

const STYLE: &str = include_str!("sheet.css");

impl Sheet {
    /// `name` is the page's name (a few words); `eyebrow` says what and when in a line; `heading` is the finding;
    /// `lede` a sentence or two under it.
    pub fn new(name: &str, eyebrow: &str, heading: &str, lede: &str) -> Sheet {
        let body = format!(
            "<title>{}</title>\n<meta name=\"claude:viewport-fit-sides\" content=\"cover\">\n<link rel=\"stylesheet\" \
             href=\"https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600&\
             family=JetBrains+Mono:wght@400;500&display=swap\">\n<style>\n{STYLE}</style>\n<div class=\"page\">\n<header>\n\
             <span class=\"eyebrow\">{}</span>\n<h1>{}</h1>\n<p class=\"lede\">{}</p>\n</header>\n",
            escape(name),
            escape(eyebrow),
            escape(heading),
            escape(lede)
        );
        Sheet { body, open: false }
    }
    /// A part of the page under its own heading.
    pub fn section(&mut self, heading: &str) -> &mut Self {
        if self.open {
            self.body.push_str("</section>\n");
        }
        self.body
            .push_str(&format!("<section>\n<h2>{}</h2>\n", escape(heading)));
        self.open = true;
        self
    }
    pub fn text(&mut self, paragraph: &str) -> &mut Self {
        self.body.push_str(&format!("<p>{}</p>\n", escape(paragraph)));
        self
    }
    /// Pictures side by side, each cell `scale` x `scale` on the page's own grid of dots.
    pub fn plates(&mut self, plates: &[Plate], scale: usize) -> &mut Self {
        self.body.push_str("<div class=\"plates\">\n");
        for p in plates {
            let (width, cells) = png::enlarged(p.width, &p.cells, scale);
            let height = cells.len() / width;
            let kind = if p.look { "look" } else { "map" };
            self.body.push_str(&format!(
                "<figure class=\"plate\"><img alt=\"{}\" width=\"{width}\" height=\"{height}\" \
                 src=\"data:image/png;base64,{}\"><figcaption><span class=\"kind {kind}\">{kind}</span> {}</figcaption></figure>\n",
                escape(&p.caption),
                png::base64(&png::encode(width, &cells)),
                escape(&p.caption)
            ));
        }
        self.body.push_str("</div>\n");
        self
    }
    /// Names and what each stands at, one to a line.
    pub fn facts(&mut self, pairs: &[(&str, String)]) -> &mut Self {
        self.body.push_str("<dl class=\"facts\">\n");
        for (name, value) in pairs {
            self.body.push_str(&format!(
                "<div><dt>{}</dt><dd>{}</dd></div>\n",
                escape(name),
                escape(value)
            ));
        }
        self.body.push_str("</dl>\n");
        self
    }
    /// A table. A column whose every cell below the head starts with a digit, a sign or a point is set as numbers.
    pub fn table(&mut self, head: &[&str], rows: &[Vec<String>]) -> &mut Self {
        let numeric: Vec<bool> = (0..head.len())
            .map(|c| {
                rows.iter()
                    .all(|r| r[c].starts_with(|ch: char| ch.is_ascii_digit() || ch == '-' || ch == '.' || ch == '+'))
            })
            .collect();
        let class = |c: usize| if numeric[c] { " class=\"n\"" } else { "" };
        self.body.push_str("<div class=\"scroll\"><table>\n<thead><tr>");
        for (c, h) in head.iter().enumerate() {
            self.body.push_str(&format!("<th{}>{}</th>", class(c), escape(h)));
        }
        self.body.push_str("</tr></thead>\n<tbody>\n");
        for row in rows {
            self.body.push_str("<tr>");
            for (c, cell) in row.iter().enumerate() {
                self.body.push_str(&format!("<td{}>{}</td>", class(c), escape(cell)));
            }
            self.body.push_str("</tr>\n");
        }
        self.body.push_str("</tbody></table></div>\n");
        self
    }
    /// Text kept as it was written, in a fixed-width face: a log, a program's own words.
    pub fn verbatim(&mut self, text: &str) -> &mut Self {
        self.body
            .push_str(&format!("<div class=\"scroll\"><pre>{}</pre></div>\n", escape(text)));
        self
    }
    /// Maps side by side, each with its axes, and under them what their colours stand for.
    pub fn fields(&mut self, fields: &[Field], key: &[(&str, [u8; 3])]) -> &mut Self {
        let (w, left, right, top, bottom) = (340.0, 46.0, 14.0, 30.0, 46.0);
        let side = w - left - right;
        let h = top + side + bottom;
        self.body.push_str("<div class=\"fields\">\n");
        for f in fields {
            let x = Scale::of([f.across.0, f.across.1].into_iter(), false, left, w - right);
            let y = Scale::of([f.up.0, f.up.1].into_iter(), false, top + side, top);
            let mut svg = format!(
                "<figure class=\"field\"><svg viewBox=\"0 0 {w} {h}\" role=\"img\" aria-label=\"{}\">\n<image x=\"{:.1}\" \
                 y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" preserveAspectRatio=\"none\" \
                 href=\"data:image/png;base64,{}\"/>\n",
                escape(&f.caption),
                x.at(f.across.0),
                y.at(f.up.1),
                x.at(f.across.1) - x.at(f.across.0),
                y.at(f.up.0) - y.at(f.up.1),
                png::base64(&png::encode(f.width, &f.cells))
            );
            for t in &y.ticks {
                let at = y.at(*t);
                svg.push_str(&format!(
                    "<line class=\"axis\" x1=\"{:.1}\" x2=\"{left}\" y1=\"{at:.1}\" y2=\"{at:.1}\"/><text class=\"tick\" x=\"{:.1}\" \
                     y=\"{:.1}\" text-anchor=\"end\">{}</text>\n",
                    left - 4.0,
                    left - 8.0,
                    at + 4.0,
                    number(*t)
                ));
            }
            for t in &x.ticks {
                let at = x.at(*t);
                svg.push_str(&format!(
                    "<line class=\"axis\" x1=\"{at:.1}\" x2=\"{at:.1}\" y1=\"{:.1}\" y2=\"{:.1}\"/><text class=\"tick\" x=\"{at:.1}\" \
                     y=\"{:.1}\" text-anchor=\"middle\">{}</text>\n",
                    top + side,
                    top + side + 4.0,
                    top + side + 18.0,
                    number(*t)
                ));
            }
            svg.push_str(&format!(
                "<rect class=\"frame\" x=\"{left}\" y=\"{top}\" width=\"{side}\" height=\"{side}\"/>\n<text class=\"label\" \
                 x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\">{}</text>\n<text class=\"label\" x=\"{left}\" y=\"18\">{}</text>\n",
                left + 0.5 * side,
                h - 10.0,
                escape(&f.x),
                escape(&f.y)
            ));
            // a line over a picture is drawn twice, dark on light: the picture's colours do not change with the
            // page's theme, so neither do the line's
            for s in &f.lines {
                let path: Vec<String> = s
                    .points
                    .iter()
                    .map(|p| format!("{:.1},{:.1}", x.at(p.0), y.at(p.1)))
                    .collect();
                svg.push_str(&format!(
                    "<polyline class=\"under\" points=\"{0}\"/><polyline class=\"over\" points=\"{0}\"><title>{1}</title></polyline>\n",
                    path.join(" "),
                    escape(&s.name)
                ));
            }
            svg.push_str(&format!(
                "</svg><figcaption><span class=\"kind map\">map</span> {}</figcaption></figure>\n",
                escape(&f.caption)
            ));
            self.body.push_str(&svg);
        }
        self.body.push_str("</div>\n");
        self.key(key)
    }
    /// What a map's colours stand for: a swatch and a name for each.
    pub fn key(&mut self, key: &[(&str, [u8; 3])]) -> &mut Self {
        self.body.push_str("<div class=\"key\">\n");
        for (name, c) in key {
            self.body.push_str(&format!(
                "<span><i style=\"background:rgb({},{},{})\"></i>{}</span>\n",
                c[0],
                c[1],
                c[2],
                escape(name)
            ));
        }
        self.body.push_str("</div>\n");
        self
    }
    pub fn chart(&mut self, chart: &Chart) -> &mut Self {
        assert!(
            !chart.series.is_empty() && chart.series.len() <= 4,
            "a chart holds one to four lines"
        );
        let (w, h, left, right, top, bottom) = (720.0, 392.0, 64.0, 150.0, 34.0, 52.0);
        let all = || chart.series.iter().flat_map(|s| s.points.iter().copied());
        let x = Scale::of(all().map(|p| p.0), chart.log_x, left, w - right);
        let y = Scale::of(all().map(|p| p.1), chart.log_y, h - bottom, top);
        let mut svg = format!(
            "<figure class=\"chart\"><figcaption>{}</figcaption>\n<div class=\"scroll\"><svg viewBox=\"0 0 {w} {h}\" role=\"img\" \
             aria-label=\"{}\">\n",
            escape(&chart.title),
            escape(&chart.title)
        );
        for t in &y.ticks {
            let at = y.at(*t);
            svg.push_str(&format!(
                "<line class=\"grid\" x1=\"{left}\" x2=\"{:.1}\" y1=\"{at:.1}\" y2=\"{at:.1}\"/><text class=\"tick\" x=\"{:.1}\" \
                 y=\"{:.1}\" text-anchor=\"end\">{}</text>\n",
                w - right,
                left - 8.0,
                at + 4.0,
                number(*t)
            ));
        }
        for t in &x.ticks {
            let at = x.at(*t);
            svg.push_str(&format!(
                "<line class=\"grid\" x1=\"{at:.1}\" x2=\"{at:.1}\" y1=\"{top}\" y2=\"{:.1}\"/><text class=\"tick\" x=\"{at:.1}\" \
                 y=\"{:.1}\" text-anchor=\"middle\">{}</text>\n",
                h - bottom,
                h - bottom + 18.0,
                number(*t)
            ));
        }
        svg.push_str(&format!(
            "<line class=\"axis\" x1=\"{left}\" x2=\"{:.1}\" y1=\"{:.1}\" y2=\"{:.1}\"/>\n<text class=\"label\" x=\"{:.1}\" y=\"{:.1}\" \
             text-anchor=\"middle\">{}</text>\n<text class=\"label\" x=\"{left}\" y=\"16\">{}</text>\n",
            w - right,
            h - bottom,
            h - bottom,
            0.5 * (left + w - right),
            h - 10.0,
            escape(&chart.x),
            escape(&chart.y)
        ));
        for (n, s) in chart.series.iter().enumerate() {
            let path: Vec<String> = s
                .points
                .iter()
                .map(|p| format!("{:.1},{:.1}", x.at(p.0), y.at(p.1)))
                .collect();
            svg.push_str(&format!(
                "<polyline class=\"line s{}\" points=\"{}\"/>\n",
                n + 1,
                path.join(" ")
            ));
            // a dot at each measured point, when they are few enough to be told apart, each saying what it is
            if s.points.len() <= 40 {
                for p in &s.points {
                    svg.push_str(&format!(
                        "<circle class=\"dot s{}\" cx=\"{:.1}\" cy=\"{:.1}\" r=\"3.5\"><title>{}: {} at {}</title></circle>\n",
                        n + 1,
                        x.at(p.0),
                        y.at(p.1),
                        escape(&s.name),
                        number(p.1),
                        number(p.0)
                    ));
                }
            }
        }
        // each line's name at its end; names that would lie on one another are moved apart, the lower one down
        let mut names: Vec<(f64, f64, &str)> = chart
            .series
            .iter()
            .filter_map(|s| {
                s.points
                    .last()
                    .map(|last| (x.at(last.0) + 10.0, y.at(last.1) - 8.0, s.name.as_str()))
            })
            .collect();
        names.sort_by(|a, b| a.1.total_cmp(&b.1));
        for i in 1..names.len() {
            for j in 0..i {
                if (names[i].0 - names[j].0).abs() < 140.0 && names[i].1 - names[j].1 < 16.0 {
                    names[i].1 = names[j].1 + 16.0;
                }
            }
        }
        for (at_x, at_y, name) in names {
            svg.push_str(&format!(
                "<text class=\"name\" x=\"{at_x:.1}\" y=\"{at_y:.1}\">{}</text>\n",
                escape(name)
            ));
        }
        svg.push_str("</svg></div>\n<details><summary>The numbers</summary>\n");
        self.body.push_str(&svg);
        // the same numbers as a table: a line's points, at most a dozen of them evenly taken
        let head: Vec<String> = std::iter::once(chart.x.clone())
            .chain(chart.series.iter().map(|s| s.name.clone()))
            .collect();
        let first = &chart.series[0].points;
        let stride = first.len().div_ceil(12).max(1);
        let rows: Vec<Vec<String>> = (0..first.len())
            .filter(|i| i % stride == 0 || *i + 1 == first.len())
            .map(|i| {
                std::iter::once(number(first[i].0))
                    .chain(
                        chart
                            .series
                            .iter()
                            .map(|s| s.points.get(i).map_or(String::new(), |p| number(p.1))),
                    )
                    .collect()
            })
            .collect();
        let head: Vec<&str> = head.iter().map(|s| s.as_str()).collect();
        self.table(&head, &rows);
        self.body.push_str("</details></figure>\n");
        self
    }
    /// The page, ending in lines that say how it was made.
    pub fn finish(mut self, footer: &[String]) -> String {
        if self.open {
            self.body.push_str("</section>\n");
        }
        self.body.push_str("<footer>\n");
        for line in footer {
            self.body.push_str(&format!("<span>{}</span>\n", escape(line)));
        }
        self.body.push_str("</footer>\n</div>\n");
        self.body
    }
}
