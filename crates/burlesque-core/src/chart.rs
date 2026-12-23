// SPDX-License-Identifier: GPL-3.0-only
//! Charts on slides: bar, column, line, area, pie, doughnut and scatter.
//!
//! A chart holds its own numbers (categories, series), draws them, and reads and
//! writes OOXML DrawingML charts (`ppt/charts/chartN.xml`). A chart that came from a
//! file keeps that file's chart part and its embedded workbook: while its numbers are
//! unchanged it is written back byte for byte (styles, axes and fonts we don't model
//! stay), and once edited it is written fresh from the model.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use sex_canvas::{Color, Rect};

use crate::xml_utils::XmlNode;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChartKind {
    /// Horizontal bars.
    Bar,
    /// Vertical bars.
    Column,
    Line,
    Area,
    Pie,
    Doughnut,
    Scatter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChartGrouping {
    Clustered,
    Stacked,
    PercentStacked,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChartSeries {
    pub name: String,
    pub values: Vec<f64>,
    /// x values, for scatter charts.
    pub x_values: Vec<f64>,
    pub color: Option<Color>,
}

impl ChartSeries {
    pub fn new(name: impl Into<String>, values: Vec<f64>) -> Self {
        Self { name: name.into(), values, x_values: Vec::new(), color: None }
    }
}

/// What a chart shows: everything a person can edit.
#[derive(Clone, Debug, PartialEq)]
pub struct ChartData {
    pub kind: ChartKind,
    pub grouping: ChartGrouping,
    pub title: Option<String>,
    pub categories: Vec<String>,
    pub series: Vec<ChartSeries>,
    pub legend: bool,
}

/// The chart part a file brought, kept for a faithful save.
#[derive(Clone, Debug, PartialEq)]
pub struct ChartSource {
    pub xml: String,
    /// The embedded workbook (`ppt/embeddings/*.xlsx`) with the chart's numbers.
    pub workbook: Option<Vec<u8>>,
    /// The data as read; while `ChartElement::data` equals it, `xml` is written back.
    pub data: ChartData,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChartElement {
    pub bounds: Rect,
    pub data: ChartData,
    pub magic_key: Option<String>,
    pub source: Option<ChartSource>,
}

impl ChartElement {
    pub fn new(bounds: Rect, kind: ChartKind, categories: Vec<String>, series: Vec<ChartSeries>) -> Self {
        Self {
            bounds,
            data: ChartData { kind, grouping: ChartGrouping::Clustered, title: None, categories, series, legend: true },
            magic_key: None,
            source: None,
        }
    }

    /// The kept chart part, if the numbers are still the ones it holds.
    pub fn unchanged_source(&self) -> Option<&ChartSource> {
        self.source.as_ref().filter(|s| s.data == self.data)
    }
}

/// Series colours when a chart names none: the theme's two accents, then these.
const MORE: [u32; 6] = [0x4E79A7, 0xF28E2B, 0x59A14F, 0xB07AA1, 0xEDC948, 0x76B7B2];

pub fn series_color(i: usize, s: &ChartSeries, accents: (Color, Color)) -> Color {
    if let Some(c) = s.color {
        return c;
    }
    match i {
        0 => accents.0,
        1 => accents.1,
        n => {
            let v = MORE[(n - 2) % MORE.len()];
            Color::rgba((v >> 16) as u8, (v >> 8) as u8, v as u8, 255)
        }
    }
}

// ---- Reading ---------------------------------------------------------------

fn cache_points(n: &XmlNode) -> Vec<(usize, String)> {
    // strRef/strCache, numRef/numCache, strLit, numLit: all hold <c:pt idx><c:v>.
    let mut pts = Vec::new();
    n.find_all("pt", &mut pts);
    pts.iter()
        .filter_map(|p| {
            let idx = p.attr("idx")?.parse::<usize>().ok()?;
            Some((idx, p.child("v").map(|v| v.text.clone()).unwrap_or_default()))
        })
        .collect()
}

fn dense<T: Clone + Default>(pts: Vec<(usize, T)>) -> Vec<T> {
    let len = pts.iter().map(|p| p.0 + 1).max().unwrap_or(0).min(4096);
    let mut out = alloc::vec![T::default(); len];
    for (i, v) in pts {
        if i < len {
            out[i] = v;
        }
    }
    out
}

fn numbers(n: Option<&XmlNode>) -> Vec<f64> {
    let Some(n) = n else { return Vec::new() };
    dense(cache_points(n).into_iter().map(|(i, v)| (i, v.trim().parse::<f64>().unwrap_or(0.0))).collect())
}

fn strings(n: Option<&XmlNode>) -> Vec<String> {
    let Some(n) = n else { return Vec::new() };
    dense(cache_points(n))
}

fn srgb(n: &XmlNode) -> Option<Color> {
    // A fill, or for lines and scatter points the line's own fill.
    let sp = n.child("spPr")?;
    let fill = sp.child("solidFill").or_else(|| sp.child("ln").and_then(|l| l.child("solidFill")))?;
    crate::pptx::parse_hex_color(fill.child("srgbClr")?.attr("val")?)
}

fn val_of(n: &XmlNode, child: &str) -> Option<String> {
    n.child(child).and_then(|c| c.attr("val")).map(String::from)
}

fn plain_text(n: &XmlNode) -> String {
    let mut ts = Vec::new();
    n.find_all("t", &mut ts);
    ts.iter().map(|t| t.text.as_str()).collect()
}

/// Reads a DrawingML chart part (`c:chartSpace`). The first plot of the plot area is
/// read; combined charts keep their other plots only through the kept part.
pub fn parse_chart_xml(xml: &str) -> Option<ChartData> {
    let root = XmlNode::parse(xml).ok()?;
    let mut charts = Vec::new();
    root.find_all("chart", &mut charts);
    let chart = charts.into_iter().find(|c| c.child("plotArea").is_some())?;
    let plot = chart.child("plotArea")?;
    let (kind, node) = plot.children.iter().find_map(|c| {
        let k = match c.name.rsplit(':').next().unwrap_or("") {
            "barChart" | "bar3DChart" => {
                if val_of(c, "barDir").as_deref() == Some("bar") { ChartKind::Bar } else { ChartKind::Column }
            }
            "lineChart" | "line3DChart" | "stockChart" => ChartKind::Line,
            "areaChart" | "area3DChart" => ChartKind::Area,
            "pieChart" | "pie3DChart" | "ofPieChart" => ChartKind::Pie,
            "doughnutChart" => ChartKind::Doughnut,
            "scatterChart" | "bubbleChart" => ChartKind::Scatter,
            _ => return None,
        };
        Some((k, c))
    })?;
    let grouping = match val_of(node, "grouping").as_deref() {
        Some("stacked") => ChartGrouping::Stacked,
        Some("percentStacked") => ChartGrouping::PercentStacked,
        _ => ChartGrouping::Clustered,
    };
    let mut categories = Vec::new();
    let mut series = Vec::new();
    for ser in node.children_named("ser").take(64) {
        let name = ser.child("tx").map(|tx| {
            let s = strings(Some(tx));
            if let Some(first) = s.into_iter().next() { first } else { tx.child("v").map(|v| v.text.clone()).unwrap_or_default() }
        }).unwrap_or_default();
        let (values, x_values) = if kind == ChartKind::Scatter {
            (numbers(ser.child("yVal")), numbers(ser.child("xVal")))
        } else {
            (numbers(ser.child("val")), Vec::new())
        };
        if categories.is_empty() {
            if let Some(cat) = ser.child("cat") {
                let mut has_str = Vec::new();
                cat.find_all("strCache", &mut has_str);
                cat.find_all("strLit", &mut has_str);
                categories = if has_str.is_empty() {
                    // Number or date categories: keep them as written.
                    strings(Some(cat))
                } else {
                    strings(has_str.first().copied())
                };
            }
        }
        series.push(ChartSeries { name, values, x_values, color: srgb(ser) });
    }
    let title = chart.child("title").map(plain_text).filter(|t| !t.is_empty());
    let deleted = chart.child("autoTitleDeleted").and_then(|n| n.attr("val")) == Some("1");
    // One series and no written title: Office shows the series name as the title.
    let title = title.or_else(|| if !deleted && chart.child("title").is_some() && series.len() == 1 { Some(series[0].name.clone()) } else { None });
    Some(ChartData { kind, grouping, title, categories, series, legend: chart.child("legend").is_some() })
}

// ---- Writing ---------------------------------------------------------------

fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            _ => o.push(c),
        }
    }
    o
}

fn num(v: f64) -> String {
    if v.is_finite() && v == libm::trunc(v) && libm::fabs(v) < 1e15 { format!("{}", v as i64) } else { format!("{}", v) }
}

fn str_cache(items: &[String]) -> String {
    let mut s = format!("<c:strLit><c:ptCount val=\"{}\"/>", items.len());
    for (i, v) in items.iter().enumerate() {
        s.push_str(&format!("<c:pt idx=\"{i}\"><c:v>{}</c:v></c:pt>", esc(v)));
    }
    s.push_str("</c:strLit>");
    s
}

fn num_cache(items: &[f64]) -> String {
    let mut s = format!("<c:numLit><c:formatCode>General</c:formatCode><c:ptCount val=\"{}\"/>", items.len());
    for (i, v) in items.iter().enumerate() {
        s.push_str(&format!("<c:pt idx=\"{i}\"><c:v>{}</c:v></c:pt>", num(*v)));
    }
    s.push_str("</c:numLit>");
    s
}

/// A chart part for `data`, numbers inline (literal caches, no workbook).
pub fn chart_xml(data: &ChartData, accents: (Color, Color)) -> String {
    let mut x = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<c:chartSpace xmlns:c=\"http://schemas.openxmlformats.org/drawingml/2006/chart\" xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\"><c:chart>");
    match &data.title {
        Some(t) => x.push_str(&format!("<c:title><c:tx><c:rich><a:bodyPr/><a:p><a:r><a:t>{}</a:t></a:r></a:p></c:rich></c:tx><c:overlay val=\"0\"/></c:title><c:autoTitleDeleted val=\"0\"/>", esc(t))),
        None => x.push_str("<c:autoTitleDeleted val=\"1\"/>"),
    }
    x.push_str("<c:plotArea><c:layout/>");
    let grouping = match data.grouping {
        ChartGrouping::Clustered => "clustered",
        ChartGrouping::Stacked => "stacked",
        ChartGrouping::PercentStacked => "percentStacked",
    };
    let (tag, head, axes) = match data.kind {
        ChartKind::Bar | ChartKind::Column => (
            "barChart",
            format!("<c:barDir val=\"{}\"/><c:grouping val=\"{grouping}\"/><c:varyColors val=\"0\"/>", if data.kind == ChartKind::Bar { "bar" } else { "col" }),
            true,
        ),
        ChartKind::Line => ("lineChart", format!("<c:grouping val=\"{}\"/><c:varyColors val=\"0\"/>", if data.grouping == ChartGrouping::Clustered { "standard" } else { grouping }), true),
        ChartKind::Area => ("areaChart", format!("<c:grouping val=\"{}\"/><c:varyColors val=\"0\"/>", if data.grouping == ChartGrouping::Clustered { "standard" } else { grouping }), true),
        ChartKind::Pie => ("pieChart", String::from("<c:varyColors val=\"1\"/>"), false),
        ChartKind::Doughnut => ("doughnutChart", String::from("<c:varyColors val=\"1\"/>"), false),
        ChartKind::Scatter => ("scatterChart", String::from("<c:scatterStyle val=\"lineMarker\"/><c:varyColors val=\"0\"/>"), true),
    };
    x.push_str(&format!("<c:{tag}>{head}"));
    for (i, s) in data.series.iter().enumerate() {
        let c = series_color(i, s, accents);
        x.push_str(&format!("<c:ser><c:idx val=\"{i}\"/><c:order val=\"{i}\"/><c:tx><c:v>{}</c:v></c:tx>", esc(&s.name)));
        if !matches!(data.kind, ChartKind::Pie | ChartKind::Doughnut) || s.color.is_some() {
            let fill = format!("<a:solidFill><a:srgbClr val=\"{:02X}{:02X}{:02X}\"/></a:solidFill>", c.r(), c.g(), c.b());
            if matches!(data.kind, ChartKind::Line | ChartKind::Scatter) {
                x.push_str(&format!("<c:spPr><a:ln w=\"28575\">{fill}</a:ln></c:spPr>"));
            } else {
                x.push_str(&format!("<c:spPr>{fill}</c:spPr>"));
            }
        }
        if data.kind == ChartKind::Scatter {
            x.push_str(&format!("<c:xVal>{}</c:xVal><c:yVal>{}</c:yVal><c:smooth val=\"0\"/>", num_cache(&s.x_values), num_cache(&s.values)));
        } else {
            if !data.categories.is_empty() {
                x.push_str(&format!("<c:cat>{}</c:cat>", str_cache(&data.categories)));
            }
            x.push_str(&format!("<c:val>{}</c:val>", num_cache(&s.values)));
            if data.kind == ChartKind::Line {
                x.push_str("<c:smooth val=\"0\"/>");
            }
        }
        x.push_str("</c:ser>");
    }
    match data.kind {
        ChartKind::Bar | ChartKind::Column => {
            x.push_str("<c:gapWidth val=\"100\"/>");
            if data.grouping != ChartGrouping::Clustered {
                x.push_str("<c:overlap val=\"100\"/>");
            }
        }
        ChartKind::Pie => x.push_str("<c:firstSliceAng val=\"0\"/>"),
        ChartKind::Doughnut => x.push_str("<c:firstSliceAng val=\"0\"/><c:holeSize val=\"50\"/>"),
        _ => {}
    }
    if axes {
        x.push_str("<c:axId val=\"1001\"/><c:axId val=\"1002\"/>");
    }
    x.push_str(&format!("</c:{tag}>"));
    if axes {
        let (cat_pos, val_pos) = if data.kind == ChartKind::Bar { ("l", "b") } else { ("b", "l") };
        let first = if data.kind == ChartKind::Scatter {
            format!("<c:valAx><c:axId val=\"1001\"/><c:scaling><c:orientation val=\"minMax\"/></c:scaling><c:delete val=\"0\"/><c:axPos val=\"{cat_pos}\"/><c:crossAx val=\"1002\"/></c:valAx>")
        } else {
            format!("<c:catAx><c:axId val=\"1001\"/><c:scaling><c:orientation val=\"minMax\"/></c:scaling><c:delete val=\"0\"/><c:axPos val=\"{cat_pos}\"/><c:crossAx val=\"1002\"/></c:catAx>")
        };
        x.push_str(&first);
        x.push_str(&format!("<c:valAx><c:axId val=\"1002\"/><c:scaling><c:orientation val=\"minMax\"/></c:scaling><c:delete val=\"0\"/><c:axPos val=\"{val_pos}\"/><c:majorGridlines/><c:crossAx val=\"1001\"/></c:valAx>"));
    }
    x.push_str("</c:plotArea>");
    if data.legend {
        x.push_str("<c:legend><c:legendPos val=\"r\"/><c:overlay val=\"0\"/></c:legend>");
    }
    x.push_str("<c:plotVisOnly val=\"1\"/></c:chart></c:chartSpace>");
    x
}

// ---- Drawing ---------------------------------------------------------------

/// Where the plot goes inside the chart's frame, after title and legend.
fn plot_rect(b: Rect, data: &ChartData, s: f32) -> Rect {
    let top = if data.title.is_some() { 34.0 * s } else { 10.0 * s };
    let right = if data.legend && !data.series.is_empty() { (b.w * 0.22).min(180.0 * s) } else { 10.0 * s };
    let (left, bottom) = if matches!(data.kind, ChartKind::Pie | ChartKind::Doughnut) { (10.0 * s, 10.0 * s) } else { (44.0 * s, 26.0 * s) };
    Rect::new(b.x + left, b.y + top, (b.w - left - right).max(1.0), (b.h - top - bottom).max(1.0))
}

/// The top of the value axis: a round number at or above the largest value.
pub fn nice_max(v: f64) -> f64 {
    if !(v > 0.0) || !v.is_finite() {
        return 1.0;
    }
    let mag = libm::pow(10.0, libm::floor(libm::log10(v)));
    for m in [1.0, 2.0, 2.5, 5.0, 10.0] {
        if m * mag >= v {
            return m * mag;
        }
    }
    10.0 * mag
}

/// What a chart is drawn with: the screen's canvas, or a PDF page. y grows downward.
pub trait ChartPainter {
    fn rect(&mut self, r: Rect, c: Color);
    fn poly(&mut self, pts: &[(f32, f32)], c: Color);
    fn line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, w: f32, c: Color);
    fn dot(&mut self, x: f32, y: f32, r: f32, c: Color);
    /// `y` is the text's baseline.
    fn text(&mut self, s: &str, x: f32, y: f32, size: f32, c: Color, bold: bool);
}

/// Draws the chart within `b`; `s` scales sizes (1.0 = slide points).
pub fn paint_chart(c: &ChartElement, b: Rect, s: f32, accents: (Color, Color), fg: Color, bg: Color, canvas: &mut dyn ChartPainter) {
    let d = &c.data;
    if let Some(t) = &d.title {
        canvas.text(t, b.x + b.w / 2.0 - (t.chars().count() as f32 * 5.5 * s), b.y + 24.0 * s, 18.0 * s, fg, true);
    }
    let p = plot_rect(b, d, s);
    let grid = Color::rgba(fg.r(), fg.g(), fg.b(), 48);
    let n_cat = d.series.iter().map(|x| x.values.len()).max().unwrap_or(0).max(d.categories.len());
    match d.kind {
        ChartKind::Pie | ChartKind::Doughnut => {
            let Some(ser) = d.series.first() else { return };
            let total: f64 = ser.values.iter().filter(|v| **v > 0.0).sum();
            if total <= 0.0 {
                return;
            }
            let (cx, cy) = (p.x + p.w / 2.0, p.y + p.h / 2.0);
            let r = (p.w.min(p.h) / 2.0).max(2.0);
            let mut a0 = -core::f32::consts::FRAC_PI_2;
            for (i, v) in ser.values.iter().enumerate() {
                if *v <= 0.0 {
                    continue;
                }
                let sweep = (*v / total) as f32 * core::f32::consts::TAU;
                let pseudo = ChartSeries { name: String::new(), values: Vec::new(), x_values: Vec::new(), color: None };
                let col = series_color(i, &pseudo, accents);
                let mut pts = alloc::vec![(cx, cy)];
                let steps = ((sweep / 0.05) as usize).clamp(2, 400);
                for k in 0..=steps {
                    let a = a0 + sweep * k as f32 / steps as f32;
                    pts.push((cx + r * libm::cosf(a), cy + r * libm::sinf(a)));
                }
                canvas.poly(&pts, col);
                a0 += sweep;
            }
            if d.kind == ChartKind::Doughnut {
                // The hole shows the slide behind the chart.
                canvas.dot(cx, cy, r * 0.5, bg);
            }
        }
        ChartKind::Scatter => {
            let (mut xmin, mut xmax, mut ymax) = (f64::MAX, f64::MIN, 0.0f64);
            for ser in &d.series {
                for (i, y) in ser.values.iter().enumerate() {
                    let xv = ser.x_values.get(i).copied().unwrap_or(i as f64);
                    xmin = xmin.min(xv);
                    xmax = xmax.max(xv);
                    ymax = ymax.max(*y);
                }
            }
            if xmin > xmax {
                return;
            }
            let span = if xmax > xmin { xmax - xmin } else { 1.0 };
            let top = nice_max(ymax);
            axes_and_grid(canvas, p, s, top, grid, fg);
            for (si, ser) in d.series.iter().enumerate() {
                let col = series_color(si, ser, accents);
                for (i, y) in ser.values.iter().enumerate() {
                    let xv = ser.x_values.get(i).copied().unwrap_or(i as f64);
                    let px = p.x + ((xv - xmin) / span) as f32 * p.w;
                    let py = p.bottom() - (*y / top) as f32 * p.h;
                    canvas.dot(px, py, 4.0 * s, col);
                }
            }
        }
        ChartKind::Bar | ChartKind::Column | ChartKind::Line | ChartKind::Area => {
            if n_cat == 0 {
                return;
            }
            let stacked = d.grouping != ChartGrouping::Clustered;
            let percent = d.grouping == ChartGrouping::PercentStacked;
            let at = |ser: usize, i: usize| d.series.get(ser).and_then(|x| x.values.get(i)).copied().unwrap_or(0.0).max(0.0);
            let sum = |i: usize| (0..d.series.len()).map(|k| at(k, i)).sum::<f64>();
            let top = if percent {
                100.0
            } else if stacked {
                nice_max((0..n_cat).map(sum).fold(0.0, f64::max))
            } else {
                nice_max(d.series.iter().flat_map(|x| x.values.iter().copied()).fold(0.0, f64::max))
            };
            // Value of series k at category i on the axis (stacked: its top edge).
            let level = |k: usize, i: usize| -> (f64, f64) {
                if !stacked {
                    return (0.0, at(k, i));
                }
                let below: f64 = (0..k).map(|j| at(j, i)).sum();
                let (b, t) = (below, below + at(k, i));
                if percent {
                    let s = sum(i).max(f64::MIN_POSITIVE);
                    (b / s * 100.0, t / s * 100.0)
                } else {
                    (b, t)
                }
            };
            let horizontal = d.kind == ChartKind::Bar;
            if horizontal {
                // Value axis along the bottom.
                canvas.line(p.x, p.bottom(), p.right(), p.bottom(), 1.0, fg);
                for g in 1..=4 {
                    let x = p.x + p.w * g as f32 / 4.0;
                    canvas.line(x, p.y, x, p.bottom(), 1.0, grid);
                    canvas.text(&num(top * g as f64 / 4.0), x - 8.0 * s, p.bottom() + 16.0 * s, 11.0 * s, fg, false);
                }
                canvas.line(p.x, p.y, p.x, p.bottom(), 1.0, fg);
            } else {
                axes_and_grid(canvas, p, s, top, grid, fg);
            }
            let band = if horizontal { p.h } else { p.w } / n_cat as f32;
            let groups = if stacked { 1 } else { d.series.len().max(1) };
            let bar = band * 0.66 / groups as f32;
            for i in 0..n_cat {
                if let Some(label) = d.categories.get(i) {
                    if horizontal {
                        canvas.text(label, b.x + 4.0 * s, p.bottom() - band * (i as f32 + 0.5) + 4.0 * s, 11.0 * s, fg, false);
                    } else {
                        canvas.text(label, p.x + band * (i as f32 + 0.5) - label.chars().count() as f32 * 3.0 * s, p.bottom() + 16.0 * s, 11.0 * s, fg, false);
                    }
                }
            }
            for (k, ser) in d.series.iter().enumerate() {
                let col = series_color(k, ser, accents);
                match d.kind {
                    ChartKind::Bar | ChartKind::Column => {
                        for i in 0..n_cat {
                            let (lo, hi) = level(k, i);
                            let (lo, hi) = ((lo / top) as f32, (hi / top) as f32);
                            let slot = if stacked { 0 } else { k };
                            let off = band * 0.17 + bar * slot as f32;
                            let r = if horizontal {
                                // Office draws the first category at the bottom.
                                let y = p.bottom() - band * (i as f32 + 1.0) + off;
                                Rect::new(p.x + p.w * lo, y, p.w * (hi - lo), bar)
                            } else {
                                let x = p.x + band * i as f32 + off;
                                Rect::new(x, p.bottom() - p.h * hi, bar, p.h * (hi - lo))
                            };
                            if r.w > 0.0 && r.h > 0.0 {
                                canvas.rect(r, col);
                            }
                        }
                    }
                    ChartKind::Line | ChartKind::Area => {
                        let pt = |i: usize, v: f64| (p.x + band * (i as f32 + 0.5), p.bottom() - (v / top) as f32 * p.h);
                        if d.kind == ChartKind::Area {
                            let mut pts = Vec::with_capacity(n_cat * 2);
                            for i in 0..n_cat {
                                pts.push(pt(i, level(k, i).1));
                            }
                            for i in (0..n_cat).rev() {
                                pts.push(pt(i, level(k, i).0));
                            }
                            canvas.poly(&pts, col);
                        } else {
                            for i in 1..n_cat {
                                let (x0, y0) = pt(i - 1, level(k, i - 1).1);
                                let (x1, y1) = pt(i, level(k, i).1);
                                canvas.line(x0, y0, x1, y1, 2.5 * s, col);
                            }
                            for i in 0..n_cat {
                                let (x, y) = pt(i, level(k, i).1);
                                canvas.dot(x, y, 3.0 * s, col);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    if d.legend {
        let pie = matches!(d.kind, ChartKind::Pie | ChartKind::Doughnut);
        let lx = p.right() + 14.0 * s;
        let mut ly = p.y + 8.0 * s;
        let entries: Vec<(String, Color)> = if pie {
            let pseudo = ChartSeries { name: String::new(), values: Vec::new(), x_values: Vec::new(), color: None };
            d.categories.iter().enumerate().map(|(i, c)| (c.clone(), series_color(i, &pseudo, accents))).collect()
        } else {
            d.series.iter().enumerate().map(|(i, x)| (x.name.clone(), series_color(i, x, accents))).collect()
        };
        for (name, col) in entries.iter().take(16) {
            canvas.rect(Rect::new(lx, ly, 10.0 * s, 10.0 * s), *col);
            canvas.text(name, lx + 16.0 * s, ly + 10.0 * s, 12.0 * s, fg, false);
            ly += 20.0 * s;
        }
    }
}

fn axes_and_grid(canvas: &mut dyn ChartPainter, p: Rect, s: f32, top: f64, grid: Color, fg: Color) {
    for g in 1..=4 {
        let y = p.bottom() - p.h * g as f32 / 4.0;
        canvas.line(p.x, y, p.right(), y, 1.0, grid);
        let label = num(top * g as f64 / 4.0);
        canvas.text(&label, p.x - 8.0 * s - label.len() as f32 * 6.0 * s, y + 4.0 * s, 11.0 * s, fg, false);
    }
    canvas.line(p.x, p.bottom(), p.right(), p.bottom(), 1.0, fg);
    canvas.line(p.x, p.y, p.x, p.bottom(), 1.0, fg);
}

#[cfg(test)]
mod tests {
    use super::*;

    const POI_BAR: &str = r#"<c:chartSpace xmlns:c="c" xmlns:a="a"><c:chart><c:title><c:layout/><c:overlay val="0"/></c:title><c:autoTitleDeleted val="0"/><c:plotArea><c:layout/><c:barChart><c:barDir val="bar"/><c:grouping val="clustered"/><c:ser><c:idx val="0"/><c:tx><c:strRef><c:f>Sheet1!$B$1</c:f><c:strCache><c:ptCount val="1"/><c:pt idx="0"><c:v>Sales</c:v></c:pt></c:strCache></c:strRef></c:tx><c:cat><c:strRef><c:strCache><c:ptCount val="4"/><c:pt idx="0"><c:v>1st Qtr</c:v></c:pt><c:pt idx="1"><c:v>2nd Qtr</c:v></c:pt><c:pt idx="2"><c:v>3rd Qtr</c:v></c:pt><c:pt idx="3"><c:v>4th Qtr</c:v></c:pt></c:strCache></c:strRef></c:cat><c:val><c:numRef><c:numCache><c:formatCode>General</c:formatCode><c:ptCount val="4"/><c:pt idx="0"><c:v>8.200000000000001</c:v></c:pt><c:pt idx="1"><c:v>3.2</c:v></c:pt><c:pt idx="2"><c:v>1.4</c:v></c:pt><c:pt idx="3"><c:v>1.2</c:v></c:pt></c:numCache></c:numRef></c:val></c:ser></c:barChart></c:plotArea><c:legend><c:legendPos val="r"/></c:legend></c:chart></c:chartSpace>"#;

    #[test]
    fn reads_an_office_bar_chart() {
        let d = parse_chart_xml(POI_BAR).expect("chart");
        assert_eq!(d.kind, ChartKind::Bar);
        assert_eq!(d.categories, ["1st Qtr", "2nd Qtr", "3rd Qtr", "4th Qtr"]);
        assert_eq!(d.series.len(), 1);
        assert_eq!(d.series[0].name, "Sales");
        assert_eq!(d.series[0].values, [8.200000000000001, 3.2, 1.4, 1.2]);
        assert_eq!(d.title.as_deref(), Some("Sales"));
        assert!(d.legend);
    }

    #[test]
    fn every_kind_survives_its_own_xml() {
        let a = (Color::rgba(200, 0, 80, 255), Color::rgba(0, 90, 200, 255));
        for kind in [ChartKind::Bar, ChartKind::Column, ChartKind::Line, ChartKind::Area, ChartKind::Pie, ChartKind::Doughnut, ChartKind::Scatter] {
            for grouping in [ChartGrouping::Clustered, ChartGrouping::Stacked, ChartGrouping::PercentStacked] {
                if matches!(kind, ChartKind::Pie | ChartKind::Doughnut | ChartKind::Scatter) && grouping != ChartGrouping::Clustered {
                    continue;
                }
                let mut s1 = ChartSeries::new("North & South", alloc::vec![1.0, 2.5, 4.0]);
                if kind == ChartKind::Scatter {
                    s1.x_values = alloc::vec![0.5, 1.5, 3.0];
                }
                s1.color = Some(Color::rgba(0x12, 0x34, 0x56, 255));
                // A series with no colour is written with the one it is drawn in.
                let mut s2 = ChartSeries::new("East", alloc::vec![3.0, 0.0, 7.25]);
                s2.color = Some(a.1);
                if kind == ChartKind::Scatter {
                    s2.x_values = alloc::vec![1.0, 2.0, 3.0];
                }
                let series = if matches!(kind, ChartKind::Pie | ChartKind::Doughnut) { alloc::vec![s1] } else { alloc::vec![s1, s2] };
                let cats = if kind == ChartKind::Scatter { Vec::new() } else { alloc::vec![String::from("a<b"), String::from("Q2"), String::from("Q3")] };
                let data = ChartData { kind, grouping, title: Some(String::from("Revenue")), categories: cats, series, legend: true };
                let back = parse_chart_xml(&chart_xml(&data, a)).expect("parse");
                assert_eq!(back, data, "{kind:?} {grouping:?}");
            }
        }
    }

    #[test]
    fn nice_axis_tops() {
        assert_eq!(nice_max(8.2), 10.0);
        assert_eq!(nice_max(1.2), 2.0);
        assert_eq!(nice_max(230.0), 250.0);
        assert_eq!(nice_max(0.0), 1.0);
    }
}
