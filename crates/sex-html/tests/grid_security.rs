// SPDX-License-Identifier: GPL-3.0-only
//! Security, DoS/OOM resistance, overflow safety, and placement-parity tests for `sex_html::grid`.

use sex_html::grid::{
    expand_template, layout_grid, parse_track_list, repeat, repeat_list, AutoFlow, GridContainer,
    GridItem, GridLine, GridPlacement, TrackSize, TrackTemplate, MAX_GRID_TRACKS, MAX_REPEAT_COUNT,
    MAX_REPEAT_DEPTH,
};

#[test]
fn repeat_huge_count_is_capped() {
    let parsed = parse_track_list("repeat(100000000, 10px)");
    assert!(parsed.len() <= MAX_GRID_TRACKS);
    assert_eq!(parsed.len(), MAX_REPEAT_COUNT.min(MAX_GRID_TRACKS));

    let multi = parse_track_list("repeat(100000000, 10px 20px) repeat(100000000, 1fr)");
    assert_eq!(multi.len(), MAX_GRID_TRACKS);

    let r1 = repeat(usize::MAX, TrackSize::Px(10.0));
    assert_eq!(r1.len(), MAX_REPEAT_COUNT.min(MAX_GRID_TRACKS));

    let r2 = repeat_list(usize::MAX, &[TrackSize::Px(1.0), TrackSize::Fr(1.0)]);
    assert_eq!(r2.len(), MAX_GRID_TRACKS);

    let r3 = expand_template(&[
        TrackTemplate::Repeat(usize::MAX, vec![TrackSize::Auto]),
        TrackTemplate::Single(TrackSize::Px(10.0)),
    ]);
    assert_eq!(r3.len(), MAX_GRID_TRACKS);
}

#[test]
fn repeat_deep_nesting_and_minmax_nesting_do_not_overflow() {
    let depth = 64;
    let mut expr = String::from("10px");
    for _ in 0..depth {
        expr = format!("repeat(2, {expr})");
    }
    let parsed = parse_track_list(&expr);
    assert!(parsed.len() <= MAX_GRID_TRACKS);
    assert!(parsed.is_empty(), "nesting past MAX_REPEAT_DEPTH ({MAX_REPEAT_DEPTH}) must stop");

    // Exponentially growing nested repeats within depth cap must still obey MAX_GRID_TRACKS.
    let exp_nested = parse_track_list("repeat(10, repeat(10, repeat(10, repeat(10, repeat(10, 1px)))))");
    assert_eq!(exp_nested.len(), MAX_GRID_TRACKS);

    // Deeply nested minmax() must stop without stack overflow.
    let mut mm = String::from("10px");
    for _ in 0..64 {
        mm = format!("minmax({mm}, 1fr)");
    }
    assert!(parse_track_list(&mm).is_empty());

    // Direct AST construction of deeply nested MinMax must not stack overflow in flex_factor / layout.
    let mut ast = TrackSize::Fr(1.0);
    for _ in 0..2000 {
        ast = TrackSize::minmax(TrackSize::Px(1.0), ast);
    }
    assert_eq!(ast.flex_factor(), Some(1.0));
    let c = GridContainer::new(vec![ast], vec![TrackSize::Px(10.0)]);
    let layout = layout_grid(&c, &[GridItem::new(0)], 200.0, Some(10.0));
    assert!(layout.cols[0].size.is_finite());
}

#[test]
fn invalid_repeat_counts_and_auto_fill_utf8_do_not_panic() {
    for input in [
        "repeat(auto-fill, minmax(120px, 1fr))",
        "repeat(auto-fit, 100px)",
        "repeat(-5, 10px)",
        "repeat(0, 10px)",
        "repeat(999999999999999999999999999999999999, 10px)",
        "repeat(100000000, )",
        "repeat(2, invalid)",
        "repeat(2, 10px)(foo)",
        "minmax(10px, 20px)(30px)",
        // Multi-byte UTF-8 boundary cases that previously panicked on byte slicing:
        "aéééééé",
        "éx",
        "ééé%",
        "ééfr",
        "(((((repeat(2, 10px",
    ] {
        let tracks = parse_track_list(input);
        assert!(tracks.len() <= MAX_GRID_TRACKS, "input={input}");
    }
}

#[test]
fn huge_explicit_line_and_usize_max_span_do_not_oom_or_wrap() {
    let container = GridContainer::new(repeat(3, TrackSize::Px(100.0)), repeat(2, TrackSize::Px(50.0)))
        .with_auto_columns(TrackSize::Px(10.0))
        .with_auto_rows(TrackSize::Px(10.0));

    let items = vec![
        GridItem::new(0)
            .with_col(GridPlacement::line(1_000_000))
            .with_row(GridPlacement::line(1_000_000)),
        GridItem::new(1)
            .with_col(GridPlacement {
                start: GridLine::Line(9_999),
                end: GridLine::Span(usize::MAX),
            })
            .with_row(GridPlacement {
                start: GridLine::Span(usize::MAX),
                end: GridLine::Line(2),
            }),
        GridItem::new(2)
            .with_col(GridPlacement::parse("span 18446744073709551615"))
            .with_row(GridPlacement::range(i32::MIN, i32::MAX)),
        GridItem::new(3),
    ];

    let layout = layout_grid(&container, &items, 1000.0, Some(500.0));
    assert!(layout.cols.len() <= MAX_GRID_TRACKS);
    assert!(layout.rows.len() <= MAX_GRID_TRACKS);
    assert!(layout.total_width.is_finite());
    assert!(layout.total_height.is_finite());
    for p in &layout.items {
        assert!(p.col_start.saturating_add(p.col_span) <= MAX_GRID_TRACKS);
        assert!(p.row_start.saturating_add(p.row_span) <= MAX_GRID_TRACKS);
        assert!(p.x.is_finite() && p.y.is_finite() && p.width.is_finite() && p.height.is_finite());
    }
}

#[test]
fn large_full_grid_blocker_terminates_cleanly() {
    let container = GridContainer::new(Vec::new(), Vec::new())
        .with_auto_columns(TrackSize::Px(10.0))
        .with_auto_rows(TrackSize::Px(10.0));
    let items = vec![
        GridItem::new(0)
            .with_col(GridPlacement::range(1, 10_001))
            .with_row(GridPlacement::range(1, 10_001)),
        GridItem::new(1),
        GridItem::new(2).with_col(GridPlacement::span(4)),
    ];
    let layout = layout_grid(&container, &items, 1000.0, Some(1000.0));
    assert_eq!(layout.items.len(), 3);
    assert_eq!(layout.items[0].col_start, 0);
    assert_eq!(layout.items[0].col_span, MAX_GRID_TRACKS);
    assert_eq!(layout.items[0].row_start, 0);
    assert_eq!(layout.items[0].row_span, MAX_GRID_TRACKS);
    // Items 1 and 2 hit the full-grid overflow clamp at the last row.
    assert_eq!(layout.items[1].row_start, MAX_GRID_TRACKS - 1);
    assert_eq!(layout.items[2].row_start, MAX_GRID_TRACKS - 1);
    assert!(layout.cols.len() <= MAX_GRID_TRACKS);
    assert!(layout.rows.len() <= MAX_GRID_TRACKS);
}

#[test]
fn line_end_index_allows_full_10k_track_span_and_negative_end_line() {
    let c10k = GridContainer::new(
        repeat(MAX_GRID_TRACKS, TrackSize::Px(1.0)),
        repeat(MAX_GRID_TRACKS, TrackSize::Px(1.0)),
    );
    let items = vec![
        GridItem::new(0)
            .with_col(GridPlacement::range(1, 10_001))
            .with_row(GridPlacement::range(1, 10_001)),
        GridItem::new(1)
            .with_col(GridPlacement::range(1, -1))
            .with_row(GridPlacement::range(1, -1)),
        GridItem::new(2)
            .with_col(GridPlacement { start: GridLine::Auto, end: GridLine::Line(-1) })
            .with_row(GridPlacement { start: GridLine::Auto, end: GridLine::Line(-1) }),
        GridItem::new(3)
            .with_col(GridPlacement::range(10_001, 10_001))
            .with_row(GridPlacement { start: GridLine::Span(5), end: GridLine::Line(10_001) }),
    ];
    let layout = layout_grid(&c10k, &items, 10_000.0, Some(10_000.0));
    assert_eq!((layout.items[0].col_start, layout.items[0].col_span), (0, MAX_GRID_TRACKS));
    assert_eq!((layout.items[0].row_start, layout.items[0].row_span), (0, MAX_GRID_TRACKS));
    assert_eq!((layout.items[1].col_start, layout.items[1].col_span), (0, MAX_GRID_TRACKS));
    assert_eq!((layout.items[1].row_start, layout.items[1].row_span), (0, MAX_GRID_TRACKS));
    assert_eq!((layout.items[2].col_start, layout.items[2].col_span), (MAX_GRID_TRACKS - 1, 1));
    assert_eq!((layout.items[2].row_start, layout.items[2].row_span), (MAX_GRID_TRACKS - 1, 1));
    assert_eq!((layout.items[3].col_start, layout.items[3].col_span), (MAX_GRID_TRACKS - 1, 1));
    assert_eq!((layout.items[3].row_start, layout.items[3].row_span), (MAX_GRID_TRACKS - 5, 5));
}

#[test]
fn pass3_secondary_axis_locked_respects_max_grid_tracks_bound() {
    // Row flow: cursor_row reaches MAX_GRID_TRACKS after Item 0 fills all 10k rows.
    let row_c = GridContainer::new(Vec::new(), Vec::new()).with_auto_flow(AutoFlow::Row);
    let row_items = vec![
        GridItem::new(0)
            .with_col(GridPlacement::line(1))
            .with_row(GridPlacement::range(1, 10_000)),
        GridItem::new(1)
            .with_col(GridPlacement::line(1))
            .with_row(GridPlacement::auto()),
        GridItem::new(2)
            .with_col(GridPlacement::line(2))
            .with_row(GridPlacement::span(5)),
        GridItem::new(3)
            .with_col(GridPlacement::line(3))
            .with_row(GridPlacement { start: GridLine::Span(usize::MAX), end: GridLine::Auto }),
    ];
    let rl = layout_grid(&row_c, &row_items, 1000.0, None);
    for p in &rl.items {
        assert!(p.col_start.saturating_add(p.col_span) <= MAX_GRID_TRACKS, "row-flow col OOB: {p:?}");
        assert!(p.row_start.saturating_add(p.row_span) <= MAX_GRID_TRACKS, "row-flow row OOB: {p:?}");
    }
    assert!(rl.rows.len() <= MAX_GRID_TRACKS);

    // Column flow: symmetric check when cursor_col hits MAX_GRID_TRACKS.
    let col_c = GridContainer::new(Vec::new(), Vec::new()).with_auto_flow(AutoFlow::Column);
    let col_items = vec![
        GridItem::new(0)
            .with_row(GridPlacement::line(1))
            .with_col(GridPlacement::range(1, 10_000)),
        GridItem::new(1)
            .with_row(GridPlacement::line(1))
            .with_col(GridPlacement::auto()),
        GridItem::new(2)
            .with_row(GridPlacement::line(2))
            .with_col(GridPlacement::span(5)),
        GridItem::new(3)
            .with_row(GridPlacement::line(3))
            .with_col(GridPlacement { start: GridLine::Span(usize::MAX), end: GridLine::Auto }),
    ];
    let cl = layout_grid(&col_c, &col_items, 1000.0, Some(1000.0));
    for p in &cl.items {
        assert!(p.col_start.saturating_add(p.col_span) <= MAX_GRID_TRACKS, "col-flow col OOB: {p:?}");
        assert!(p.row_start.saturating_add(p.row_span) <= MAX_GRID_TRACKS, "col-flow row OOB: {p:?}");
    }
    assert!(cl.cols.len() <= MAX_GRID_TRACKS);
}

#[test]
fn sparse_rows_overflow_advances_cursor_and_stays_bounded() {
    // 313 full-width items of row_span = 32 (<= SPARSE_ROW_EXPAND_LIMIT) fill all 10k rows in sparse_rows.
    let mut items = Vec::with_capacity(513);
    for i in 0..313usize {
        let start_line = (i * 32 + 1) as i32;
        items.push(
            GridItem::new(i)
                .with_col(GridPlacement::range(1, 10_001))
                .with_row(GridPlacement::line_span(start_line, 32)),
        );
    }
    for j in 0..200usize {
        items.push(GridItem::new(313 + j));
    }
    let container = GridContainer::new(Vec::new(), Vec::new()).with_auto_flow(AutoFlow::Row);
    let layout = layout_grid(&container, &items, 1000.0, None);
    assert_eq!(layout.items.len(), 513);
    assert!(layout.cols.len() <= MAX_GRID_TRACKS);
    assert!(layout.rows.len() <= MAX_GRID_TRACKS);
    for p in &layout.items {
        assert!(p.col_start.saturating_add(p.col_span) <= MAX_GRID_TRACKS);
        assert!(p.row_start.saturating_add(p.row_span) <= MAX_GRID_TRACKS);
    }
    for p in &layout.items[313..] {
        assert_eq!(p.row_start, MAX_GRID_TRACKS - 1);
    }
}

#[test]
fn zero_tracks_zero_fr_and_nan_inf_inputs_stay_finite() {
    // 0 tracks, 0 items.
    let empty = layout_grid(&GridContainer::default(), &[], 500.0, Some(300.0));
    assert!(empty.cols.is_empty());
    assert!(empty.rows.is_empty());
    assert_eq!(empty.total_width, 0.0);
    assert_eq!(empty.total_height, 0.0);

    // Parsed NaN/Inf/negative/0fr.
    let parsed = parse_track_list("NaNpx inffr -inffr -5px 0fr 1e39%");
    assert_eq!(parsed, vec![TrackSize::Px(0.0), TrackSize::Fr(0.0)]);

    // Direct NaN/Inf/0fr container and items.
    let bad = GridContainer::new(
        vec![
            TrackSize::Fr(0.0),
            TrackSize::Fr(f32::NAN),
            TrackSize::Fr(f32::INFINITY),
            TrackSize::Px(f32::NAN),
            TrackSize::Px(f32::INFINITY),
            TrackSize::Pct(f32::INFINITY),
        ],
        vec![TrackSize::Fr(0.0), TrackSize::Px(f32::NEG_INFINITY)],
    )
    .with_gaps(f32::NAN, f32::INFINITY);

    let items = vec![
        GridItem::new(0).with_intrinsic(f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN),
        GridItem::new(1).with_content_size(f32::INFINITY, f32::NAN),
    ];

    for avail_h in [Some(f32::NAN), Some(f32::INFINITY), Some(-10.0), None] {
        let layout = layout_grid(&bad, &items, f32::NAN, avail_h);
        assert!(layout.total_width.is_finite() && layout.total_width >= 0.0);
        assert!(layout.total_height.is_finite() && layout.total_height >= 0.0);
        for t in layout.cols.iter().chain(layout.rows.iter()) {
            assert!(t.offset.is_finite() && t.offset >= 0.0);
            assert!(t.size.is_finite() && t.size >= 0.0);
        }
        for p in &layout.items {
            assert!(p.x.is_finite() && p.y.is_finite());
            assert!(p.width.is_finite() && p.height.is_finite());
        }
    }
}

/// Simple reference dense placement oracle for verifying exact parity with the hybrid grid.
fn reference_place(
    explicit_cols: usize,
    explicit_rows: usize,
    auto_flow: AutoFlow,
    items: &[(Result<(usize, usize), usize>, Result<(usize, usize), usize>)],
) -> Vec<(usize, usize, usize, usize)> {
    let mut cells: Vec<Vec<bool>> = vec![vec![false; explicit_cols.max(1)]; explicit_rows.max(1)];
    let ensure = |grid: &mut Vec<Vec<bool>>, c: usize, r: usize| {
        if r > grid.len() {
            let cols = grid[0].len();
            grid.resize(r, vec![false; cols]);
        }
        if c > grid[0].len() {
            for row in grid.iter_mut() {
                row.resize(c, false);
            }
        }
    };
    let is_free = |grid: &Vec<Vec<bool>>, r: usize, c: usize, rsp: usize, csp: usize| {
        for rr in r..r + rsp {
            if rr >= grid.len() {
                continue;
            }
            for cc in c..c + csp {
                if cc >= grid[rr].len() {
                    continue;
                }
                if grid[rr][cc] {
                    return false;
                }
            }
        }
        true
    };
    let mark = |grid: &mut Vec<Vec<bool>>, r: usize, c: usize, rsp: usize, csp: usize| {
        ensure(grid, c + csp, r + rsp);
        for rr in r..r + rsp {
            for cc in c..c + csp {
                grid[rr][cc] = true;
            }
        }
    };

    let mut placed = vec![None; items.len()];
    for (i, &(cr, rr)) in items.iter().enumerate() {
        if let (Ok((cs, csp)), Ok((rs, rsp))) = (cr, rr) {
            mark(&mut cells, rs, cs, rsp, csp);
            placed[i] = Some((cs, csp, rs, rsp));
        }
    }
    let is_col = auto_flow.is_column();
    let is_dense = auto_flow.is_dense();
    if !is_col {
        for (i, &(cr, rr)) in items.iter().enumerate() {
            if placed[i].is_some() {
                continue;
            }
            if let (Err(csp), Ok((rs, rsp))) = (cr, rr) {
                let mut c = 0;
                while !is_free(&cells, rs, c, rsp, csp) {
                    c += 1;
                }
                mark(&mut cells, rs, c, rsp, csp);
                placed[i] = Some((c, csp, rs, rsp));
            }
        }
    } else {
        for (i, &(cr, rr)) in items.iter().enumerate() {
            if placed[i].is_some() {
                continue;
            }
            if let (Ok((cs, csp)), Err(rsp)) = (cr, rr) {
                let mut r = 0;
                while !is_free(&cells, r, cs, rsp, csp) {
                    r += 1;
                }
                mark(&mut cells, r, cs, rsp, csp);
                placed[i] = Some((cs, csp, r, rsp));
            }
        }
    }

    let max_cols = cells[0].len().max(explicit_cols).max(1);
    let max_rows = cells.len().max(explicit_rows).max(1);
    let (mut cur_r, mut cur_c) = (0usize, 0usize);
    for (i, &(cr, rr)) in items.iter().enumerate() {
        if placed[i].is_some() {
            continue;
        }
        if !is_col {
            match (cr, rr) {
                (Ok((cs, csp)), Err(rsp)) => {
                    let mut r = if is_dense { 0 } else { cur_r };
                    while !is_free(&cells, r, cs, rsp, csp) {
                        r += 1;
                    }
                    mark(&mut cells, r, cs, rsp, csp);
                    placed[i] = Some((cs, csp, r, rsp));
                    if !is_dense {
                        cur_r = r;
                        cur_c = cs + csp;
                    }
                }
                (Err(csp), Err(rsp)) => {
                    let grid_cols = max_cols.max(csp);
                    let (mut r, mut c) = if is_dense { (0, 0) } else { (cur_r, cur_c) };
                    loop {
                        if c + csp > grid_cols {
                            c = 0;
                            r += 1;
                        }
                        if is_free(&cells, r, c, rsp, csp) {
                            mark(&mut cells, r, c, rsp, csp);
                            placed[i] = Some((c, csp, r, rsp));
                            if !is_dense {
                                cur_r = r;
                                cur_c = c + csp;
                            }
                            break;
                        }
                        c += 1;
                    }
                }
                _ => {}
            }
        } else {
            match (cr, rr) {
                (Err(csp), Ok((rs, rsp))) => {
                    let mut c = if is_dense { 0 } else { cur_c };
                    while !is_free(&cells, rs, c, rsp, csp) {
                        c += 1;
                    }
                    mark(&mut cells, rs, c, rsp, csp);
                    placed[i] = Some((c, csp, rs, rsp));
                    if !is_dense {
                        cur_c = c;
                        cur_r = rs + rsp;
                    }
                }
                (Err(csp), Err(rsp)) => {
                    let grid_rows = max_rows.max(rsp);
                    let (mut r, mut c) = if is_dense { (0, 0) } else { (cur_r, cur_c) };
                    loop {
                        if r + rsp > grid_rows {
                            r = 0;
                            c += 1;
                        }
                        if is_free(&cells, r, c, rsp, csp) {
                            mark(&mut cells, r, c, rsp, csp);
                            placed[i] = Some((c, csp, r, rsp));
                            if !is_dense {
                                cur_c = c;
                                cur_r = r + rsp;
                            }
                            break;
                        }
                        r += 1;
                    }
                }
                _ => {}
            }
        }
    }
    placed.into_iter().map(Option::unwrap).collect()
}

#[test]
fn hybrid_occupancy_matches_dense_oracle_across_all_flows_and_tiers() {
    // Mix explicit, row-locked, col-locked, spanning, wide (col >= 64), and tall (row_span > 32).
    let specs: Vec<(GridPlacement, GridPlacement)> = vec![
        (GridPlacement::range(2, 4), GridPlacement::range(1, 3)),
        (GridPlacement::line_span(63, 4), GridPlacement::line(2)), // crosses small_rows 64-col boundary!
        (GridPlacement::line_span(1, 2), GridPlacement::line_span(3, 35)), // hits large_rects!
        (GridPlacement::span(3), GridPlacement::line(1)),
        (GridPlacement::line(1), GridPlacement::span(2)),
        (GridPlacement::span(2), GridPlacement::span(2)),
        (GridPlacement::auto(), GridPlacement::auto()),
        (GridPlacement::span(5), GridPlacement::auto()),
        (GridPlacement::auto(), GridPlacement::span(3)),
        (GridPlacement::auto(), GridPlacement::auto()),
        (GridPlacement::line(70), GridPlacement::auto()), // sparse col > 64
        (GridPlacement::auto(), GridPlacement::line(40)), // sparse row
    ];

    let items: Vec<GridItem> = specs
        .iter()
        .enumerate()
        .map(|(i, &(c, r))| GridItem::new(i).with_col(c).with_row(r))
        .collect();

    let resolved: Vec<(Result<(usize, usize), usize>, Result<(usize, usize), usize>)> = specs
        .iter()
        .map(|&(c, r)| {
            let resolve_small = |p: GridPlacement, exp: usize| -> Result<(usize, usize), usize> {
                let el = exp as i32 + 1;
                let to0 = |l: i32| if l == 0 { None } else { Some((if l > 0 { l - 1 } else { el + l }).max(0) as usize) };
                match (p.start, p.end) {
                    (GridLine::Line(s), GridLine::Line(e)) => {
                        let (a, b) = (to0(s).unwrap(), to0(e).unwrap());
                        Ok(if a == b { (a, 1) } else if a < b { (a, b - a) } else { (b, a - b) })
                    }
                    (GridLine::Line(s), GridLine::Span(sp)) => Ok((to0(s).unwrap(), sp.max(1))),
                    (GridLine::Span(sp), GridLine::Line(e)) => {
                        let sp = sp.max(1);
                        Ok((to0(e).unwrap().saturating_sub(sp), sp))
                    }
                    (GridLine::Line(s), GridLine::Auto) => Ok((to0(s).unwrap(), 1)),
                    (GridLine::Auto, GridLine::Line(e)) => Ok((to0(e).unwrap().saturating_sub(1), 1)),
                    (GridLine::Span(sp), _) | (_, GridLine::Span(sp)) => Err(sp.max(1)),
                    _ => Err(1),
                }
            };
            (resolve_small(c, 6), resolve_small(r, 4))
        })
        .collect();

    for flow in [AutoFlow::Row, AutoFlow::RowDense, AutoFlow::Column, AutoFlow::ColumnDense] {
        let container = GridContainer::new(repeat(6, TrackSize::Px(20.0)), repeat(4, TrackSize::Px(20.0)))
            .with_auto_flow(flow);
        let got: Vec<(usize, usize, usize, usize)> = layout_grid(&container, &items, 400.0, Some(400.0))
            .items
            .into_iter()
            .map(|p| (p.col_start, p.col_span, p.row_start, p.row_span))
            .collect();
        let expected = reference_place(6, 4, flow, &resolved);
        assert_eq!(got, expected, "mismatch for flow={flow:?}");
    }
}
