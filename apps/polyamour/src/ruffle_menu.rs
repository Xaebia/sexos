// SPDX-License-Identifier: GPL-3.0-only
//! Polyamour's pointer menus (right-click, Shift+A, the editors' operator menus)
//! as Ruffle menus, the system's one context menu: drawn by the desktop above
//! every window, never clipped by Polyamour's edges. Header dropdowns (File,
//! View, ...) stay Polyamour's own: they belong to its menu bar.
//!
//! [`build`] turns a [`Popup`] into a Ruffle [`Menu`] and the operators its
//! rows run (row id `n` runs `ops[n - 1]`). None when it does not fit Ruffle
//! (more than its rows, or submenus deeper than it nests): Polyamour shows its
//! own popup then.

use crate::draw::Rect;
use crate::ui::{MenuItem, Op, Popup};
use sex_pdx::ruffle::{Menu, MAX_DEPTH, NONE, TOP};

/// Whether `p` is a pointer menu (opened where the pointer is, not under a
/// header button).
pub fn is_pointer_menu(p: &Popup) -> bool { p.owner == Rect::default() && p.sub.is_none() }

pub fn build(p: &Popup) -> Option<(Menu, Vec<Op>)> {
    let mut m = Menu::new();
    let mut ops = Vec::new();
    if !p.title.is_empty() { m.header(TOP, &p.title); }
    if !add(&mut m, &mut ops, TOP, &p.items, 1) { return None; }
    if ops.is_empty() || ops.len() > u16::MAX as usize { return None; }
    m.finish();
    m.valid().then_some((m, ops))
}

fn add(m: &mut Menu, ops: &mut Vec<Op>, parent: u8, items: &[MenuItem], depth: usize) -> bool {
    for it in items {
        let before = m.count;
        match it {
            MenuItem::Op(label, hint, op) => {
                ops.push(op.clone());
                let _ = m.child_or_item(parent, ops.len() as u16, label).hint(hint);
            }
            MenuItem::Check(label, on, op) => {
                ops.push(op.clone());
                let _ = m.child_or_item(parent, ops.len() as u16, label).checked(*on);
            }
            MenuItem::Separator => m.separator(parent),
            MenuItem::Heading(label) => m.header(parent, label),
            MenuItem::Sub(label, sub) => {
                if depth >= MAX_DEPTH { return false; }
                let at = m.submenu(parent, label).index();
                if at == NONE || !add(m, ops, at, sub, depth + 1) { return false; }
                continue;
            }
        }
        if m.count == before { return false; }
    }
    true
}

trait ChildOrItem {
    fn child_or_item(&mut self, parent: u8, id: u16, label: &str) -> sex_pdx::ruffle::Row<'_>;
}
impl ChildOrItem for Menu {
    fn child_or_item(&mut self, parent: u8, id: u16, label: &str) -> sex_pdx::ruffle::Row<'_> {
        if parent == TOP { self.item(id, label) } else { self.child(parent, id, label) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(id: &str) -> Op { Op::new(id) }

    #[test]
    fn rows_submenus_and_checks_map_to_ops() {
        let p = Popup::new("Add", vec![
            MenuItem::op("Cube", "", op("mesh.primitive_cube_add")),
            MenuItem::Separator,
            MenuItem::Sub("Light".into(), vec![MenuItem::op("Point", "", op("object.light_add_point")), MenuItem::Heading("More".into())]),
            MenuItem::Check("X-Ray".into(), true, op("view3d.toggle_xray")),
        ], 10, 10);
        assert!(is_pointer_menu(&p));
        let (m, ops) = build(&p).expect("fits Ruffle");
        assert_eq!(ops, vec![op("mesh.primitive_cube_add"), op("object.light_add_point"), op("view3d.toggle_xray")]);
        let ids: Vec<u16> = m.items().iter().map(|i| i.id).filter(|&i| i != 0).collect();
        assert_eq!(ids, vec![1, 2, 3]);
        assert!(m.valid());
    }

    #[test]
    fn too_many_rows_falls_back_to_polyamours_popup() {
        let items = (0..sex_pdx::ruffle::MAX_ITEMS + 1).map(|i| MenuItem::op(&format!("Row {i}"), "", op("x"))).collect();
        assert!(build(&Popup::new("", items, 0, 0)).is_none());
    }

    #[test]
    fn header_dropdowns_stay_in_window() {
        let mut p = Popup::new("File", vec![MenuItem::op("Open", "Ctrl+O", op("wm.open"))], 0, 20);
        p.owner = Rect::new(0, 0, 40, 20);
        assert!(!is_pointer_menu(&p));
    }
}
