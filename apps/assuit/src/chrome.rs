// SPDX-License-Identifier: GPL-3.0-only
//! Assuit's menus (File, Edit, Insert, Format, Layout, Tools, View, Help) and toolbar,
//! drawn by the office apps' shared chrome (`sex_office::chrome`). Each item names the
//! key it stands for, so a menu and its shortcut run the same code.
pub use sex_office::chrome::*;

/// Act::App: start an empty document (Ctrl+N).
pub const NEW: u8 = 1;
/// Act::App: Review menu commands (tracked changes & comments).
pub const TRACK_CHANGES: u8 = 2;
pub const NEW_COMMENT: u8 = 3;
pub const EDIT_COMMENT: u8 = 4;
pub const DELETE_COMMENT: u8 = 5;
pub const ACCEPT_CHANGE: u8 = 6;
pub const REJECT_CHANGE: u8 = 7;
pub const ACCEPT_ALL_CHANGES: u8 = 8;
pub const REJECT_ALL_CHANGES: u8 = 9;
pub const NEXT_CHANGE: u8 = 10;
pub const PREV_CHANGE: u8 = 11;

const FILE: &[Item] = &[
    Some(("New", "Ctrl+N", Act::App(NEW))),
    Some(("Open…", "Ctrl+O", ctrl(k::O))),
    None,
    Some(("Save", "Ctrl+S", ctrl(k::S))),
    Some(("Save As…", "Ctrl+Shift+S", ctrl_shift(k::S))),
    Some(("Export a Copy…", "Ctrl+Shift+E", ctrl_shift(k::E))),
    None,
    Some(("Print Preview", "Ctrl+Alt+P", ctrl_alt(k::P))),
    Some(("Export as PDF", "Ctrl+P", ctrl(k::P))),
    Some(("Export Pages as PDF…", "Ctrl+Shift+P", ctrl_shift(k::P))),
];
const EDIT: &[Item] = &[
    Some(("Undo", "Ctrl+Z", ctrl(k::Z))),
    Some(("Redo", "Ctrl+Y", ctrl(k::Y))),
    None,
    Some(("Cut", "Ctrl+X", ctrl(k::X))),
    Some(("Copy", "Ctrl+C", ctrl(k::C))),
    Some(("Paste", "Ctrl+V", ctrl(k::V))),
    Some(("Select All", "Ctrl+A", ctrl(k::A))),
    None,
    Some(("Find…", "Ctrl+F", ctrl(k::F))),
    Some(("Find and Replace…", "Ctrl+H", ctrl(k::H))),
    Some(("Go to Page…", "Ctrl+G", ctrl(k::G))),
];
const INSERT: &[Item] = &[
    Some(("Table…", "Ctrl+T", ctrl(k::T))),
    Some(("Picture…", "Ctrl+Shift+I", ctrl_shift(k::I))),
    Some(("Link…", "Ctrl+K", ctrl(k::K))),
    None,
    Some(("Footnote…", "Ctrl+Shift+N", ctrl_shift(k::N))),
    Some(("Endnote…", "Ctrl+Alt+E", ctrl_alt(k::E))),
    None,
    Some(("Table of Contents…", "Ctrl+Alt+T", ctrl_alt(k::T))),
    Some(("Page Numbers…", "Ctrl+Alt+N", ctrl_alt(k::N))),
];
const FORMAT: &[Item] = &[
    Some(("Bold", "Ctrl+B", ctrl(k::B))),
    Some(("Italic", "Ctrl+I", ctrl(k::I))),
    Some(("Underline", "Ctrl+U", ctrl(k::U))),
    None,
    Some(("Paragraph Style…", "Ctrl+Shift+Y", ctrl_shift(k::Y))),
    Some(("Line and Paragraph Spacing…", "Ctrl+Alt+S", ctrl_alt(k::S))),
    Some(("Indents…", "Ctrl+Alt+I", ctrl_alt(k::I))),
    Some(("Bullets and Numbering…", "Ctrl+Alt+L", ctrl_alt(k::L))),
    None,
    Some(("Edit Table…", "Ctrl+Shift+T", ctrl_shift(k::T))),
    Some(("Picture Alt Text…", "Ctrl+Shift+R", ctrl_shift(k::R))),
    Some(("Picture Width…", "Ctrl+Shift+O", ctrl_shift(k::O))),
    Some(("Crop Picture…", "Ctrl+Shift+C", ctrl_shift(k::C))),
    Some(("Picture Text Flow…", "Ctrl+Shift+W", ctrl_shift(k::W))),
    Some(("Remove Link", "Ctrl+Alt+K", ctrl_alt(k::K))),
];
const LAYOUT: &[Item] = &[
    Some(("Paper Size…", "Ctrl+Shift+L", ctrl_shift(k::L))),
    Some(("Margins…", "Ctrl+Shift+M", ctrl_shift(k::M))),
    None,
    Some(("Edit Header", "Ctrl+Alt+H", ctrl_alt(k::H))),
    Some(("Edit Footer", "Ctrl+Alt+F", ctrl_alt(k::F))),
    Some(("New Section Header/Footer…", "Ctrl+Alt+Shift+H", ctrl_alt_shift(k::H))),
    None,
    Some(("Edit Note at Caret", "Ctrl+Alt+Shift+E", ctrl_alt_shift(k::E))),
    Some(("Footnote and Endnote Options…", "Ctrl+Alt+Shift+F", ctrl_alt_shift(k::F))),
    Some(("Convert Notes…", "Ctrl+Alt+Shift+N", ctrl_alt_shift(k::N))),
];
const REVIEW: &[Item] = &[
    Some(("Track Changes", "", Act::App(TRACK_CHANGES))),
    None,
    Some(("New Comment…", "", Act::App(NEW_COMMENT))),
    Some(("Edit Comment…", "", Act::App(EDIT_COMMENT))),
    Some(("Delete Comment", "", Act::App(DELETE_COMMENT))),
    None,
    Some(("Previous Change", "", Act::App(PREV_CHANGE))),
    Some(("Next Change", "", Act::App(NEXT_CHANGE))),
    None,
    Some(("Accept Change", "", Act::App(ACCEPT_CHANGE))),
    Some(("Reject Change", "", Act::App(REJECT_CHANGE))),
    Some(("Accept All Changes", "", Act::App(ACCEPT_ALL_CHANGES))),
    Some(("Reject All Changes", "", Act::App(REJECT_ALL_CHANGES))),
];
const TOOLS: &[Item] = &[
    Some(("Spelling…", "F7", plain(k::F7))),
    Some(("Show Spelling Marks", "Ctrl+Shift+U", ctrl_shift(k::U))),
    Some(("Language…", "Ctrl+Shift+K", ctrl_shift(k::K))),
    Some(("Custom Dictionary…", "Ctrl+Shift+D", ctrl_shift(k::D))),
];
const VIEW: &[Item] = &[
    Some(("Zoom In", "Ctrl+=", ctrl(k::EQUAL))),
    Some(("Zoom Out", "Ctrl+-", ctrl(k::MINUS))),
    Some(("Fit Width", "Ctrl+0", ctrl(k::ZERO))),
    None,
    Some(("Styles Panel", "", Act::Panel)),
    Some(("Print Preview", "Ctrl+Alt+P", ctrl_alt(k::P))),
];
const HELP: &[Item] = &[
    Some(("Keyboard Shortcuts", "Ctrl+Shift+/", ctrl_shift(k::SLASH))),
];

pub const MENUS: &[Menu] = &[
    ("File", FILE), ("Edit", EDIT), ("Insert", INSERT), ("Format", FORMAT),
    ("Layout", LAYOUT), ("Review", REVIEW), ("Tools", TOOLS), ("View", VIEW), ("Help", HELP),
];

/// The toolbar: (face, tooltip, action); `None` is a gap.
pub const BUTTONS: &[Button] = &[
    Some((Face::Icon("file"), "New (Ctrl+N)", Act::App(NEW))),
    Some((Face::Icon("folder-open"), "Open (Ctrl+O)", ctrl(k::O))),
    Some((Face::Icon("save"), "Save (Ctrl+S)", ctrl(k::S))),
    None,
    Some((Face::Icon("undo"), "Undo (Ctrl+Z)", ctrl(k::Z))),
    Some((Face::Icon("redo"), "Redo (Ctrl+Y)", ctrl(k::Y))),
    None,
    Some((Face::Icon("cut"), "Cut (Ctrl+X)", ctrl(k::X))),
    Some((Face::Icon("copy"), "Copy (Ctrl+C)", ctrl(k::C))),
    Some((Face::Icon("paste"), "Paste (Ctrl+V)", ctrl(k::V))),
    None,
    Some((Face::Bold, "Bold (Ctrl+B)", ctrl(k::B))),
    Some((Face::Italic, "Italic (Ctrl+I)", ctrl(k::I))),
    Some((Face::Underline, "Underline (Ctrl+U)", ctrl(k::U))),
    None,
    Some((Face::Icon("list"), "Bullets and Numbering (Ctrl+Alt+L)", ctrl_alt(k::L))),
    Some((Face::Icon("grid"), "Insert Table (Ctrl+T)", ctrl(k::T))),
    Some((Face::Icon("image"), "Insert Picture (Ctrl+Shift+I)", ctrl_shift(k::I))),
    Some((Face::Icon("link"), "Insert Link (Ctrl+K)", ctrl(k::K))),
    None,
    Some((Face::Icon("search"), "Find (Ctrl+F)", ctrl(k::F))),
    Some((Face::Icon("check"), "Spelling (F7)", plain(k::F7))),
    None,
    Some((Face::Icon("minus"), "Zoom Out (Ctrl+-)", ctrl(k::MINUS))),
    Some((Face::Icon("plus"), "Zoom In (Ctrl+=)", ctrl(k::EQUAL))),
    Some((Face::Icon("font"), "Styles Panel", Act::Panel)),
];

