// SPDX-License-Identifier: GPL-3.0-only
use super::{canvas_size, premul_channel, CanvasKey, Canvases, Fonts, Surface, MAX_PIXELS, MAX_SIDE};
use crate::Image;
use alloc::{boxed::Box, rc::Rc, string::String, vec, vec::Vec};
use core::cell::RefCell;
use sex_js::Document;

fn sync_canvas_slot(table: &mut Vec<(String, Rc<Image>)>, node: usize, image: &Rc<Image>) {
    let key = CanvasKey::new(node);
    let key_str = key.as_str();
    match table.iter_mut().find(|(name, _)| name == key_str) {
        Some((_, slot)) => {
            if !Rc::ptr_eq(slot, image) {
                *slot = Rc::clone(image);
            }
        }
        None => table.push((String::from(key_str), Rc::clone(image))),
    }
}

/// Synchronous script access and end-of-turn painting share the same page surfaces.
#[derive(Default)]
pub struct PageCanvases {
    surfaces: Rc<RefCell<Canvases>>,
    pending: Rc<RefCell<Vec<usize>>>,
}

impl PageCanvases {
    pub fn new() -> Self {
        Self::default()
    }

    /// Called only when the browser has verified the source of the decoded image.
    pub fn allow_image(&self, name: &str) {
        self.surfaces
            .borrow_mut()
            .readable_images
            .insert(name.into());
    }

    pub fn connect(&self, doc: &mut Document) {
        let surfaces = self.surfaces.clone();
        let pending = self.pending.clone();
        let mut scratch = None;
        doc.canvas_pixels = Some(Box::new(move |doc, node, args| {
            let fonts = match scratch.as_mut() {
                Some(f) => f,
                None => scratch.insert(Fonts::new()?),
            };
            core::mem::swap(&mut fonts.images, &mut doc.pictures);
            let mut canvases = surfaces.borrow_mut();
            canvases.run_queue(fonts, &doc.dom, core::mem::take(&mut doc.canvas_queue));
            let mut pending = pending.borrow_mut();
            for &id in &canvases.drew {
                if !pending.contains(&id) {
                    pending.push(id);
                }
            }
            let size = canvas_size(&doc.dom, node);
            let result = canvases.pixel_request(fonts, node, size, args);
            if matches!(args.first().copied(), Some(b"put" | b"snapshot"))
                && !pending.contains(&node)
            {
                pending.push(node);
            }
            core::mem::swap(&mut fonts.images, &mut doc.pictures);
            result
        }));
    }

    pub fn present(&self, fonts: &mut Fonts, doc: &mut Document) -> Vec<usize> {
        let mut canvases = self.surfaces.borrow_mut();
        let mut changed = core::mem::take(&mut *self.pending.borrow_mut());
        for &node in &changed {
            let key = CanvasKey::new(node);
            let key_str = key.as_str();
            if let Some((_, image)) = doc.pictures.iter().find(|(name, _)| name == key_str) {
                sync_canvas_slot(&mut fonts.images, node, image);
            }
        }
        let queue = core::mem::take(&mut doc.canvas_queue);
        if !queue.is_empty() {
            // Temporarily detach `doc.pictures`'s shared `Rc` handles for queued canvases
            // that currently alias `fonts.images`, so `Canvases::publish` can succeed with
            // `Rc::get_mut` and unpremultiply only the dirty rectangle in place (unless an
            // external holder also retains the image).
            let mut detached: Vec<(usize, usize)> = Vec::new();
            let mut placeholder: Option<Rc<Image>> = None;
            for &(node, _) in &queue {
                if detached.iter().any(|&(_, n)| n == node) {
                    continue;
                }
                let key = CanvasKey::new(node);
                let key_str = key.as_str();
                if let Some((_, font_img)) = fonts.images.iter().find(|(name, _)| name == key_str) {
                    if let Some(doc_idx) = doc
                        .pictures
                        .iter()
                        .position(|(name, img)| name == key_str && Rc::ptr_eq(img, font_img))
                    {
                        let empty = placeholder.get_or_insert_with(|| {
                            Rc::new(Image {
                                width: 0,
                                height: 0,
                                pixels: Vec::new(),
                            })
                        });
                        doc.pictures[doc_idx].1 = Rc::clone(empty);
                        detached.push((doc_idx, node));
                    }
                }
            }

            canvases.run_queue(fonts, &doc.dom, queue);

            // Sync ONLY the changed `canvas:<node>` entries from `fonts.images` into
            // `doc.pictures`, leaving all unrelated page images completely untouched.
            for &node in &canvases.drew {
                if !changed.contains(&node) {
                    changed.push(node);
                }
                let key = CanvasKey::new(node);
                let key_str = key.as_str();
                if let Some((_, image)) = fonts.images.iter().find(|(name, _)| name == key_str) {
                    if let Some(&(doc_idx, _)) = detached.iter().find(|&&(_, n)| n == node) {
                        doc.pictures[doc_idx].1 = Rc::clone(image);
                    } else {
                        sync_canvas_slot(&mut doc.pictures, node, image);
                    }
                }
            }
            for (doc_idx, node) in detached {
                if !canvases.drew.contains(&node) {
                    let key = CanvasKey::new(node);
                    let key_str = key.as_str();
                    if let Some((_, image)) = fonts.images.iter().find(|(name, _)| name == key_str)
                    {
                        doc.pictures[doc_idx].1 = Rc::clone(image);
                    }
                }
            }
        } else {
            canvases.drew.clear();
        }
        changed
    }
}

impl Canvases {
    fn pixel_request(
        &mut self,
        fonts: &mut Fonts,
        node: usize,
        (width, height): (u32, u32),
        args: &[&[u8]],
    ) -> Option<Vec<u8>> {
        if width > MAX_SIDE || height > MAX_SIDE || width.checked_mul(height)? > MAX_PIXELS {
            return None;
        }
        let index = self.surface_index(node, width.max(1), height.max(1));
        let surface = &mut self.surfaces[index].1;
        let int = |i: usize| core::str::from_utf8(args.get(i)?).ok()?.parse::<i64>().ok();
        match *args.first()? {
            b"put" => {
                let x = usize::try_from(int(1)?).ok()?;
                let y = usize::try_from(int(2)?).ok()?;
                let w = usize::try_from(int(3)?).ok()?;
                let h = usize::try_from(int(4)?).ok()?;
                let stride = usize::try_from(int(5)?).ok()?.checked_mul(4)?;
                let bytes = args.get(6)?;
                let row = w.checked_mul(4)?;
                if h == 0
                    || w == 0
                    || stride < row
                    || x.checked_add(w)? > width as usize
                    || y.checked_add(h)? > height as usize
                    || (h - 1).checked_mul(stride)?.checked_add(row)? > bytes.len()
                {
                    return None;
                }
                for j in 0..h {
                    let start = (y + j) * width as usize + x;
                    for (dst, rgba) in surface.pixels[start..start + w]
                        .iter_mut()
                        .zip(bytes[j * stride..j * stride + row].chunks_exact(4))
                    {
                        let a = rgba[3];
                        *dst = u32::from(a) << 24
                            | u32::from(premul_channel(rgba[0], a)) << 16
                            | u32::from(premul_channel(rgba[1], a)) << 8
                            | u32::from(premul_channel(rgba[2], a));
                    }
                }
                surface.touch(x as u32, y as u32, (x + w) as u32, (y + h) as u32);
            }
            b"snapshot" if !surface.origin_clean => return Some(b"denied".to_vec()),
            b"snapshot" => {}
            b"get" if !surface.origin_clean => return Some(Vec::new()),
            b"get" => {
                let (x, y) = (int(1)?, int(2)?);
                let w = usize::try_from(int(3)?).ok()?;
                let h = usize::try_from(int(4)?).ok()?;
                let count = w.checked_mul(h)?;
                if w == 0 || h == 0 || count > MAX_PIXELS as usize {
                    return None;
                }
                let mut out = vec![0; count * 4];
                for j in 0..h {
                    let sy = y.checked_add(j as i64)?;
                    if !(0..i64::from(height)).contains(&sy) {
                        continue;
                    }
                    for i in 0..w {
                        let sx = x.checked_add(i as i64)?;
                        if !(0..i64::from(width)).contains(&sx) {
                            continue;
                        }
                        let pixel = Surface::straight(
                            surface.pixels[sy as usize * width as usize + sx as usize],
                        );
                        let [a, r, g, b] = pixel.to_be_bytes();
                        let at = (j * w + i) * 4;
                        out[at..at + 4].copy_from_slice(&[r, g, b, a]);
                    }
                }
                return Some(out);
            }
            _ => return None,
        }
        self.publish(fonts, node);
        Some(Vec::new())
    }
}
