// SPDX-License-Identifier: GPL-3.0-only
//! Sexport on a SexOS window. `run +net sexport` (the Super panel starts it with the
//! network).
//!
//! Sexport itself lives in its own repository (github.com/xirtus/sexport): the
//! portable core, the Weft window and the driver that moves downloads, mods, saves
//! and play time along. This file is the SexOS platform under it: Files for
//! `/data/sexport`, the network, Loom's Open and Save boxes, Shell for starting games,
//! and the window's event loop.
//!
//! Serial record: `[sexport.ready] target= task= games=`, `[sexport.page] page=`,
//! `[sexport.graft] id= step= words=`, `[sexport.play] id= ok=`, `[sexport.played]
//! id= ms=`, `[sexport.backup] id= files=`, `[sexport.restore] id= files=`,
//! `[sexport.mod] game= key= files=`, `[sexport.mod.pruned] game= key=`, `[sexport.closed]`.
#![cfg_attr(feature = "sexos", no_std)]
#![cfg_attr(feature = "sexos", no_main)]

mod dxvk;
mod fpkit;

#[cfg(feature = "sexos")]
mod program {
    extern crate alloc;
    use alloc::collections::VecDeque;
    use alloc::string::String;
    use alloc::vec::Vec;

    use sex_app::files::{self, direct, Pick};
    use sex_app::{keychain, launch, net, Window};
    use sexport_ui::net as sx_net;
    use sexport_ui::disk::{Disk, Item};
    use sexport_ui::driver::{Driver, GameEvent, NetEvent, Platform};
    use sexport_ui::library::{self, Game};
    use weft::sexos::App;
    use weft::{Response, Strings, Theme};

    #[panic_handler]
    fn panic(info: &core::panic::PanicInfo) -> ! {
        sex_pdx::serial_record!("[sexport.fatal] {}", info);
        sex_pdx::task_finish(1);
    }

    /// A path in Sexport's own folder as the keychain takes it (inside that folder).
    fn own(path: &str) -> Result<&str, String> {
        path.strip_prefix(library::ROOT).filter(|r| r.starts_with('/')).ok_or_else(|| alloc::format!("{path} is outside Sexport's folder"))
    }

    fn key_words(e: keychain::Error) -> String { alloc::format!("Leeloo Multipass's keychain: {}", keychain::message(e)) }

    fn words(e: files::Error) -> String { String::from_utf8_lossy(files::message(e)).into_owned() }

    /// The path Files reads as `path`. Files takes a plain path as one inside the
    /// program's own folder (`/data/sexport`), so `/data/sexport/games/x` goes as
    /// `/games/x`, and the folders above it (`/data`, made by `mkdirs`) as that folder
    /// itself. Anything else goes as a grant (`@/…`), which Files refuses unless the
    /// person gave it.
    fn at(path: &str) -> Vec<u8> {
        let root = library::ROOT;
        if let Some(rest) = path.strip_prefix(root) {
            if rest.is_empty() { return b"/".to_vec(); }
            if rest.starts_with('/') { return rest.as_bytes().to_vec(); }
        }
        if root.starts_with(path) && root.as_bytes().get(path.len()) == Some(&b'/') { return b"/".to_vec(); }
        granted(path)
    }

    /// `path` spelled whole, as Files' program launcher takes it: a program's own folder
    /// under `/data`, written `@/data/NAME/…`, is always its own.
    fn granted(path: &str) -> Vec<u8> {
        let mut out = Vec::with_capacity(path.len() + 1);
        out.push(b'@');
        out.extend_from_slice(path.as_bytes());
        out
    }

    /// Sexport's own folder, through Files.
    struct Files;
    impl Disk for Files {
        fn read_at(&mut self, path: &str, offset: u64, out: &mut [u8]) -> Result<usize, String> { direct::read_at(&at(path), offset, out).map_err(words) }
        fn write_at(&mut self, path: &str, offset: u64, data: &[u8]) -> Result<(), String> {
            let path = at(path);
            let mut done = 0;
            while done < data.len() {
                let n = direct::write_at(&path, offset + done as u64, &data[done..]).map_err(words)?;
                if n == 0 { return Err("The disk is full".into()); }
                done += n;
            }
            Ok(())
        }
        fn create(&mut self, path: &str) -> Result<(), String> {
            match direct::create(&at(path)) { Ok(()) => Ok(()), Err(sex_pdx::fs::EXISTS) => direct::truncate(&at(path), 0).map_err(words), Err(e) => Err(words(e)) }
        }
        fn mkdir(&mut self, path: &str) -> Result<(), String> {
            match direct::mkdir(&at(path)) { Ok(()) | Err(sex_pdx::fs::EXISTS) => Ok(()), Err(e) => Err(words(e)) }
        }
        fn remove(&mut self, path: &str) -> Result<(), String> { direct::remove(&at(path)).map_err(words) }
        fn rename(&mut self, from: &str, to: &str) -> Result<(), String> { direct::rename(&at(from), &at(to)).map_err(words) }
        fn list(&mut self, dir: &str) -> Result<Vec<Item>, String> {
            Ok(direct::list(&at(dir)).map_err(words)?.into_iter().map(|e| Item { name: String::from_utf8_lossy(&e.name).into_owned(), dir: e.dir, size: e.size }).collect())
        }
        fn size(&mut self, path: &str) -> Option<u64> { direct::stat(&at(path)).ok().map(|s| if s.dir { 0 } else { s.size }) }
    }

    /// The SexOS side that lasts between turns: the exchange in flight and the game
    /// started last.
    #[derive(Default)]
    struct State {
        ex: Option<net::Exchange>,
        events: VecDeque<NetEvent>,
        head_sent: bool,
        whole: bool,
        cookie: u32,
        playing: Option<u32>,
        fp_registry: crate::fpkit::ForeplayRegistry,
    }

    /// The platform for one turn: the window (for the network and Loom) and the state.
    struct Sys<'a> { window: &'a mut Window, st: &'a mut State, files: Files }

    fn civil() -> u64 { sex_pdx::civil_time_ms().unwrap_or(0) }

    fn net_words(e: net::Error) -> String { String::from_utf8_lossy(net::message(e)).into_owned() }

    impl Sys<'_> {
        fn pick(&mut self, mode: Pick, hint: &str) -> Option<Vec<u8>> {
            let mut out = [0u8; sex_pdx::fs::PATH_BYTES];
            files::pick(self.window, mode, hint.as_bytes(), &mut out).ok().map(|p| p.to_vec())
        }
    }

    impl Platform for Sys<'_> {
        fn disk(&mut self) -> &mut dyn Disk { &mut self.files }
        fn ticks_ms(&self) -> u64 { sex_pdx::get_ticks() }
        fn civil_ms(&self) -> u64 { civil() }
        fn log(&mut self, line: &str) { sex_pdx::serial_record!("{}", line); }

        fn net_start(&mut self, r: &sx_net::Request) -> Result<(), String> {
            let mut url = r.url.clone();
            let mut auth = String::new();
            let mut headers: Vec<(&str, &str)> = Vec::new();
            if r.api && url.starts_with("https://api.github.com/") {
                headers.push(("Accept", "application/vnd.github+json"));
                headers.push(("X-GitHub-Api-Version", "2022-11-28"));
            }
            if !r.body.is_empty() || r.method == sx_net::Method::Put { headers.push(("Content-Type", r.kind)); }
            // Keys stay in Leeloo Multipass's keychain: the request names the entry and
            // the network service fills the value in; Sexport never holds it.
            if let Some(s) = &r.secret {
                match s.form {
                    sx_net::Form::Plain => auth = alloc::format!("{{{{secret {}}}}}", s.item),
                    sx_net::Form::Bearer => auth = alloc::format!("Bearer {{{{secret {}}}}}", s.item),
                    sx_net::Form::Basic => auth = alloc::format!("Basic {{{{secret {} base64}}}}", s.item),
                    // The request line carries the space as %20, which the keychain reads too.
                    sx_net::Form::Query => url.push_str(&alloc::format!("{}{}={{{{secret%20{}}}}}", if url.contains('?') { '&' } else { '?' }, s.header, s.item)),
                }
            }
            if let Some(s) = r.secret.as_ref().filter(|s| s.form != sx_net::Form::Query) { headers.push((s.header, &auth)); }
            let req = sex_fetch::Request { method: r.method.word(), url: &url, headers: &headers, body: &r.body, trusted_origin: false, referrer: None };
            let ex = match &r.secret {
                Some(s) => net::Exchange::start_secret(self.window, &req, None, r.max, &s.item).map_err(|e| match e {
                    net::Error::Keychain => alloc::format!("Leeloo Multipass's keychain has no {} key for Sexport: add it in Settings, Keychain", s.item),
                    e => net_words(e),
                })?,
                None => net::Exchange::start(self.window, &req, None, r.max).map_err(net_words)?,
            };
            let fp_registry = core::mem::take(&mut self.st.fp_registry);
            *self.st = State { ex: Some(ex), events: VecDeque::new(), head_sent: false, whole: false, cookie: self.st.cookie, playing: self.st.playing, fp_registry };
            Ok(())
        }

        fn net_poll(&mut self) -> NetEvent {
            if let Some(e) = self.st.events.pop_front() { return e; }
            let Some(ex) = self.st.ex.as_mut() else { return NetEvent::Pending };
            let done = match ex.poll(self.window) { Ok(d) => d, Err(e) => { self.st.ex = None; return NetEvent::Failed(net_words(e)); } };
            if !self.st.head_sent {
                if let Some(h) = ex.head() {
                    self.st.head_sent = true;
                    let location = if h.is_redirect() { Some(h.get("location").unwrap_or("").into()) } else { None };
                    let length = h.get("content-length").and_then(|v| v.trim().parse::<u64>().ok());
                    self.st.events.push_back(NetEvent::Head { status: h.status, location, length });
                }
            }
            if self.st.head_sent && !self.st.whole {
                let mut got = Vec::new();
                match ex.stream(&mut got) {
                    Some(_) => if !got.is_empty() { self.st.events.push_back(NetEvent::Bytes(got)); },
                    None => self.st.whole = true,
                }
            }
            if done {
                let Some(ex) = self.st.ex.take() else { return NetEvent::Pending };
                let streamed = self.st.head_sent && !self.st.whole;
                match ex.finish() {
                    Ok(r) => {
                        if !self.st.head_sent {
                            let location = if r.head.is_redirect() { Some(r.head.get("location").unwrap_or("").into()) } else { None };
                            self.st.events.push_back(NetEvent::Head { status: r.head.status, location, length: Some(r.body.len() as u64) });
                        }
                        if !streamed && !r.body.is_empty() { self.st.events.push_back(NetEvent::Bytes(r.body)); }
                        self.st.events.push_back(NetEvent::End);
                    }
                    Err(e) => self.st.events.push_back(NetEvent::Failed(net_words(e))),
                }
            }
            self.st.events.pop_front().unwrap_or(NetEvent::Pending)
        }

        fn net_cancel(&mut self) {
            if let Some(mut ex) = self.st.ex.take() { ex.cancel(self.window); }
            self.st.events.clear();
        }

        fn net_quiet(&self) -> bool { self.st.ex.as_ref().is_some_and(|ex| ex.idle() > 2) }

        fn launch(&mut self, g: &Game, path: &str) -> Result<(), String> {
            self.st.cookie = self.st.cookie.wrapping_add(1).max(1);
            let cookie = self.st.cookie;
            let (is_fp, exec_path, args) =
                crate::fpkit::resolve_launch_target(&mut self.files, &self.st.fp_registry, g, path)
                    .map_err(String::from)?;
            sex_pdx::serial_record!(
                "[sexport.launch] id={} foreplay={} fs={} args_len={}",
                g.id,
                is_fp as u8,
                g.prefs.fullscreen as u8,
                args.len()
            );
            let r = if is_fp { if exec_path.starts_with('/') {
                direct::prepare(&granted(&exec_path), args.as_bytes())
                    .map_err(launch::Error::Files)
                    .and_then(|t| launch::start_ticket(t, false, false, cookie))
            } else {
                launch::run(exec_path.as_bytes(), args.as_bytes(), false, cookie)
            }
            } else {
            let spec = crate::dxvk::prepare_launch(&mut self.files, g, path)?;
            sex_pdx::serial_record!(
                "[sexport.launch.profile] id={} profile={} target={} dlls={}",
                g.id,
                spec.profile.as_str(),
                spec.target_binary,
                spec.staged_dlls.len()
            );
            // Games ask Shell for their whole screen, no title bar, themselves (SDL's
            // full screen); Sexport starts them as ordinary programs.
            match spec.profile {
                crate::dxvk::LaunchProfile::CrossdressDxvk
                | crate::dxvk::LaunchProfile::CrossdressVkd3d => launch::run(
                    spec.target_binary.as_bytes(),
                    spec.args_line.as_bytes(),
                    false,
                    cookie,
                ),
                crate::dxvk::LaunchProfile::NativeSexOs
                | crate::dxvk::LaunchProfile::NativeVulkan => {
                    if g.is_system() {
                        launch::run(
                            spec.target_binary.as_bytes(),
                            spec.args_line.as_bytes(),
                            false,
                            cookie,
                        )
                    } else {
                        direct::prepare(&granted(path), spec.args_line.as_bytes())
                            .map_err(launch::Error::Files)
                            .and_then(|t| launch::start_ticket(t, false, false, cookie))
                    }
                }
            }
            };
            match r { Ok(()) => { self.st.playing = Some(cookie); Ok(()) } Err(e) => Err(alloc::format!("{e:?}")) }
        }

        fn game_event(&mut self) -> Option<GameEvent> {
            let cookie = self.st.playing?;
            match launch::poll(cookie)? {
                launch::Event::Started { .. } => Some(GameEvent::Started),
                launch::Event::Refused { code, .. } => { self.st.playing = None; Some(GameEvent::Refused(alloc::format!("{code}"))) }
                launch::Event::Done { .. } => { self.st.playing = None; Some(GameEvent::Ended) }
            }
        }

        fn import(&mut self, to: &str, max: u64) -> Result<bool, String> {
            let Some(from) = self.pick(Pick::Open, "") else { return Ok(false) };
            let size = files::size(self.window, &from).map_err(words)?;
            if size > max { return Err("That file is too large".into()); }
            Files.create(to)?;
            let mut buf = alloc::vec![0u8; 256 * 1024];
            let mut at = 0u64;
            while at < size {
                let n = files::read_at(self.window, &from, at, &mut buf).map_err(words)?;
                if n == 0 { break; }
                Files.write_at(to, at, &buf[..n])?;
                at += n as u64;
            }
            Ok(true)
        }

        fn export(&mut self, from: &str, name: &str) -> Result<bool, String> {
            let Some(to) = self.pick(Pick::Save, name) else { return Ok(false) };
            let data = sexport_ui::disk::read_all(&mut Files, from, 1 << 30)?;
            files::write(self.window, &to, &data).map_err(words)?;
            Ok(true)
        }

        fn show_folder(&mut self, path: &str) -> bool { launch::run(b"loom", alloc::format!("@{path}").as_bytes(), false, 0).is_ok() }

        fn decode_image(&mut self, bytes: &[u8]) -> Option<(usize, usize, Vec<u32>)> {
            sex_image::decode(bytes, &sex_image::Limits::PHOTO).ok().map(|img| (img.width, img.height, img.pixels))
        }

        fn seal(&mut self, from: &str, to: &str) -> Result<(), String> {
            keychain::seal(own(from)?, own(to)?, |_, _| {}).map(|_| ()).map_err(key_words)
        }

        fn open(&mut self, from: &str, to: &str) -> Result<(), String> {
            keychain::open(own(from)?, own(to)?, |_, _| {}).map(|_| ()).map_err(key_words)
        }

        fn fullscreen(&mut self, on: bool) {
            let sent = self.window.set_fullscreen(on);
            sex_pdx::serial_record!(
                "[sexport.fullscreen] on={} sent={} active={}",
                on as u8,
                sent as u8,
                self.window.fullscreen() as u8
            );
        }
    }

    fn try_launch_from_args(sys: &mut Sys<'_>, dr: &mut Driver) {
        let mut arg_buf = [0u8; 256];
        let raw_args = files::args(sys.window, &mut arg_buf);
        let Ok(cmdline) = core::str::from_utf8(raw_args) else { return };
        let Some(rest) = cmdline.trim().strip_prefix("run ") else { return };
        let id = rest.trim();
        if !sex_pdx::sexport_titles::valid_game_id(id) {
            sex_pdx::serial_record!("[sexport.launcher.run] id=? ok=0 reason=invalid_id");
            return;
        }
        // Check confined manifest under /games/<id> or /store/games/<id> first.
        let mut chosen: Option<sex_pdx::sexport_titles::SexportTitle> = None;
        let mut raw = [0u8; 1024];
        for root in ["/games", "/store/games"] {
            for manifest in ["title.toml", "manifest.toml"] {
                let path = alloc::format!("{root}/{id}/{manifest}");
                if let Ok(read_n) = direct::read_at(&granted(&path), 0, &mut raw) {
                    if let Some(entry) = sex_pdx::sexport_titles::parse_title_manifest(&raw[..read_n], id) {
                        if entry.is_valid() && entry.id_str() == id {
                            chosen = Some(entry);
                            break;
                        }
                    }
                }
            }
            if chosen.is_some() { break; }
        }
        if let Some(entry) = chosen {
            let exec = entry.exec_str();
            let game = dr
                .s
                .library
                .games
                .iter()
                .find(|g| g.id == id)
                .cloned()
                .unwrap_or_else(|| Game {
                    id: String::from(entry.id_str()),
                    title: String::from(entry.title_str()),
                    repo: String::new(),
                    system: String::new(),
                    version: String::from("1.0"),
                    asset: String::new(),
                    runs: if exec.ends_with(".exe") { library::Runs::Crossdress } else { library::Runs::Here },
                    program: String::from(exec),
                    saves: String::new(),
                    sha256: String::new(),
                    checked: library::Checked::Unchecked,
                    size: 0,
                    added_ms: 0,
                    played_ms: 0,
                    last_played_ms: 0,
                    favourite: false,
                    prefs: library::Prefs {
                        fullscreen: true,
                        args: String::new(),
                        collections: Vec::new(),
                    },
                });
            let res = sys.launch(&game, exec);
            sex_pdx::serial_record!(
                "[sexport.launcher.run] id={} exec={} profile={} ok={}",
                id,
                exec,
                entry.controller_profile_str(),
                res.is_ok() as u8
            );
        } else if let Some(game) = dr.s.library.games.iter().find(|g| g.id == id).cloned() {
            let path = alloc::format!("{}/games/{}/{}", library::ROOT, game.id, game.program);
            let res = sys.launch(&game, &path);
            sex_pdx::serial_record!("[sexport.launcher.run] id={} exec={} ok={}", id, path, res.is_ok() as u8);
        }
    }

    extern "C" fn main() -> ! {
        let mut app = App::open("Sexport", Theme::dark(), Strings::new("en"));
        let mut st = State::default();
        let mut dr = Driver::start(&mut app.ui, &mut Sys { window: &mut app.window, st: &mut st, files: Files });
        let fp_found = crate::fpkit::sync_foreplay_library(&mut Files, &mut dr.s.library, &mut st.fp_registry);
        if !fp_found.is_empty() {
            dr.s.refresh(&mut app.ui);
            sex_pdx::serial_record!("[sexport.fpkit] discovered={}", fp_found.len());
        }
        app.present();
        sex_pdx::serial_record!("[sexport.ready] target={} task={} games={}", app.window.target, app.window.task, dr.s.library.games.len());
        try_launch_from_args(&mut Sys { window: &mut app.window, st: &mut st, files: Files }, &mut dr);
        let mut size = app.window.size();
        let mut page = dr.s.page.clone();
        loop {
            let out = if dr.busy() { app.next_within(4) } else if dr.playing() { app.next_within(250) } else { app.next() };
            for r in out {
                let quit = r == Response::Close || dr.on(&mut app.ui, &mut Sys { window: &mut app.window, st: &mut st, files: Files }, &r);
                if quit { dr.close(&mut Sys { window: &mut app.window, st: &mut st, files: Files }); sex_pdx::task_finish(0); }
            }
            if app.window.size() != size { size = app.window.size(); dr.s.resized(&mut app.ui); }
            if dr.s.page != page { page = dr.s.page.clone(); sex_pdx::serial_record!("[sexport.page] page={:?}", page); }
            if dr.wants_unpack() {
                // Show "Unpacking…" before the work starts.
                dr.s.jobs_changed(&mut app.ui, false);
                app.present();
                dr.unpack(&mut app.ui, &mut Sys { window: &mut app.window, st: &mut st, files: Files });
            } else {
                dr.tick(&mut app.ui, &mut Sys { window: &mut app.window, st: &mut st, files: Files });
            }
        }
    }

    #[no_mangle]
    pub extern "C" fn _start() -> ! { sex_app::with_stack(1 << 20, main) }
}

/// On the host: check a release JSON reply, or inspect/smoke-test Foreplay (`fpkit`)
/// bundles through the exact same `fpkit` module Sexport uses on SexOS.
#[cfg(not(feature = "sexos"))]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(first) = args.first().map(String::as_str) {
        match first {
            "--fpkit-discover" => {
                let root = std::path::PathBuf::from(args.get(1).map(String::as_str).unwrap_or("."));
                let mut disk = HostDirDisk {
                    flat_bundle: root.join("Game.fpproject").is_file(),
                    root,
                };
                let mut lib = sexport_ui::library::Library::default();
                let mut reg = fpkit::ForeplayRegistry::default();
                let entries = fpkit::sync_foreplay_library(&mut disk, &mut lib, &mut reg);
                for e in &entries {
                    let g = lib.get(&e.id).expect("synced game");
                    let (_, exec_path, launch_args) =
                        fpkit::resolve_launch_target(&mut disk, &reg, g, &e.program)
                            .unwrap_or_else(|err| { eprintln!("resolve error: {err}"); std::process::exit(1); });
                    println!("bundle id={} title=\"{}\" level={} spawn={} exec={} args=\"{}\"", e.id, e.title, e.level, e.spawn, exec_path, launch_args);
                }
                return;
            }
            "--fpkit-manifest" => {
                let dir = args.get(1).map(String::as_str).unwrap_or(".");
                let text = std::fs::read_to_string(std::path::Path::new(dir).join("sexshop.manifest"))
                    .unwrap_or_else(|e| { eprintln!("manifest read error: {e}"); std::process::exit(1); });
                let m = sex_fpkit::manifest::SexshopManifest::parse(&text)
                    .unwrap_or_else(|e| { eprintln!("manifest error: {e}"); std::process::exit(1); });
                println!("{}", m.to_manifest_text());
                return;
            }
            "--fpkit-smoke" => {
                let dir = std::path::PathBuf::from(args.get(1).map(String::as_str).unwrap_or("."));
                let frames: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
                run_fpkit_smoke(&dir, frames);
                return;
            }
            _ => {}
        }
    }
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        if arg == "--dxvk-profile" {
            let bin = args.next().unwrap_or_else(|| String::from("game.exe"));
            let mut mem = sexport_ui::disk::MemDisk::new();
            let g = sexport_ui::library::Game {
                id: String::from("probe"),
                title: String::from("probe"),
                repo: String::new(),
                system: String::new(),
                version: String::from("1.0"),
                asset: String::new(),
                runs: if bin.ends_with(".exe") {
                    sexport_ui::library::Runs::Crossdress
                } else {
                    sexport_ui::library::Runs::Here
                },
                program: bin.clone(),
                saves: String::new(),
                sha256: String::new(),
                checked: sexport_ui::library::Checked::Unchecked,
                size: 0,
                added_ms: 0,
                played_ms: 0,
                last_played_ms: 0,
                favourite: false,
                prefs: sexport_ui::library::Prefs::default(),
            };
            if let Ok(spec) = dxvk::prepare_launch(&mut mem, &g, &bin) {
                println!(
                    "profile={} target={} icd={} cache={} args={} env={:?}",
                    spec.profile.as_str(),
                    spec.target_binary,
                    spec.icd_path,
                    spec.cache_dir,
                    spec.args_line,
                    spec.env
                );
            }
            continue;
        }
        let text = std::fs::read_to_string(&arg).unwrap_or_default();
        match sexport_ui::release::parse_release(&text) {
            Ok(r) => match sexport_ui::release::pick(&r) {
                Some((i, c)) => println!("{arg}: {} {} -> {} ({:?}, {:?}, digest {})", r.tag, r.assets.len(), r.assets[i].name, c.build, c.packing, r.assets[i].digest.is_some()),
                None => println!("{arg}: {} has no file for this machine", r.tag),
            },
            Err(e) => println!("{arg}: {e}"),
        }
    }
}

#[cfg(not(feature = "sexos"))]
struct HostDirDisk {
    root: std::path::PathBuf,
    flat_bundle: bool,
}

#[cfg(not(feature = "sexos"))]
impl HostDirDisk {
    fn flat_name(&self) -> String {
        self.root
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| sex_fpkit::manifest::validate_bundle_id(s).is_ok())
            .unwrap_or("bundle")
            .to_string()
    }

    fn map_path(&self, logical: &str) -> Option<std::path::PathBuf> {
        if self.flat_bundle {
            let prefix = format!("/data/sexport/games/{}/", self.flat_name());
            let rest = logical.strip_prefix(&prefix)?;
            if rest.split('/').any(|p| p == "..") {
                return None;
            }
            return Some(self.root.join(rest));
        }
        let rel = logical.trim_start_matches('/');
        if rel.split('/').any(|p| p == "..") {
            return None;
        }
        Some(if rel.is_empty() { self.root.clone() } else { self.root.join(rel) })
    }
}

#[cfg(not(feature = "sexos"))]
impl sexport_ui::disk::Disk for HostDirDisk {
    fn read_at(&mut self, path: &str, offset: u64, out: &mut [u8]) -> Result<usize, String> {
        let p = self.map_path(path).ok_or_else(|| "rejected path".to_string())?;
        let data = std::fs::read(p).map_err(|e| e.to_string())?;
        let start = offset as usize;
        if start >= data.len() {
            return Ok(0);
        }
        let n = out.len().min(data.len() - start);
        out[..n].copy_from_slice(&data[start..start + n]);
        Ok(n)
    }
    fn write_at(&mut self, _path: &str, _offset: u64, _data: &[u8]) -> Result<(), String> { Err("read-only".to_string()) }
    fn create(&mut self, _path: &str) -> Result<(), String> { Err("read-only".to_string()) }
    fn mkdir(&mut self, _path: &str) -> Result<(), String> { Err("read-only".to_string()) }
    fn remove(&mut self, _path: &str) -> Result<(), String> { Err("read-only".to_string()) }
    fn rename(&mut self, _from: &str, _to: &str) -> Result<(), String> { Err("read-only".to_string()) }
    fn list(&mut self, dir: &str) -> Result<Vec<sexport_ui::disk::Item>, String> {
        if self.flat_bundle {
            return if dir == "/data/sexport/games" {
                Ok(vec![sexport_ui::disk::Item {
                    name: self.flat_name(),
                    dir: true,
                    size: 0,
                }])
            } else {
                Err("missing dir".to_string())
            };
        }
        let p = self.map_path(dir).ok_or_else(|| "rejected path".to_string())?;
        let rd = std::fs::read_dir(p).map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        for ent in rd.flatten() {
            let meta = ent.metadata().ok();
            out.push(sexport_ui::disk::Item {
                name: ent.file_name().to_string_lossy().into_owned(),
                dir: meta.as_ref().map(|m| m.is_dir()).unwrap_or(false),
                size: meta.as_ref().map(|m| m.len()).unwrap_or(0),
            });
        }
        Ok(out)
    }
    fn size(&mut self, path: &str) -> Option<u64> {
        let p = self.map_path(path)?;
        std::fs::metadata(p).ok().map(|m| m.len())
    }
}

#[cfg(not(feature = "sexos"))]
fn run_fpkit_smoke(bundle_dir: &std::path::Path, frames: usize) {
    use sex_fpkit::audio::MemoryAudioSink;
    use sex_fpkit::display::{HostTarget, LaunchArgs, SoftwareScanoutSurface};
    use sex_fpkit::input::{GamepadButtonId, KeyCode, RumbleEffect};
    use sex_fpkit::manifest::{BundleMount, MemoryBundleMount};
    use sex_fpkit::runtime::{FernbankVerifyScene, FpkitSession, PlatformBackend, PlatformInputEvent};
    use std::collections::VecDeque;

    struct SmokeBackend {
        surface: SoftwareScanoutSurface,
        audio: MemoryAudioSink,
        mount: MemoryBundleMount,
        events: VecDeque<PlatformInputEvent>,
        clock_us: u64,
    }
    impl PlatformBackend for SmokeBackend {
        type Surface = SoftwareScanoutSurface;
        type Audio = MemoryAudioSink;
        type Mount = MemoryBundleMount;
        fn host_target(&self) -> HostTarget { HostTarget::SexOsSilkUserspace }
        fn cpu_cores(&self) -> usize { 4 }
        fn surface(&mut self) -> &mut Self::Surface { &mut self.surface }
        fn audio(&mut self) -> &mut Self::Audio { &mut self.audio }
        fn mount(&mut self) -> &mut Self::Mount { &mut self.mount }
        fn poll_event(&mut self) -> Option<PlatformInputEvent> { self.events.pop_front() }
        fn submit_rumble(&mut self, _effect: RumbleEffect) {}
        fn now_us(&self) -> u64 { self.clock_us }
        fn log(&mut self, line: &str) { println!("{line}"); }
    }

    let mut mount = MemoryBundleMount::new(&bundle_dir.to_string_lossy());
    for name in ["Game.fpproject", "island_config.json", "controls.cfg", "sexshop.manifest"] {
        let path = bundle_dir.join(name);
        if let Ok(bytes) = std::fs::read(&path) {
            mount.insert(name, bytes).unwrap_or_else(|e| { eprintln!("insert {name}: {e}"); std::process::exit(1); });
        }
    }
    let _ = mount.load_descriptor("fernbank").unwrap_or_else(|e| { eprintln!("bundle error: {e}"); std::process::exit(1); });
    let mut session = FpkitSession::boot(
        SmokeBackend {
            surface: SoftwareScanoutSurface::new(320, 180, 60),
            audio: MemoryAudioSink::new(24_000),
            mount,
            events: VecDeque::new(),
            clock_us: 1_000_000,
        },
        "fernbank",
        &LaunchArgs::parse(["--play", "--fullscreen", "--width", "320", "--height", "180"]).unwrap(),
        48_000,
    )
    .unwrap_or_else(|e| { eprintln!("boot error: {e}"); std::process::exit(1); });

    let mut scene = FernbankVerifyScene::from_island(session.descriptor.island.as_ref());
    for f in 0..frames.max(1) {
        session.backend.clock_us += 16_667;
        if f == 0 {
            session.backend.events.push_back(PlatformInputEvent::Key {
                key: KeyCode::KeyW, pressed: true, ctrl: false, shift: false, alt: false,
            });
            let _ = fpkit::route_gamepad_button(GamepadButtonId::Start, false, true);
        }
        if f == 1 {
            session.backend.events.push_back(PlatformInputEvent::GamepadButton {
                pad: 0, button: GamepadButtonId::South, pressed: true, strength: 1.0,
            });
        }
        let _ = session.tick(|surf, inp, dt, rate, audio_out| {
            scene.step_and_render(surf, inp, dt);
            if let Some(out) = audio_out { scene.synthesize_ambient_audio(rate, dt, out); }
        });
        let _ = session.backend.audio.drain_frames(256);
    }
    let receipt = session.shutdown();
    if !receipt.clean_shutdown || receipt.audio_stats.nonsilent_frames == 0 {
        std::process::exit(1);
    }
}
