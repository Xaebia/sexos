// SPDX-License-Identifier: GPL-3.0-only
//! DXVK / vkd3d-proton / Vulkan ICD staging & game launch profiles for Sexport.
//!
//! Prepares `/data/sexport/runtime/` (SexOS NVK Vulkan 1.3 ICD JSON, `dxvk.conf`,
//! shader state cache directories, and DXVK/vkd3d-proton/winevulkan DLL staging)
//! and produces the exact launch target + arguments for native SexOS, native
//! Vulkan (`SDL2` + `libvulkan_sexos`), and Windows Crossdress (`dxgi`, `d3d9`,
//! `d3d11`, `d3d12`) titles.

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use sexport_ui::disk::{self, Disk};
use sexport_ui::library::{self, Game, Runs};

pub const RUNTIME_ROOT: &str = "/data/sexport/runtime";
pub const ICD_JSON_PATH: &str = "/data/sexport/runtime/vulkan/icd.d/sexos_nvk_icd.json";
pub const DXVK_CONF_PATH: &str = "/data/sexport/runtime/dxvk/dxvk.conf";
pub const DXVK_DLL_SRC_DIR: &str = "/data/sexport/runtime/dxvk/x64";
pub const VKD3D_DLL_SRC_DIR: &str = "/data/sexport/runtime/vkd3d/x64";

pub const DXVK_DLLS: &[&str] = &["dxgi.dll", "d3d9.dll", "d3d10core.dll", "d3d11.dll"];
pub const VKD3D_DLLS: &[&str] = &["d3d12.dll", "d3d12core.dll"];
pub const VULKAN_BRIDGE_DLLS: &[&str] = &["vulkan-1.dll", "winevulkan.dll"];

// SexOS statically links Mesa NVK (`ports/mesa` ships `libvulkan_sexos.a`, not a `.so`);
// `SDL_Vulkan_LoadLibrary` and Crossdress `winevulkan.dll` resolve Vulkan in-process.
pub const SEXOS_NVK_ICD_JSON: &str = concat!(
    "{\n",
    "  \"file_format_version\": \"1.0.0\",\n",
    "  \"ICD\": {\n",
    "    \"library_path\": \"libvulkan_sexos.a\",\n",
    "    \"api_version\": \"1.3.290\"\n",
    "  }\n",
    "}\n",
);

// Valid DXVK `dxvk.conf` options (`dxvk.presentMode` is not a DXVK option; present mode
// is negotiated by the swapchain and `dxgi.syncInterval`: `0` disables forced VSync wait,
// `1` forces FIFO, `-1` leaves sync interval application-controlled).
pub const DEFAULT_DXVK_CONF: &str = concat!(
    "# SexOS Sexport default DXVK profile\n",
    "dxgi.enableHDR = Auto\n",
    "dxgi.tearFree = Auto\n",
    "dxgi.syncInterval = 0\n",
    "dxvk.enableAsync = True\n",
    "dxvk.numCompilerThreads = 0\n",
    "d3d9.shaderModel = 3\n",
    "d3d11.maxFeatureLevel = 12_1\n",
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchProfile {
    NativeSexOs,
    NativeVulkan,
    CrossdressDxvk,
    CrossdressVkd3d,
}

impl LaunchProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NativeSexOs => "native-sexos",
            Self::NativeVulkan => "native-vulkan",
            Self::CrossdressDxvk => "crossdress-dxvk",
            Self::CrossdressVkd3d => "crossdress-vkd3d",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchSpec {
    pub profile: LaunchProfile,
    pub target_binary: String,
    pub args_line: String,
    pub icd_path: String,
    pub cache_dir: String,
    pub staged_dlls: Vec<String>,
    pub env: Vec<(String, String)>,
}

fn contains_ci(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return false;
    }
    h.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

/// Classifies a game launch profile from `Game` metadata, executable path, and prefix files.
pub fn classify_profile(d: &mut dyn Disk, g: &Game, binary_path: &str) -> LaunchProfile {
    let is_exe = binary_path
        .rsplit('.')
        .next()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"));
    if g.runs == Runs::Crossdress || is_exe {
        let wants_dx12 = contains_ci(&g.prefs.args, "dx12")
            || contains_ci(&g.prefs.args, "d3d12")
            || contains_ci(&g.prefs.args, "vkd3d")
            || g.prefs
                .collections
                .iter()
                .any(|c| contains_ci(c, "dx12") || contains_ci(c, "vkd3d"));
        let game_dir = disk::parent(binary_path);
        let has_local_d3d12 = !game_dir.is_empty()
            && (d.size(&disk::join(game_dir, "d3d12.dll")).is_some()
                || d.size(&disk::join(game_dir, "d3d12core.dll")).is_some());
        if wants_dx12 || has_local_d3d12 {
            LaunchProfile::CrossdressVkd3d
        } else {
            LaunchProfile::CrossdressDxvk
        }
    } else if g.is_system()
        && !contains_ci(&g.prefs.args, "vulkan")
        && !g.prefs.collections.iter().any(|c| contains_ci(c, "vulkan"))
    {
        LaunchProfile::NativeSexOs
    } else {
        LaunchProfile::NativeVulkan
    }
}

fn copy_if_present(d: &mut dyn Disk, src: &str, dst: &str) -> Result<bool, String> {
    if d.size(src).is_none() {
        return Ok(false);
    }
    let bytes = disk::read_all(d, src, 64 << 20)?;
    disk::write_all(d, dst, &bytes)?;
    Ok(true)
}

/// Ensures global Vulkan ICD JSON, `dxvk.conf`, shader caches, and prefix DLL overrides exist.
pub fn prepare_launch(
    d: &mut dyn Disk,
    g: &Game,
    binary_path: &str,
) -> Result<LaunchSpec, String> {
    let profile = classify_profile(d, g, binary_path);
    disk::mkdirs(d, "/data/sexport/runtime/vulkan/icd.d")?;
    disk::mkdirs(d, "/data/sexport/runtime/dxvk")?;
    disk::mkdirs(d, "/data/sexport/runtime/profiles")?;

    if d.size(ICD_JSON_PATH).is_none() {
        disk::write_all(d, ICD_JSON_PATH, SEXOS_NVK_ICD_JSON.as_bytes())?;
    }
    if d.size(DXVK_CONF_PATH).is_none() {
        disk::write_all(d, DXVK_CONF_PATH, DEFAULT_DXVK_CONF.as_bytes())?;
    }

    let safe_id = if g.id.is_empty() { "default" } else { g.id.as_str() };
    let cache_dir = format!("{RUNTIME_ROOT}/cache/{safe_id}");
    let dxvk_cache = format!("{cache_dir}/dxvk");
    let vkd3d_cache = format!("{cache_dir}/vkd3d");
    let mut staged_dlls = Vec::new();
    let mut env = vec_env(ICD_JSON_PATH);

    match profile {
        LaunchProfile::NativeSexOs => {}
        LaunchProfile::NativeVulkan => {
            disk::mkdirs(d, &cache_dir)?;
            env.push((String::from("SDL_VIDEODRIVER"), String::from("sexos")));
            env.push((String::from("MESA_SHADER_CACHE_DIR"), cache_dir.clone()));
        }
        LaunchProfile::CrossdressDxvk | LaunchProfile::CrossdressVkd3d => {
            disk::mkdirs(d, &dxvk_cache)?;
            let prefix_sys32 = format!("{}/games/{safe_id}/prefix/drive_c/windows/system32", library::ROOT);
            disk::mkdirs(d, &prefix_sys32)?;
            for &dll in DXVK_DLLS {
                let src = disk::join(DXVK_DLL_SRC_DIR, dll);
                let dst = disk::join(&prefix_sys32, dll);
                if copy_if_present(d, &src, &dst)? {
                    staged_dlls.push(String::from(dll));
                }
            }
            for &dll in VULKAN_BRIDGE_DLLS {
                let src = disk::join(DXVK_DLL_SRC_DIR, dll);
                let dst = disk::join(&prefix_sys32, dll);
                if copy_if_present(d, &src, &dst)? {
                    staged_dlls.push(String::from(dll));
                }
            }
            let overrides = if profile == LaunchProfile::CrossdressVkd3d {
                disk::mkdirs(d, &vkd3d_cache)?;
                for &dll in VKD3D_DLLS {
                    let src = disk::join(VKD3D_DLL_SRC_DIR, dll);
                    let dst = disk::join(&prefix_sys32, dll);
                    if copy_if_present(d, &src, &dst)? {
                        staged_dlls.push(String::from(dll));
                    }
                }
                env.push((String::from("VKD3D_SHADER_CACHE_PATH"), vkd3d_cache.clone()));
                env.push((String::from("VKD3D_CONFIG"), String::from("dxr11,pipeline_library_app_cache")));
                "dxgi,d3d9,d3d10core,d3d11,d3d12,d3d12core,winevulkan=n"
            } else {
                "dxgi,d3d9,d3d10core,d3d11,winevulkan=n"
            };
            env.push((String::from("WINEDLLOVERRIDES"), String::from(overrides)));
            env.push((String::from("DXVK_CONFIG_FILE"), String::from(DXVK_CONF_PATH)));
            env.push((String::from("DXVK_STATE_CACHE_PATH"), dxvk_cache.clone()));
        }
    }

    let profile_manifest = format!(
        "id = \"{safe_id}\"\nprofile = \"{}\"\nbinary = \"{binary_path}\"\nicd = \"{ICD_JSON_PATH}\"\ncache = \"{cache_dir}\"\nfullscreen = {}\n",
        profile.as_str(),
        g.prefs.fullscreen
    );
    disk::write_all(
        d,
        &format!("{RUNTIME_ROOT}/profiles/{safe_id}.toml"),
        profile_manifest.as_bytes(),
    )?;

    let (target_binary, args_line) = build_launch_command(profile, g, binary_path, &cache_dir, &env);
    Ok(LaunchSpec {
        profile,
        target_binary,
        args_line,
        icd_path: String::from(ICD_JSON_PATH),
        cache_dir,
        staged_dlls,
        env,
    })
}

fn vec_env(icd: &str) -> Vec<(String, String)> {
    alloc::vec![
        (String::from("VK_ICD_FILENAMES"), String::from(icd)),
        (String::from("VK_DRIVER_FILES"), String::from(icd)),
    ]
}

fn quote_arg_if_needed(s: &str) -> String {
    if s.contains(' ') {
        format!("\"{s}\"")
    } else {
        String::from(s)
    }
}

fn build_launch_command(
    profile: LaunchProfile,
    g: &Game,
    binary_path: &str,
    cache_dir: &str,
    env: &[(String, String)],
) -> (String, String) {
    let user_args = g.prefs.args.trim();
    match profile {
        LaunchProfile::NativeSexOs => (String::from(binary_path), String::from(user_args)),
        LaunchProfile::NativeVulkan => {
            let mut args = format!("--vk-icd={ICD_JSON_PATH} --shader-cache={cache_dir}");
            if g.prefs.fullscreen {
                args.push_str(" --fullscreen");
            }
            if !user_args.is_empty() {
                args.push(' ');
                args.push_str(user_args);
            }
            (String::from(binary_path), args)
        }
        LaunchProfile::CrossdressDxvk | LaunchProfile::CrossdressVkd3d => {
            let dxvk_mode = if profile == LaunchProfile::CrossdressVkd3d {
                "vkd3d"
            } else {
                "dxvk"
            };
            let mut args = format!(
                "--profile={dxvk_mode} --vk-icd={ICD_JSON_PATH} --dxvk-conf={DXVK_CONF_PATH} --cache-dir={cache_dir}"
            );
            for (k, v) in env {
                args.push_str(" --env=");
                args.push_str(&quote_arg_if_needed(&format!("{k}={v}")));
            }
            if g.prefs.fullscreen {
                args.push_str(" --fullscreen");
            }
            args.push(' ');
            args.push_str(&quote_arg_if_needed(binary_path));
            if !user_args.is_empty() {
                args.push(' ');
                args.push_str(user_args);
            }
            (String::from("crossdress"), args)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sexport_ui::disk::MemDisk;
    use sexport_ui::library::{Checked, Prefs};

    fn sample_game(id: &str, runs: Runs, system: &str, program: &str, args: &str) -> Game {
        Game {
            id: String::from(id),
            title: String::from(id),
            repo: String::new(),
            system: String::from(system),
            version: String::from("1.0"),
            asset: String::new(),
            runs,
            program: String::from(program),
            saves: String::new(),
            sha256: String::new(),
            checked: if system.is_empty() { Checked::Unchecked } else { Checked::System },
            size: 0,
            added_ms: 0,
            played_ms: 0,
            last_played_ms: 0,
            favourite: false,
            prefs: Prefs {
                fullscreen: true,
                args: String::from(args),
                collections: Vec::new(),
            },
        }
    }

    #[test]
    fn stages_icd_dxvk_conf_and_crossdress_dxvk_profile() {
        let mut d = MemDisk::new();
        disk::mkdirs(&mut d, DXVK_DLL_SRC_DIR).unwrap();
        for dll in DXVK_DLLS.iter().chain(VULKAN_BRIDGE_DLLS.iter()) {
            disk::write_all(&mut d, &disk::join(DXVK_DLL_SRC_DIR, dll), b"MZ_STUB").unwrap();
        }
        let g = sample_game("elden-dx11", Runs::Crossdress, "", "game.exe", "-novid");
        let spec = prepare_launch(&mut d, &g, "/data/sexport/games/elden-dx11/game.exe").unwrap();

        assert_eq!(spec.profile, LaunchProfile::CrossdressDxvk);
        assert_eq!(spec.target_binary, "crossdress");
        assert!(spec.args_line.contains("--profile=dxvk"));
        assert!(spec.args_line.contains("--env=WINEDLLOVERRIDES="));
        assert!(spec.args_line.contains("--env=VK_ICD_FILENAMES="));
        assert!(spec.args_line.contains("--env=DXVK_STATE_CACHE_PATH="));
        assert!(spec.args_line.contains("--fullscreen"));
        assert!(spec.args_line.contains("-novid"));
        assert!(spec.staged_dlls.iter().any(|n| n == "d3d11.dll"));
        assert!(spec.staged_dlls.iter().any(|n| n == "dxgi.dll"));
        assert!(spec.staged_dlls.iter().any(|n| n == "winevulkan.dll"));

        let icd = disk::read_all(&mut d, ICD_JSON_PATH, 4096).unwrap();
        assert!(core::str::from_utf8(&icd).unwrap().contains("libvulkan_sexos.a"));
        let conf = disk::read_all(&mut d, DXVK_CONF_PATH, 4096).unwrap();
        let conf_str = core::str::from_utf8(&conf).unwrap();
        assert!(conf_str.contains("dxvk.enableAsync = True"));
        assert!(conf_str.contains("dxgi.syncInterval = 0"));
        assert!(!conf_str.contains("dxvk.presentMode"));
        assert!(d
            .size("/data/sexport/games/elden-dx11/prefix/drive_c/windows/system32/d3d11.dll")
            .is_some());
    }

    #[test]
    fn detects_vkd3d_proton_and_native_vulkan_profiles() {
        let mut d = MemDisk::new();
        disk::mkdirs(&mut d, VKD3D_DLL_SRC_DIR).unwrap();
        disk::write_all(&mut d, &disk::join(VKD3D_DLL_SRC_DIR, "d3d12.dll"), b"MZ12").unwrap();
        disk::write_all(&mut d, &disk::join(VKD3D_DLL_SRC_DIR, "d3d12core.dll"), b"MZ12C").unwrap();

        let dx12 = sample_game("cyber-dx12", Runs::Crossdress, "", "bin/game.exe", "-dx12");
        let spec12 = prepare_launch(&mut d, &dx12, "/data/sexport/games/cyber-dx12/bin/game.exe").unwrap();
        assert_eq!(spec12.profile, LaunchProfile::CrossdressVkd3d);
        assert!(spec12.args_line.contains("--profile=vkd3d"));
        assert!(spec12.staged_dlls.iter().any(|n| n == "d3d12.dll"));
        assert!(spec12.env.iter().any(|(k, _)| k == "VKD3D_SHADER_CACHE_PATH"));

        let nat_vk = sample_game("quake-vk", Runs::Here, "", "quake", "+vid_fullscreen 1");
        let spec_vk = prepare_launch(&mut d, &nat_vk, "/data/sexport/games/quake-vk/quake").unwrap();
        assert_eq!(spec_vk.profile, LaunchProfile::NativeVulkan);
        assert_eq!(spec_vk.target_binary, "/data/sexport/games/quake-vk/quake");
        assert!(spec_vk.args_line.contains("--vk-icd="));

        let sys_game = sample_game("maze", Runs::Here, "maze", "", "");
        let spec_sys = prepare_launch(&mut d, &sys_game, "maze").unwrap();
        assert_eq!(spec_sys.profile, LaunchProfile::NativeSexOs);
    }
}
