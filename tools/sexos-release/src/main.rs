// SPDX-License-Identifier: GPL-3.0-only
//! sexos-release: the release key and signed update indexes for SexOS `update`.
//!
//!   sexos-release keygen DIR
//!       New key pair: DIR/release.key (secret, keep it off the repository) and
//!       DIR/release.pub (commit it as keys/release.pub; builds then trust it).
//!   sexos-release sign KEY VERSION IMAGE OUT_DIR
//!       Writes OUT_DIR/sexos-update.txt (version, size, SHA-256 of IMAGE) and
//!       OUT_DIR/sexos-update.sig. Upload both with IMAGE named sexos-boot.img.
//!       KEY is a release.key file, "-" for the SEXOS_RELEASE_SECRET variable, or "test"
//!       for the gates' public test key (trusted only by builds told to trust it).
//!   sexos-release public KEY
//!       Prints KEY's public half: what SEXOS_RELEASE_KEY or keys/release.pub holds.
//!   sexos-release verify PUB DIR
//!       Checks DIR's index and signature against PUB and the image beside them.
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::exit;

fn hex(b: &[u8]) -> String { b.iter().map(|x| format!("{x:02x}")).collect() }
fn die(msg: &str) -> ! { eprintln!("sexos-release: {msg}"); exit(1) }
fn read_hex<const N: usize>(text: &str, what: &str) -> [u8; N] {
    let line: String = text.lines().filter(|l| !l.trim_start().starts_with('#')).collect();
    sex_disk::update::unhex::<N>(line.trim().as_bytes()).unwrap_or_else(|| die(&format!("{what} is not {} hex digits", 2 * N)))
}
/// The gates' key. Its secret is public on purpose: only a build made with
/// SEXOS_RELEASE_KEY set to its public half trusts it.
const TEST_SEED: [u8; 32] = *b"SexOS update gates: test only!!!";
fn secret(key: &str) -> [u8; 32] {
    match key {
        "test" => TEST_SEED,
        "-" => read_hex::<32>(&std::env::var("SEXOS_RELEASE_SECRET").unwrap_or_else(|_| die("SEXOS_RELEASE_SECRET is not set")), "SEXOS_RELEASE_SECRET"),
        path => read_hex::<32>(&String::from_utf8(read(Path::new(path))).unwrap_or_else(|_| die("key file is not text")), "the key"),
    }
}
fn read(path: &Path) -> Vec<u8> { std::fs::read(path).unwrap_or_else(|e| die(&format!("{}: {e}", path.display()))) }
fn write(path: &Path, data: &[u8]) { std::fs::write(path, data).unwrap_or_else(|e| die(&format!("{}: {e}", path.display()))) }

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["keygen", dir] => {
            let dir = PathBuf::from(dir);
            let (key, public) = (dir.join("release.key"), dir.join("release.pub"));
            if key.exists() { die(&format!("{} exists; not replacing a release key", key.display())); }
            let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::generate());
            write(&key, format!("# SexOS release secret key. Never commit or share it.\n{}\n", hex(kp.sk.seed().as_ref())).as_bytes());
            #[cfg(unix)] { use std::os::unix::fs::PermissionsExt; let _ = std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)); }
            write(&public, format!("# SexOS release public key (Ed25519)\n{}\n", hex(kp.pk.as_ref())).as_bytes());
            println!("{}\n{}", key.display(), public.display());
        }
        ["sign", key, version, image, out] => {
            let kp = ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(secret(key)));
            let version: u64 = version.parse().unwrap_or_else(|_| die("VERSION must be a number"));
            let img = read(Path::new(image));
            if img.is_empty() || img.len() % 512 != 0 { die("the image must be whole 512-byte sectors (make_boot_image.py output)"); }
            let index = format!("# SexOS release\nversion={version}\nimage=sexos-boot.img\nsha256={}\nbytes={}\n", hex(&Sha256::digest(&img)), img.len());
            let sig = kp.sk.sign(index.as_bytes(), None);
            let out = PathBuf::from(out);
            write(&out.join("sexos-update.txt"), index.as_bytes());
            write(&out.join("sexos-update.sig"), format!("{}\n", hex(sig.as_ref())).as_bytes());
            print!("{index}");
        }
        ["public", key] => {
            println!("{}", hex(ed25519_compact::KeyPair::from_seed(ed25519_compact::Seed::new(secret(key))).pk.as_ref()));
        }
        ["verify", public, dir] => {
            let pk = read_hex::<32>(&String::from_utf8(read(Path::new(public))).unwrap_or_default(), "the public key");
            let dir = PathBuf::from(dir);
            let (index, sig) = (read(&dir.join("sexos-update.txt")), read(&dir.join("sexos-update.sig")));
            let idx = sex_disk::update::verify_index(&index, &sig, &pk).unwrap_or_else(|e| die(&format!("index: {e:?}")));
            let img = read(&dir.join("sexos-boot.img"));
            if img.len() as u64 != idx.bytes || <[u8; 32]>::from(Sha256::digest(&img)) != idx.sha256 { die("sexos-boot.img is not the image the index names"); }
            println!("good: version {} ({} bytes)", idx.version, idx.bytes);
        }
        ["hybrid-keygen", dir] => {
            use sex_crypt::hybrid::{HybridSignKey, RootSignKey};
            let dir = PathBuf::from(dir);
            let (root_k, root_p) = (dir.join("root.key"), dir.join("root.pub"));
            let (rel_k, rel_p, del_f) = (dir.join("release.hkey"), dir.join("release.hpub"), dir.join("release.delegation"));
            if root_k.exists() || rel_k.exists() { die("hybrid key already exists; refusing to overwrite"); }
            let gen32 = || -> [u8; 32] { *ed25519_compact::Seed::generate() };
            let (r_ed, r_s1, r_s2, r_s3) = (gen32(), gen32(), gen32(), gen32());
            let (k_ed, k_ml) = (gen32(), gen32());
            let root = RootSignKey::from_seeds(r_ed, r_s1, r_s2, r_s3);
            let rel = HybridSignKey::from_seeds(k_ed, k_ml);
            let rel_vk = rel.verifying_key().to_bytes();
            let del_sig = root.sign(b"sexos.ota.root_delegation.v2", &rel_vk).unwrap_or_else(|e| die(&format!("root sign: {e:?}")));
            write(&root_k, format!("# Offline SexOS OTA root key (Ed25519+SLH-DSA-SHAKE-256f). Store in Leeloo keychain as SEXOS_OTA_ROOT_KEY.\n{}{}{}{}\n", hex(&r_ed), hex(&r_s1), hex(&r_s2), hex(&r_s3)).as_bytes());
            write(&rel_k, format!("# SexOS hybrid release signing key (Ed25519+ML-DSA-87). Store in Leeloo keychain as SEXOS_OTA_RELEASE_KEY.\n{}{}\n", hex(&k_ed), hex(&k_ml)).as_bytes());
            #[cfg(unix)] {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&root_k, std::fs::Permissions::from_mode(0o600));
                let _ = std::fs::set_permissions(&rel_k, std::fs::Permissions::from_mode(0o600));
            }
            write(&root_p, format!("# SexOS OTA root public key (Ed25519+SLH-DSA-SHAKE-256f)\n{}\n", hex(&root.verifying_key().to_bytes())).as_bytes());
            write(&rel_p, format!("# SexOS hybrid release public key (Ed25519+ML-DSA-87)\n{}\n", hex(&rel_vk)).as_bytes());
            write(&del_f, format!("{}\n", hex(&del_sig.to_bytes())).as_bytes());
            println!("{}\n{}\n{}", root_p.display(), rel_p.display(), del_f.display());
        }
        ["hybrid-sign", key, version, image, out] => {
            use sex_crypt::hybrid::{blake3_hash, sha384, HybridSignKey};
            let raw = match *key {
                "-" => std::env::var("SEXOS_OTA_RELEASE_KEY").unwrap_or_else(|_| die("SEXOS_OTA_RELEASE_KEY is not set (inject via Leeloo keychain)")),
                path => String::from_utf8(read(Path::new(path))).unwrap_or_else(|_| die("hybrid key file is not text")),
            };
            let seed64 = read_hex::<64>(&raw, "hybrid release key");
            let sk = HybridSignKey::from_seeds(seed64[..32].try_into().unwrap(), seed64[32..].try_into().unwrap());
            let version: u64 = version.parse().unwrap_or_else(|_| die("VERSION must be a number"));
            let img = read(Path::new(image));
            if img.is_empty() || img.len() % 512 != 0 { die("the image must be whole 512-byte sectors"); }
            let index = format!(
                "# SexOS release\nversion={version}\nimage=sexos-boot.img\nsha256={}\nsha384={}\nblake3={}\nbytes={}\n",
                hex(&Sha256::digest(&img)), hex(&sha384(&img)), hex(&blake3_hash(&img)), img.len()
            );
            let hsig = sk.sign(sex_disk::update::HYBRID_INDEX_DOMAIN, index.as_bytes()).unwrap_or_else(|e| die(&format!("sign: {e:?}")));
            let out = PathBuf::from(out);
            write(&out.join("sexos-update.txt"), index.as_bytes());
            write(&out.join("sexos-update.hsig"), format!("{}\n", hex(&hsig.to_bytes())).as_bytes());
            print!("{index}");
        }
        ["hybrid-verify", public, dir] => {
            use sex_crypt::hybrid::{blake3_hash, sha384};
            let raw = String::from_utf8(read(Path::new(public))).unwrap_or_default();
            let line: String = raw.lines().filter(|l| !l.trim_start().starts_with('#')).collect();
            let pk = sex_disk::update::unhex_vec(line.trim().as_bytes()).unwrap_or_else(|| die("invalid hybrid public key hex"));
            let dir = PathBuf::from(dir);
            let (index, hsig) = (read(&dir.join("sexos-update.txt")), read(&dir.join("sexos-update.hsig")));
            let idx = sex_disk::update::verify_hybrid_index(&index, &hsig, &pk).unwrap_or_else(|e| die(&format!("hybrid index: {e:?}")));
            let img = read(&dir.join("sexos-boot.img"));
            if img.len() as u64 != idx.bytes
                || <[u8; 32]>::from(Sha256::digest(&img)) != idx.sha256
                || idx.sha384.is_some_and(|h| sha384(&img) != h)
                || idx.blake3.is_some_and(|h| blake3_hash(&img) != h)
            {
                die("sexos-boot.img digest mismatch");
            }
            println!("good (hybrid Ed25519+ML-DSA-87): version {} ({} bytes)", idx.version, idx.bytes);
        }
        _ => { eprintln!("usage: sexos-release keygen|sign|public|verify | hybrid-keygen|hybrid-sign|hybrid-verify ..."); exit(2) }
    }
}
