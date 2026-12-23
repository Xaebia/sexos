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
//!   sexos-release delta BASE_IMAGE TARGET_IMAGE VERSION OUT_DIR [EPOCH [CHANNEL]]
//!       Generates OUT_DIR/sexos-update.delta (`SXDLT\x01` DeltaChunkPlan) and
//!       OUT_DIR/sexos-update.txt with `source_sha256` and `delta_plan_sha256`.
//!   sexos-release quorum THRESHOLD CHANNEL DIR SIGNER_SPEC...
//!       Signs DIR/sexos-update.txt with M-of-N signers into DIR/sexos-update.quorum.
//!       SIGNER_SPEC is `id:key_path` or `id:key_path:nb:na:hpub_path:del_path`.
use patchwork::ota_delta_server::{DeltaChunkPlan, DEFAULT_DELTA_CHUNK_BYTES};
use sex_crypt::hybrid::{blake3_hash, sha384, HybridSignKey, RootSignKey};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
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

fn read_hybrid_seed64(spec: &str) -> Result<[u8; 64], String> {
    let raw = match spec {
        "-" => std::env::var("SEXOS_OTA_RELEASE_KEY")
            .map_err(|_| String::from("SEXOS_OTA_RELEASE_KEY is not set (inject via Leeloo keychain)"))?,
        path => String::from_utf8(std::fs::read(Path::new(path)).map_err(|e| format!("{path}: {e}"))?)
            .map_err(|_| String::from("hybrid key file is not text"))?,
    };
    let line: String = raw.lines().filter(|l| !l.trim_start().starts_with('#')).collect();
    sex_disk::update::unhex::<64>(line.trim().as_bytes())
        .ok_or_else(|| String::from("hybrid release key is not 128 hex digits"))
}

fn read_hex_blob(path: &Path, what: &str) -> Result<Vec<u8>, String> {
    let raw = String::from_utf8(std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?)
        .map_err(|_| format!("{what} is not UTF-8 text"))?;
    let line: String = raw.lines().filter(|l| !l.trim_start().starts_with('#')).collect();
    sex_disk::update::unhex_vec(line.trim().as_bytes())
        .ok_or_else(|| format!("invalid hex in {what} ({})", path.display()))
}

struct QuorumSignerInput {
    id: String,
    seed64: [u8; 64],
    delegation: Option<(u64, u64, Vec<u8>, Vec<u8>)>,
}

fn parse_signer_spec(spec: &str) -> Result<QuorumSignerInput, String> {
    let parts: Vec<&str> = spec.split(':').collect();
    match parts.as_slice() {
        [id, key_spec] => Ok(QuorumSignerInput {
            id: (*id).to_string(),
            seed64: read_hybrid_seed64(key_spec)?,
            delegation: None,
        }),
        [id, key_spec, nb, na, hpub_p, del_p] => {
            let nb_u: u64 = nb.parse().map_err(|_| format!("invalid not_before '{nb}'"))?;
            let na_u: u64 = na.parse().map_err(|_| format!("invalid not_after '{na}'"))?;
            let hpub = read_hex_blob(Path::new(hpub_p), "hpub")?;
            let del = read_hex_blob(Path::new(del_p), "delegation")?;
            Ok(QuorumSignerInput {
                id: (*id).to_string(),
                seed64: read_hybrid_seed64(key_spec)?,
                delegation: Some((nb_u, na_u, hpub, del)),
            })
        }
        _ => Err(format!(
            "invalid signer spec '{spec}'; expected id:key_path or id:key_path:nb:na:hpub:delegation"
        )),
    }
}

fn build_delta_release(
    base_img: &[u8],
    target_img: &[u8],
    version: u64,
    epoch: Option<u64>,
    channel: Option<&str>,
    out_dir: &Path,
) -> Result<(String, Vec<u8>), String> {
    if base_img.is_empty() || base_img.len() % 512 != 0 {
        return Err(String::from("BASE_IMAGE must be non-empty whole 512-byte sectors"));
    }
    if target_img.is_empty() || target_img.len() % 512 != 0 {
        return Err(String::from("TARGET_IMAGE must be non-empty whole 512-byte sectors"));
    }
    let plan = DeltaChunkPlan::from_images(base_img, target_img, DEFAULT_DELTA_CHUNK_BYTES);
    let delta_wire = plan.to_bytes();
    let mut index = format!("# SexOS release\nversion={version}\n");
    if let Some(ep) = epoch {
        let _ = writeln!(index, "epoch={ep}");
    }
    if let Some(ch) = channel {
        let _ = writeln!(index, "channel={ch}");
    }
    let _ = writeln!(index, "image=sexos-boot.img");
    let _ = writeln!(index, "sha256={}", hex(&Sha256::digest(target_img)));
    let _ = writeln!(index, "sha384={}", hex(&sha384(target_img)));
    let _ = writeln!(index, "blake3={}", hex(&blake3_hash(target_img)));
    let _ = writeln!(index, "bytes={}", target_img.len());
    let _ = writeln!(index, "source_sha256={}", hex(&plan.source_image_sha256));
    let _ = writeln!(index, "delta_plan_sha256={}", hex(&plan.canonical_digest()));
    let _ = writeln!(index, "delta=sexos-update.delta");

    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    std::fs::write(out_dir.join("sexos-update.delta"), &delta_wire)
        .map_err(|e| format!("write delta: {e}"))?;
    std::fs::write(out_dir.join("sexos-update.txt"), index.as_bytes())
        .map_err(|e| format!("write index: {e}"))?;
    Ok((index, delta_wire))
}

fn build_quorum_manifest(
    index_bytes: &[u8],
    threshold: usize,
    channel: &str,
    signers: &[QuorumSignerInput],
    out_dir: &Path,
) -> Result<String, String> {
    if threshold == 0 {
        return Err(String::from("threshold must be >= 1"));
    }
    if signers.len() < threshold {
        return Err(format!(
            "need at least {threshold} signers for quorum, got {}",
            signers.len()
        ));
    }
    let mut out = format!("threshold={threshold}\nchannel={channel}\n");
    for s in signers {
        if s.id.is_empty() || s.id.contains(' ') {
            return Err(format!("invalid signer id '{}'", s.id));
        }
        let ed: [u8; 32] = s.seed64[..32].try_into().unwrap();
        let ml: [u8; 32] = s.seed64[32..].try_into().unwrap();
        let sk = HybridSignKey::from_seeds(ed, ml);
        let hsig = sk
            .sign(sex_disk::update::HYBRID_INDEX_DOMAIN, index_bytes)
            .map_err(|e| format!("sign {}: {e:?}", s.id))?;
        match &s.delegation {
            Some((nb, na, hpub, del)) => {
                let _ = writeln!(
                    out,
                    "signer={} {} {} {} {} {}",
                    s.id,
                    hex(&hsig.to_bytes()),
                    nb,
                    na,
                    hex(hpub),
                    hex(del)
                );
            }
            None => {
                let _ = writeln!(out, "signer={} {}", s.id, hex(&hsig.to_bytes()));
            }
        }
    }
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    std::fs::write(out_dir.join("sexos-update.quorum"), out.as_bytes())
        .map_err(|e| format!("write quorum: {e}"))?;
    Ok(out)
}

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
            let seed64 = read_hybrid_seed64(key).unwrap_or_else(|e| die(&e));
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
        ["delta", base_img_p, target_img_p, version, out, rest @ ..] => {
            let version: u64 = version.parse().unwrap_or_else(|_| die("VERSION must be a number"));
            let epoch = rest.first().map(|s| s.parse::<u64>().unwrap_or_else(|_| die("EPOCH must be a number")));
            let channel = rest.get(1).copied();
            if rest.len() > 2 { die("usage: sexos-release delta BASE TARGET VERSION OUT_DIR [EPOCH [CHANNEL]]"); }
            let base = read(Path::new(base_img_p));
            let target = read(Path::new(target_img_p));
            let (index, _) = build_delta_release(&base, &target, version, epoch, channel, Path::new(out))
                .unwrap_or_else(|e| die(&e));
            print!("{index}");
        }
        ["quorum", threshold_s, channel, dir, specs @ ..] if !specs.is_empty() => {
            let threshold: usize = threshold_s.parse().unwrap_or_else(|_| die("THRESHOLD must be a number"));
            let dir_p = PathBuf::from(dir);
            let index = read(&dir_p.join("sexos-update.txt"));
            let signers: Vec<QuorumSignerInput> = specs
                .iter()
                .map(|s| parse_signer_spec(s).unwrap_or_else(|e| die(&e)))
                .collect();
            let q = build_quorum_manifest(&index, threshold, channel, &signers, &dir_p)
                .unwrap_or_else(|e| die(&e));
            print!("{q}");
        }
        _ => { eprintln!("usage: sexos-release keygen|sign|public|verify | hybrid-keygen|hybrid-sign|hybrid-verify | delta | quorum ..."); exit(2) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use patchwork::hybrid_ota::RootDelegation;
    use patchwork::ota_delta_server::OtaChannel;
    use sex_disk::update::{verify_quorum_index, Index, QuorumManifest};

    fn tmp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("sexos-release-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn delta_subcommand_builds_valid_sxdlt_plan_and_index() {
        let dir = tmp_dir("delta");
        let mut base = vec![0xAAu8; 64 * 512];
        let mut target = base.clone();
        base[0..512].fill(0x11);
        target[0..512].fill(0x22);
        target[32 * 512..34 * 512].fill(0x33);

        let (idx_txt, wire) = build_delta_release(&base, &target, 42, Some(7), Some("stable"), &dir).unwrap();
        assert!(wire.starts_with(b"SXDLT\x01"));
        let decoded = DeltaChunkPlan::from_bytes(&wire).unwrap();
        let parsed = Index::parse(idx_txt.as_bytes()).unwrap();
        assert_eq!(parsed.version, 42);
        assert_eq!(parsed.security_epoch, Some(7));
        assert_eq!(parsed.channel.as_deref(), Some("stable"));
        assert_eq!(parsed.source_sha256, Some(decoded.source_image_sha256));
        assert_eq!(parsed.delta_plan_sha256, Some(decoded.canonical_digest()));
        assert_eq!(parsed.delta_file.as_deref(), Some("sexos-update.delta"));
        assert!(dir.join("sexos-update.delta").exists());
        assert!(dir.join("sexos-update.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn quorum_subcommand_builds_valid_m_of_n_manifest() {
        let dir = tmp_dir("quorum");
        let base = vec![0x10u8; 16 * 512];
        let target = vec![0x20u8; 16 * 512];
        let (idx_txt, _) = build_delta_release(&base, &target, 10, Some(3), Some("stable"), &dir).unwrap();

        let root = RootSignKey::from_seeds([1; 32], [2; 32], [3; 32], [4; 32]);
        let s1 = [11u8; 64];
        let s2 = [22u8; 64];
        let k1 = HybridSignKey::from_seeds(s1[..32].try_into().unwrap(), s1[32..].try_into().unwrap());
        let k2 = HybridSignKey::from_seeds(s2[..32].try_into().unwrap(), s2[32..].try_into().unwrap());

        let del1 = RootDelegation::issue(&root, "alice", OtaChannel::Stable, 1, 50, k1.verifying_key()).unwrap();
        let del2 = RootDelegation::issue(&root, "bob", OtaChannel::Stable, 1, 50, k2.verifying_key()).unwrap();

        let signers = vec![
            QuorumSignerInput {
                id: "alice".to_string(),
                seed64: s1,
                delegation: Some((1, 50, del1.release_vk.to_bytes(), del1.root_signature.to_bytes().to_vec())),
            },
            QuorumSignerInput {
                id: "bob".to_string(),
                seed64: s2,
                delegation: Some((1, 50, del2.release_vk.to_bytes(), del2.root_signature.to_bytes().to_vec())),
            },
        ];

        let q_txt = build_quorum_manifest(idx_txt.as_bytes(), 2, "stable", &signers, &dir).unwrap();
        let q = QuorumManifest::parse(q_txt.as_bytes()).unwrap();
        let (verified_idx, ids) = verify_quorum_index(
            idx_txt.as_bytes(),
            &q,
            2,
            Some("stable"),
            Some(&root.verifying_key().to_bytes()),
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(verified_idx.version, 10);
        assert_eq!(ids, vec!["alice", "bob"]);

        // Fewer than threshold signers is refused when building quorum manifest.
        assert!(build_quorum_manifest(idx_txt.as_bytes(), 3, "stable", &signers, &dir).is_err());

        // Direct trusted-key (non-delegated) quorum signer spec parsing & verification.
        std::fs::write(dir.join("k1.hkey"), format!("{}\n", hex(&s1))).unwrap();
        std::fs::write(dir.join("k2.hkey"), format!("{}\n", hex(&s2))).unwrap();
        let parsed_specs = vec![
            parse_signer_spec(&format!("alice:{}", dir.join("k1.hkey").display())).unwrap(),
            parse_signer_spec(&format!("bob:{}", dir.join("k2.hkey").display())).unwrap(),
        ];
        let q_direct_txt = build_quorum_manifest(idx_txt.as_bytes(), 2, "stable", &parsed_specs, &dir).unwrap();
        let q_direct = QuorumManifest::parse(q_direct_txt.as_bytes()).unwrap();
        let (_, direct_ids) = verify_quorum_index(
            idx_txt.as_bytes(),
            &q_direct,
            2,
            Some("stable"),
            None,
            &[
                ("alice", &k1.verifying_key().to_bytes()),
                ("bob", &k2.verifying_key().to_bytes()),
            ],
            &[],
        )
        .unwrap();
        assert_eq!(direct_ids, vec!["alice", "bob"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
