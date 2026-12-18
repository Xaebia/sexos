// SPDX-License-Identifier: GPL-3.0-only
//! Unified `*Arr` quality profiles, custom format scoring, cutoff-unmet upgrade
//! decisions, and blocklist rejection.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use sex_torrent::rules::{Codec, Source};
use sex_torrent::{InfoHashV1, Millis};

use crate::release_parser::{AudioCodec, HdrFormat, MediaKind, ParsedRelease};

/// Ordered quality tier used for profile allow-lists and upgrade cutoffs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum QualityTier {
    #[default]
    Unknown = 0,
    Cam = 1,
    Sd480p = 2,
    Hdtv720p = 3,
    WebRip720p = 4,
    WebDl720p = 5,
    BluRay720p = 6,
    Hdtv1080p = 7,
    WebRip1080p = 8,
    WebDl1080p = 9,
    BluRay1080p = 10,
    Remux1080p = 11,
    WebRip2160p = 12,
    WebDl2160p = 13,
    BluRay2160p = 14,
    Remux2160p = 15,
    // Music tiers (evaluated under music profiles).
    Mp3_320 = 20,
    Flac16 = 21,
    Flac24 = 22,
}

impl QualityTier {
    /// Classifies a [`ParsedRelease`] into a [`QualityTier`].
    pub fn from_release(rel: &ParsedRelease) -> Self {
        if rel.media_kind == MediaKind::Music {
            return if rel.is_24bit_audio && rel.is_lossless_audio {
                QualityTier::Flac24
            } else if rel.is_lossless_audio {
                QualityTier::Flac16
            } else if rel.audio == AudioCodec::Mp3 {
                QualityTier::Mp3_320
            } else {
                QualityTier::Unknown
            };
        }

        if rel.source() == Source::Cam {
            return QualityTier::Cam;
        }

        let res = rel.resolution().unwrap_or(0);
        let src = rel.source();
        match res {
            r if r >= 2160 => match src {
                Source::Remux => QualityTier::Remux2160p,
                Source::BluRay => QualityTier::BluRay2160p,
                Source::WebDl => QualityTier::WebDl2160p,
                _ => QualityTier::WebRip2160p,
            },
            r if r >= 1080 => match src {
                Source::Remux => QualityTier::Remux1080p,
                Source::BluRay => QualityTier::BluRay1080p,
                Source::WebDl => QualityTier::WebDl1080p,
                Source::WebRip => QualityTier::WebRip1080p,
                _ => QualityTier::Hdtv1080p,
            },
            r if r >= 720 => match src {
                Source::BluRay | Source::Remux => QualityTier::BluRay720p,
                Source::WebDl => QualityTier::WebDl720p,
                Source::WebRip => QualityTier::WebRip720p,
                _ => QualityTier::Hdtv720p,
            },
            r if r > 0 => QualityTier::Sd480p,
            _ => match src {
                Source::Dvd => QualityTier::Sd480p,
                Source::Tv => QualityTier::Hdtv720p,
                Source::WebDl => QualityTier::WebDl1080p,
                Source::BluRay => QualityTier::BluRay1080p,
                Source::Remux => QualityTier::Remux1080p,
                _ => QualityTier::Unknown,
            },
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            QualityTier::Unknown => "Unknown",
            QualityTier::Cam => "CAM",
            QualityTier::Sd480p => "SD-480p",
            QualityTier::Hdtv720p => "HDTV-720p",
            QualityTier::WebRip720p => "WEBRip-720p",
            QualityTier::WebDl720p => "WEB-DL-720p",
            QualityTier::BluRay720p => "BluRay-720p",
            QualityTier::Hdtv1080p => "HDTV-1080p",
            QualityTier::WebRip1080p => "WEBRip-1080p",
            QualityTier::WebDl1080p => "WEB-DL-1080p",
            QualityTier::BluRay1080p => "BluRay-1080p",
            QualityTier::Remux1080p => "Remux-1080p",
            QualityTier::WebRip2160p => "WEBRip-2160p",
            QualityTier::WebDl2160p => "WEB-DL-2160p",
            QualityTier::BluRay2160p => "BluRay-2160p",
            QualityTier::Remux2160p => "Remux-2160p",
            QualityTier::Mp3_320 => "MP3-320",
            QualityTier::Flac16 => "FLAC-16bit",
            QualityTier::Flac24 => "FLAC-24bit",
        }
    }
}

/// Predicate for a custom format scoring rule (TRaSH-Guides style).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CustomFormatCondition {
    Hdr(HdrFormat),
    AnyHdr,
    Audio(AudioCodec),
    Codec(Codec),
    ReleaseGroup(String),
    ProperOrRepack,
    HardcodedSubs,
    Is3d,
    Freeleech,
    Remux,
}

/// Named custom format rule with a signed score delta.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomFormatRule {
    pub name: String,
    pub condition: CustomFormatCondition,
    pub score: i32,
}

impl CustomFormatRule {
    pub fn new(name: &str, condition: CustomFormatCondition, score: i32) -> Self {
        Self {
            name: String::from(name),
            condition,
            score,
        }
    }

    pub fn matches(&self, rel: &ParsedRelease, is_freeleech: bool) -> bool {
        match &self.condition {
            CustomFormatCondition::Hdr(h) => rel.hdr == *h,
            CustomFormatCondition::AnyHdr => rel.hdr != HdrFormat::None,
            CustomFormatCondition::Audio(a) => rel.audio == *a,
            CustomFormatCondition::Codec(c) => rel.codec() == *c,
            CustomFormatCondition::ReleaseGroup(g) => rel
                .release_group
                .as_deref()
                .is_some_and(|rg| rg.eq_ignore_ascii_case(g)),
            CustomFormatCondition::ProperOrRepack => {
                rel.is_proper || rel.is_repack || rel.base.proper > 0
            }
            CustomFormatCondition::HardcodedSubs => rel.is_hardcoded_subs,
            CustomFormatCondition::Is3d => rel.is_3d,
            CustomFormatCondition::Freeleech => is_freeleech,
            CustomFormatCondition::Remux => rel.is_remux,
        }
    }
}

/// Quality profile governing allowed tiers, upgrade cutoff, and custom format scoring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QualityProfile {
    pub name: String,
    pub allowed: Vec<QualityTier>,
    pub cutoff: QualityTier,
    pub upgrade_allowed: bool,
    pub min_custom_format_score: i32,
    pub upgrade_until_cf_score: i32,
    pub min_seeders: u32,
    pub custom_formats: Vec<CustomFormatRule>,
}

impl QualityProfile {
    /// Standard 1080p HD profile (WEB-DL / BluRay / Remux, cutoff at BluRay-1080p).
    pub fn hd_1080p() -> Self {
        Self {
            name: String::from("HD-1080p"),
            allowed: vec![
                QualityTier::WebRip720p,
                QualityTier::WebDl720p,
                QualityTier::WebRip1080p,
                QualityTier::WebDl1080p,
                QualityTier::BluRay1080p,
                QualityTier::Remux1080p,
            ],
            cutoff: QualityTier::BluRay1080p,
            upgrade_allowed: true,
            min_custom_format_score: 0,
            upgrade_until_cf_score: 1000,
            min_seeders: 1,
            custom_formats: vec![
                CustomFormatRule::new("Atmos", CustomFormatCondition::Audio(AudioCodec::Atmos), 250),
                CustomFormatRule::new("TrueHD", CustomFormatCondition::Audio(AudioCodec::TrueHd), 200),
                CustomFormatRule::new("DTS-HD MA", CustomFormatCondition::Audio(AudioCodec::DtsHdMa), 150),
                CustomFormatRule::new("PROPER/REPACK", CustomFormatCondition::ProperOrRepack, 50),
                CustomFormatRule::new("Freeleech", CustomFormatCondition::Freeleech, 25),
                CustomFormatRule::new("Hardcoded Subs", CustomFormatCondition::HardcodedSubs, -1000),
                CustomFormatRule::new("3D", CustomFormatCondition::Is3d, -1000),
            ],
        }
    }

    /// 4K UHD profile prioritizing Dolby Vision + HDR10 + Atmos/TrueHD Remux.
    pub fn uhd_2160p_dv() -> Self {
        Self {
            name: String::from("UHD-2160p-DV"),
            allowed: vec![
                QualityTier::WebDl1080p,
                QualityTier::BluRay1080p,
                QualityTier::WebRip2160p,
                QualityTier::WebDl2160p,
                QualityTier::BluRay2160p,
                QualityTier::Remux2160p,
            ],
            cutoff: QualityTier::Remux2160p,
            upgrade_allowed: true,
            min_custom_format_score: 0,
            upgrade_until_cf_score: 2000,
            min_seeders: 1,
            custom_formats: vec![
                CustomFormatRule::new(
                    "DV HDR10",
                    CustomFormatCondition::Hdr(HdrFormat::DolbyVisionHdr10),
                    500,
                ),
                CustomFormatRule::new(
                    "DV",
                    CustomFormatCondition::Hdr(HdrFormat::DolbyVision),
                    350,
                ),
                CustomFormatRule::new(
                    "HDR10+",
                    CustomFormatCondition::Hdr(HdrFormat::Hdr10Plus),
                    300,
                ),
                CustomFormatRule::new(
                    "HDR10",
                    CustomFormatCondition::Hdr(HdrFormat::Hdr10),
                    200,
                ),
                CustomFormatRule::new("Atmos", CustomFormatCondition::Audio(AudioCodec::Atmos), 300),
                CustomFormatRule::new("TrueHD", CustomFormatCondition::Audio(AudioCodec::TrueHd), 250),
                CustomFormatRule::new("AV1", CustomFormatCondition::Codec(Codec::Av1), 100),
                CustomFormatRule::new("Hardcoded Subs", CustomFormatCondition::HardcodedSubs, -1000),
            ],
        }
    }

    /// Lossless music profile (FLAC 16/24-bit, cutoff at FLAC-24bit).
    pub fn lossless_music() -> Self {
        Self {
            name: String::from("Lossless-FLAC"),
            allowed: vec![
                QualityTier::Mp3_320,
                QualityTier::Flac16,
                QualityTier::Flac24,
            ],
            cutoff: QualityTier::Flac24,
            upgrade_allowed: true,
            min_custom_format_score: 0,
            upgrade_until_cf_score: 500,
            min_seeders: 1,
            custom_formats: vec![
                CustomFormatRule::new("FLAC", CustomFormatCondition::Audio(AudioCodec::Flac), 200),
                CustomFormatRule::new("Freeleech", CustomFormatCondition::Freeleech, 25),
            ],
        }
    }

    /// Computes total custom format score and the names of matched formats.
    pub fn score_custom_formats(
        &self,
        rel: &ParsedRelease,
        is_freeleech: bool,
    ) -> (i32, Vec<String>) {
        let mut total = 0i32;
        let mut matched = Vec::new();
        for cf in &self.custom_formats {
            if cf.matches(rel, is_freeleech) {
                total = total.saturating_add(cf.score);
                matched.push(cf.name.clone());
            }
        }
        (total, matched)
    }

    /// Combined ranking score (tier * 10_000 + custom format score + proper revision bonus).
    pub fn total_score(&self, rel: &ParsedRelease, is_freeleech: bool) -> (QualityTier, i32, i32) {
        let tier = QualityTier::from_release(rel);
        let (cf_score, _) = self.score_custom_formats(rel, is_freeleech);
        let combined = (tier as i32) * 10_000 + cf_score + (rel.base.proper as i32) * 100;
        (tier, cf_score, combined)
    }
}

/// Why a release was added to the blocklist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockReason {
    FailedHash,
    Stalled,
    BadQuality,
    FakeRelease,
    Manual,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockEntry {
    pub reason: BlockReason,
    pub added_at_ms: Millis,
}

/// Tracks blocklisted info-hashes, normalized release titles, and banned release groups.
#[derive(Clone, Debug, Default)]
pub struct Blocklist {
    hashes: BTreeMap<[u8; 20], BlockEntry>,
    titles: BTreeMap<String, BlockEntry>,
    groups: BTreeMap<String, BlockEntry>,
}

impl Blocklist {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn block_hash(&mut self, hash: InfoHashV1, reason: BlockReason, now: Millis) {
        self.hashes.insert(
            hash.0,
            BlockEntry {
                reason,
                added_at_ms: now,
            },
        );
    }

    pub fn block_title(&mut self, title: &str, reason: BlockReason, now: Millis) {
        self.titles.insert(
            title.trim().to_ascii_lowercase(),
            BlockEntry {
                reason,
                added_at_ms: now,
            },
        );
    }

    pub fn block_group(&mut self, group: &str, reason: BlockReason, now: Millis) {
        self.groups.insert(
            group.trim().to_ascii_lowercase(),
            BlockEntry {
                reason,
                added_at_ms: now,
            },
        );
    }

    pub fn is_blocked(
        &self,
        hash: Option<InfoHashV1>,
        raw_title: &str,
        release_group: Option<&str>,
    ) -> Option<BlockReason> {
        if let Some(h) = hash {
            if let Some(e) = self.hashes.get(&h.0) {
                return Some(e.reason);
            }
        }
        let norm_title = raw_title.trim().to_ascii_lowercase();
        if let Some(e) = self.titles.get(&norm_title) {
            return Some(e.reason);
        }
        if let Some(g) = release_group {
            if let Some(e) = self.groups.get(&g.trim().to_ascii_lowercase()) {
                return Some(e.reason);
            }
        }
        None
    }

    pub fn len(&self) -> usize {
        self.hashes.len() + self.titles.len() + self.groups.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Estimated memory footprint in bytes (for Denim cold-page accounting).
    pub fn approx_bytes(&self) -> usize {
        self.hashes.len() * 48
            + self.titles.keys().map(|k| k.len() + 32).sum::<usize>()
            + self.groups.keys().map(|k| k.len() + 32).sum::<usize>()
    }
}

/// Snapshot of an existing imported file used for cutoff-unmet upgrade evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExistingQuality {
    pub tier: QualityTier,
    pub cf_score: i32,
    pub proper: u8,
}

/// Reason a release candidate was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectReason {
    Blocklisted(BlockReason),
    DisallowedQuality,
    BelowMinCustomFormatScore,
    InsufficientSeeders,
    UpgradesDisabled,
    CutoffMet,
    NotBetterThanExisting,
}

/// Outcome of evaluating one candidate release against a [`QualityProfile`] and [`Blocklist`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UpgradeDecision {
    Accept {
        tier: QualityTier,
        cf_score: i32,
        total_score: i32,
        reason: String,
    },
    Upgrade {
        old_tier: QualityTier,
        new_tier: QualityTier,
        old_cf: i32,
        new_cf: i32,
        total_score: i32,
        reason: String,
    },
    Reject(RejectReason),
}

impl UpgradeDecision {
    pub fn is_accepted(&self) -> bool {
        matches!(self, UpgradeDecision::Accept { .. } | UpgradeDecision::Upgrade { .. })
    }

    pub fn total_score(&self) -> Option<i32> {
        match *self {
            UpgradeDecision::Accept { total_score, .. }
            | UpgradeDecision::Upgrade { total_score, .. } => Some(total_score),
            UpgradeDecision::Reject(_) => None,
        }
    }
}

/// Evaluates whether `candidate` should be grabbed as a new release or an upgrade
/// over `existing` under `profile` and `blocklist`.
pub fn evaluate_candidate(
    profile: &QualityProfile,
    blocklist: &Blocklist,
    existing: Option<&ExistingQuality>,
    raw_title: &str,
    info_hash: Option<InfoHashV1>,
    candidate: &ParsedRelease,
    seeders: Option<u32>,
    is_freeleech: bool,
) -> UpgradeDecision {
    if let Some(reason) =
        blocklist.is_blocked(info_hash, raw_title, candidate.release_group.as_deref())
    {
        return UpgradeDecision::Reject(RejectReason::Blocklisted(reason));
    }

    if let Some(s) = seeders {
        if s < profile.min_seeders {
            return UpgradeDecision::Reject(RejectReason::InsufficientSeeders);
        }
    }

    let (tier, cf_score, total_score) = profile.total_score(candidate, is_freeleech);
    if !profile.allowed.contains(&tier) {
        return UpgradeDecision::Reject(RejectReason::DisallowedQuality);
    }

    if cf_score < profile.min_custom_format_score {
        return UpgradeDecision::Reject(RejectReason::BelowMinCustomFormatScore);
    }

    let Some(cur) = existing else {
        return UpgradeDecision::Accept {
            tier,
            cf_score,
            total_score,
            reason: format!("new {} (CF {})", tier.as_str(), cf_score),
        };
    };

    if !profile.upgrade_allowed {
        return UpgradeDecision::Reject(RejectReason::UpgradesDisabled);
    }

    // PROPER/REPACK of the same tier is always a valid upgrade.
    if tier == cur.tier && candidate.base.proper > cur.proper {
        return UpgradeDecision::Upgrade {
            old_tier: cur.tier,
            new_tier: tier,
            old_cf: cur.cf_score,
            new_cf: cf_score,
            total_score,
            reason: format!("PROPER/REPACK upgrade for {}", tier.as_str()),
        };
    }

    let tier_cutoff_met = cur.tier >= profile.cutoff;
    let cf_cutoff_met = cur.cf_score >= profile.upgrade_until_cf_score;
    if tier_cutoff_met && cf_cutoff_met {
        return UpgradeDecision::Reject(RejectReason::CutoffMet);
    }

    // Upgrade if tier is strictly higher (and existing tier hasn't met cutoff),
    // OR same/higher tier with strictly higher custom format score (below CF cutoff).
    if !tier_cutoff_met && tier > cur.tier {
        return UpgradeDecision::Upgrade {
            old_tier: cur.tier,
            new_tier: tier,
            old_cf: cur.cf_score,
            new_cf: cf_score,
            total_score,
            reason: format!("tier upgrade {} -> {}", cur.tier.as_str(), tier.as_str()),
        };
    }

    if tier >= cur.tier && !cf_cutoff_met && cf_score > cur.cf_score {
        return UpgradeDecision::Upgrade {
            old_tier: cur.tier,
            new_tier: tier,
            old_cf: cur.cf_score,
            new_cf: cf_score,
            total_score,
            reason: format!(
                "custom format upgrade {} ({} -> {})",
                tier.as_str(),
                cur.cf_score,
                cf_score
            ),
        };
    }

    UpgradeDecision::Reject(RejectReason::NotBetterThanExisting)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::release_parser::parse_arr_release;

    #[test]
    fn custom_format_scoring_and_cutoff_upgrades() {
        let profile = QualityProfile::uhd_2160p_dv();
        let blocklist = Blocklist::new();

        // Initial 1080p WEB-DL grab is accepted.
        let r1 = parse_arr_release("Dune.Part.Two.2024.1080p.WEB-DL.DDP5.1.H.264-GRP");
        let d1 = evaluate_candidate(&profile, &blocklist, None, "r1", None, &r1, Some(50), false);
        assert!(matches!(
            d1,
            UpgradeDecision::Accept {
                tier: QualityTier::WebDl1080p,
                ..
            }
        ));

        // 2160p Remux with DV + HDR10 + Atmos upgrades over 1080p WEB-DL.
        let existing = ExistingQuality {
            tier: QualityTier::WebDl1080p,
            cf_score: 0,
            proper: 0,
        };
        let r2 = parse_arr_release(
            "Dune.Part.Two.2024.2160p.BluRay.REMUX.DV.HDR10.TrueHD.Atmos.7.1.HEVC-FraMeSToR",
        );
        let d2 = evaluate_candidate(
            &profile,
            &blocklist,
            Some(&existing),
            "r2",
            None,
            &r2,
            Some(25),
            false,
        );
        match d2 {
            UpgradeDecision::Upgrade {
                old_tier,
                new_tier,
                new_cf,
                ..
            } => {
                assert_eq!(old_tier, QualityTier::WebDl1080p);
                assert_eq!(new_tier, QualityTier::Remux2160p);
                assert_eq!(new_cf, 800); // DV+HDR10 (500) + Atmos (300)
            }
            other => panic!("expected upgrade, got {:?}", other),
        }

        // Once both tier cutoff and CF cutoff are met, further upgrades are rejected.
        let maxed = ExistingQuality {
            tier: QualityTier::Remux2160p,
            cf_score: 2000,
            proper: 0,
        };
        let d3 = evaluate_candidate(
            &profile,
            &blocklist,
            Some(&maxed),
            "r2",
            None,
            &r2,
            Some(25),
            false,
        );
        assert_eq!(d3, UpgradeDecision::Reject(RejectReason::CutoffMet));
    }

    #[test]
    fn blocklist_and_hardcoded_subs_rejection() {
        let profile = QualityProfile::hd_1080p();
        let mut blocklist = Blocklist::new();
        let bad_hash = InfoHashV1([0xde; 20]);
        blocklist.block_hash(bad_hash, BlockReason::FakeRelease, 1_000);
        blocklist.block_group("BadGrp", BlockReason::BadQuality, 1_000);

        let r_hash = parse_arr_release("Movie.2025.1080p.WEB-DL.x264-GoodGrp");
        assert_eq!(
            evaluate_candidate(
                &profile,
                &blocklist,
                None,
                "Movie.2025.1080p.WEB-DL.x264-GoodGrp",
                Some(bad_hash),
                &r_hash,
                Some(10),
                false,
            ),
            UpgradeDecision::Reject(RejectReason::Blocklisted(BlockReason::FakeRelease))
        );

        let r_grp = parse_arr_release("Movie.2025.1080p.WEB-DL.x264-BadGrp");
        assert_eq!(
            evaluate_candidate(
                &profile,
                &blocklist,
                None,
                "Movie.2025.1080p.WEB-DL.x264-BadGrp",
                None,
                &r_grp,
                Some(10),
                false,
            ),
            UpgradeDecision::Reject(RejectReason::Blocklisted(BlockReason::BadQuality))
        );

        // Hardcoded subs drops CF score to -1000 < min_custom_format_score (0).
        let r_hc = parse_arr_release("Movie.2025.1080p.WEB-DL.HC.x264-GoodGrp");
        assert_eq!(
            evaluate_candidate(
                &profile,
                &blocklist,
                None,
                "Movie.2025.1080p.WEB-DL.HC.x264-GoodGrp",
                None,
                &r_hc,
                Some(10),
                false,
            ),
            UpgradeDecision::Reject(RejectReason::BelowMinCustomFormatScore)
        );
    }
}
