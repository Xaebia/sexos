//! Common document metadata and export target descriptors.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// High-level document class shared across SexOS apps and shell integrations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DocumentKind {
    Text,
    RichText,
    Spreadsheet,
    Presentation,
    Vector,
    Raster,
    AudioProject,
    VideoTimeline,
    Scene3D,
    Archive,
    Custom,
}

/// Canonical metadata for an open or persisted document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocumentMetadata {
    /// Application or VFS-assigned document identifier (0 if unsaved/ephemeral).
    pub id: u64,
    /// Human-readable document title.
    pub title: String,
    /// Document family.
    pub kind: DocumentKind,
    /// Canonical MIME type (e.g. `"text/plain"`, `"application/vnd.sexos.quil"`).
    pub mime_type: String,
    /// Backing path if saved to storage.
    pub path: Option<String>,
    /// Optional author display name.
    pub author: Option<String>,
    /// Creation timestamp (milliseconds since Unix epoch, 0 if unknown).
    pub created_ms: u64,
    /// Last modification timestamp (milliseconds since Unix epoch).
    pub modified_ms: u64,
    /// Monotonic document revision counter.
    pub revision: u64,
    /// Whether the document is opened read-only.
    pub read_only: bool,
    /// Free-form user/app tags.
    pub tags: Vec<String>,
}

impl DocumentMetadata {
    /// Construct metadata for a new unsaved document.
    pub fn new(
        title: impl Into<String>,
        kind: DocumentKind,
        mime_type: impl Into<String>,
    ) -> Self {
        Self {
            id: 0,
            title: title.into(),
            kind,
            mime_type: mime_type.into(),
            path: None,
            author: None,
            created_ms: 0,
            modified_ms: 0,
            revision: 0,
            read_only: false,
            tags: Vec::new(),
        }
    }

    pub fn with_path(mut self, path: impl Into<String>) -> Self {
        self.path = Some(path.into());
        self
    }

    pub fn with_author(mut self, author: impl Into<String>) -> Self {
        self.author = Some(author.into());
        self
    }

    /// Record a modification at `now_ms`, advancing `revision`.
    pub fn touch(&mut self, now_ms: u64) {
        if self.created_ms == 0 {
            self.created_ms = now_ms;
        }
        self.modified_ms = now_ms;
        self.revision = self.revision.saturating_add(1);
    }

    /// Window-bar display title with optional dirty marker (`"*"`) and read-only tag.
    pub fn display_title(&self, dirty: bool) -> String {
        let base = if self.title.is_empty() {
            "Untitled"
        } else {
            self.title.as_str()
        };
        match (dirty, self.read_only) {
            (true, true) => format!("{base}* [Read-Only]"),
            (true, false) => format!("{base}*"),
            (false, true) => format!("{base} [Read-Only]"),
            (false, false) => String::from(base),
        }
    }
}

/// Target format for exporting a document.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ExportFormat {
    Native,
    Pdf,
    Png,
    Jpeg,
    Webp,
    Svg,
    Markdown,
    PlainText,
    Html,
    Csv,
    Json,
    Wav,
    Flac,
    Mp4,
    Gltf,
    Custom(String),
}

impl ExportFormat {
    /// Default file extension (without leading dot).
    pub fn extension(&self) -> &str {
        match self {
            Self::Native => "sdoc",
            Self::Pdf => "pdf",
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Webp => "webp",
            Self::Svg => "svg",
            Self::Markdown => "md",
            Self::PlainText => "txt",
            Self::Html => "html",
            Self::Csv => "csv",
            Self::Json => "json",
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Mp4 => "mp4",
            Self::Gltf => "gltf",
            Self::Custom(ext) => ext.as_str(),
        }
    }

    /// Canonical MIME type for this export format.
    pub fn mime_type(&self) -> &str {
        match self {
            Self::Native => "application/octet-stream",
            Self::Pdf => "application/pdf",
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Webp => "image/webp",
            Self::Svg => "image/svg+xml",
            Self::Markdown => "text/markdown",
            Self::PlainText => "text/plain",
            Self::Html => "text/html",
            Self::Csv => "text/csv",
            Self::Json => "application/json",
            Self::Wav => "audio/wav",
            Self::Flac => "audio/flac",
            Self::Mp4 => "video/mp4",
            Self::Gltf => "model/gltf+json",
            Self::Custom(_) => "application/octet-stream",
        }
    }
}

/// Output color space for visual/print exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColorSpace {
    Srgb,
    DisplayP3,
    LinearRec2020,
}

/// Validation failures for [`ExportTarget::validate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportValidationError {
    EmptyDestination,
    PathTraversal,
    InvalidQuality,
    ZeroDpi,
    EmptyCustomExtension,
}

/// Descriptor specifying where and how to export a document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportTarget {
    pub format: ExportFormat,
    pub destination: String,
    /// Optional lossy quality setting in `0..=100`.
    pub quality: Option<u8>,
    /// Optional rasterization DPI (must be > 0 when set).
    pub dpi: Option<u16>,
    /// Optional output color space.
    pub color_space: Option<ColorSpace>,
    /// Whether to embed [`DocumentMetadata`] in the exported file.
    pub include_metadata: bool,
    /// Whether an existing file at `destination` may be overwritten.
    pub overwrite: bool,
}

impl ExportTarget {
    /// Construct a default export target for `format` and `destination`.
    pub fn new(format: ExportFormat, destination: impl Into<String>) -> Self {
        Self {
            format,
            destination: destination.into(),
            quality: None,
            dpi: None,
            color_space: None,
            include_metadata: true,
            overwrite: false,
        }
    }

    /// Validate destination path safety and numeric parameters before export.
    pub fn validate(&self) -> Result<(), ExportValidationError> {
        if self.destination.trim().is_empty() {
            return Err(ExportValidationError::EmptyDestination);
        }
        if self
            .destination
            .split(['/', '\\'])
            .any(|seg| seg == "..")
        {
            return Err(ExportValidationError::PathTraversal);
        }
        if let Some(q) = self.quality {
            if q > 100 {
                return Err(ExportValidationError::InvalidQuality);
            }
        }
        if let Some(dpi) = self.dpi {
            if dpi == 0 {
                return Err(ExportValidationError::ZeroDpi);
            }
        }
        if let ExportFormat::Custom(ref ext) = self.format {
            if ext.trim().is_empty() {
                return Err(ExportValidationError::EmptyCustomExtension);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_touch_and_display_title() {
        let mut meta = DocumentMetadata::new("Quarterly Report", DocumentKind::RichText, "text/rtf")
            .with_path("/home/docs/q4.rtf")
            .with_author("Andreas");
        assert_eq!(meta.display_title(false), "Quarterly Report");
        assert_eq!(meta.display_title(true), "Quarterly Report*");

        meta.read_only = true;
        assert_eq!(meta.display_title(false), "Quarterly Report [Read-Only]");
        assert_eq!(meta.display_title(true), "Quarterly Report* [Read-Only]");

        meta.touch(1_700_000_000_000);
        assert_eq!(meta.created_ms, 1_700_000_000_000);
        assert_eq!(meta.modified_ms, 1_700_000_000_000);
        assert_eq!(meta.revision, 1);

        meta.touch(1_700_000_005_000);
        assert_eq!(meta.created_ms, 1_700_000_000_000);
        assert_eq!(meta.modified_ms, 1_700_000_005_000);
        assert_eq!(meta.revision, 2);
    }

    #[test]
    fn export_target_validation() {
        let mut target = ExportTarget::new(ExportFormat::Pdf, "/home/out/report.pdf");
        target.dpi = Some(300);
        target.color_space = Some(ColorSpace::DisplayP3);
        assert_eq!(target.validate(), Ok(()));
        assert_eq!(target.format.extension(), "pdf");
        assert_eq!(target.format.mime_type(), "application/pdf");

        let bad_empty = ExportTarget::new(ExportFormat::Png, "   ");
        assert_eq!(
            bad_empty.validate(),
            Err(ExportValidationError::EmptyDestination)
        );

        let bad_traversal = ExportTarget::new(ExportFormat::Png, "/home/../etc/passwd");
        assert_eq!(
            bad_traversal.validate(),
            Err(ExportValidationError::PathTraversal)
        );

        let mut bad_quality = ExportTarget::new(ExportFormat::Jpeg, "/home/a.jpg");
        bad_quality.quality = Some(101);
        assert_eq!(
            bad_quality.validate(),
            Err(ExportValidationError::InvalidQuality)
        );

        let mut bad_dpi = ExportTarget::new(ExportFormat::Png, "/home/a.png");
        bad_dpi.dpi = Some(0);
        assert_eq!(bad_dpi.validate(), Err(ExportValidationError::ZeroDpi));

        let bad_custom = ExportTarget::new(ExportFormat::Custom(String::new()), "/home/a.bin");
        assert_eq!(
            bad_custom.validate(),
            Err(ExportValidationError::EmptyCustomExtension)
        );
    }
}
