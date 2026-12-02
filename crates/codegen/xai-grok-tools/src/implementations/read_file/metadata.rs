//! Magic-byte metadata inspection shared by read tools.

/// Metadata extracted from file bytes via magic-byte inspection.
#[derive(Debug, Clone)]
pub struct FileMetadata {
    pub size: usize,
    pub mime_type: String,
}

impl FileMetadata {
    pub fn is_image(&self) -> bool {
        self.mime_type.starts_with("image/")
    }

    pub fn is_pdf(&self) -> bool {
        self.mime_type == "application/pdf"
    }
}

const PDF_MAGIC: &[u8; 5] = b"%PDF-";

pub(crate) fn is_pdf_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 5 && bytes[..5] == *PDF_MAGIC
}

/// Maximum raw file size (20 MiB -> ~26.7 MiB base64) for inline audio, video,
/// and binary document reads so payloads fit inside the 50 MiB request ceiling.
pub const MAX_MEDIA_READ_BYTES: usize = 20 * 1024 * 1024;

/// Normalize common media MIME aliases to canonical Gemini-compatible values.
fn normalize_media_mime(mime: &str) -> String {
    match mime.to_ascii_lowercase().as_str() {
        "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => "audio/wav".to_owned(),
        "audio/mp4" | "audio/x-m4a" => "audio/m4a".to_owned(),
        "audio/x-flac" => "audio/flac".to_owned(),
        "audio/x-aiff" => "audio/aiff".to_owned(),
        "audio/x-aac" => "audio/aac".to_owned(),
        "audio/x-mpeg" => "audio/mpeg".to_owned(),
        "video/quicktime" => "video/mov".to_owned(),
        "video/x-msvideo" => "video/avi".to_owned(),
        "video/x-ms-wmv" => "video/wmv".to_owned(),
        other => other.to_owned(),
    }
}

/// Detect whether a non-image, non-PDF, non-PPTX file is a supported audio,
/// video, or binary Office/OpenDocument media file, returning its canonical
/// MIME type.
pub fn detect_media_mime(file_bytes: &[u8], extension: &str) -> Option<String> {
    let ext = extension.trim().trim_start_matches('.').to_ascii_lowercase();
    // Extension check first for container formats where magic-byte sniffing
    // returns generic `application/zip` or ambiguous `video/mp4` (e.g. `.m4a`).
    match ext.as_str() {
        // Audio
        "wav" => return Some("audio/wav".to_owned()),
        "mp3" => return Some("audio/mpeg".to_owned()),
        "aiff" | "aif" => return Some("audio/aiff".to_owned()),
        "aac" => return Some("audio/aac".to_owned()),
        "ogg" | "oga" => return Some("audio/ogg".to_owned()),
        "flac" => return Some("audio/flac".to_owned()),
        "m4a" => return Some("audio/m4a".to_owned()),
        "opus" => return Some("audio/opus".to_owned()),
        "weba" => return Some("audio/webm".to_owned()),
        // Video
        "mp4" | "m4v" => return Some("video/mp4".to_owned()),
        "mpeg" => return Some("video/mpeg".to_owned()),
        "mpg" => return Some("video/mpg".to_owned()),
        "mov" => return Some("video/mov".to_owned()),
        "avi" => return Some("video/avi".to_owned()),
        "flv" => return Some("video/x-flv".to_owned()),
        "webm" => return Some("video/webm".to_owned()),
        "wmv" => return Some("video/wmv".to_owned()),
        "3gp" | "3gpp" => return Some("video/3gpp".to_owned()),
        // Binary Office / OpenDocument formats (PPTX has dedicated text extraction).
        "docx" => {
            return Some(
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document".to_owned(),
            );
        }
        "doc" => return Some("application/msword".to_owned()),
        "dotx" => {
            return Some(
                "application/vnd.openxmlformats-officedocument.wordprocessingml.template".to_owned(),
            );
        }
        "odt" => return Some("application/vnd.oasis.opendocument.text".to_owned()),
        "xlsx" => {
            return Some(
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet".to_owned(),
            );
        }
        "xls" => return Some("application/vnd.ms-excel".to_owned()),
        "ods" => return Some("application/vnd.oasis.opendocument.spreadsheet".to_owned()),
        "ppt" => return Some("application/vnd.ms-powerpoint".to_owned()),
        "odp" => return Some("application/vnd.oasis.opendocument.presentation".to_owned()),
        _ => {}
    }

    if let Ok(meta) = bytes_to_metadata(file_bytes)
        && (meta.mime_type.starts_with("audio/") || meta.mime_type.starts_with("video/"))
    {
        return Some(normalize_media_mime(&meta.mime_type));
    }

    None
}

/// Infer file metadata (MIME type, extension) from raw bytes using magic-byte inspection.
pub fn bytes_to_metadata(file_bytes: &[u8]) -> Result<FileMetadata, xai_tool_runtime::ToolError> {
    let size = file_bytes.len();
    let data = infer::get(file_bytes).ok_or_else(|| {
        xai_tool_runtime::ToolError::invalid_arguments("failed to infer file type from magic bytes")
    })?;

    Ok(FileMetadata {
        size,
        mime_type: data.mime_type().to_string(),
    })
}

/// 1×1 PNG whose `IDAT` payload contains the literal `<svg` bytes (CRC-valid).
#[cfg(test)]
pub(crate) fn png_with_svg_bytes_in_idat() -> Vec<u8> {
    vec![
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1f,
        0x15, 0xc4, 0x89, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x78, 0x78, 0x78, 0x78,
        0x3c, 0x73, 0x76, 0x67, 0x59, 0x59, 0x59, 0x59, 0xd7, 0xd3, 0x95, 0x4d, 0x00, 0x00, 0x00,
        0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_pdf_magic_valid() {
        assert!(is_pdf_magic(b"%PDF-1.7 rest of file"));
        assert!(is_pdf_magic(b"%PDF-2.0"));
    }

    #[test]
    fn is_pdf_magic_invalid() {
        assert!(!is_pdf_magic(b"not a pdf"));
        assert!(!is_pdf_magic(b"%PD"));
        assert!(!is_pdf_magic(b""));
    }

    #[test]
    fn file_metadata_is_pdf() {
        let meta = FileMetadata {
            size: 100,
            mime_type: "application/pdf".to_string(),
        };
        assert!(meta.is_pdf());
        assert!(!meta.is_image());
    }

    #[test]
    fn file_metadata_image_is_not_pdf() {
        let meta = FileMetadata {
            size: 100,
            mime_type: "image/png".to_string(),
        };
        assert!(!meta.is_pdf());
        assert!(meta.is_image());
    }

    #[test]
    fn metadata_is_image_and_is_pdf_are_exclusive() {
        let pdf_meta = FileMetadata {
            size: 0,
            mime_type: "application/pdf".to_string(),
        };
        assert!(pdf_meta.is_pdf());
        assert!(!pdf_meta.is_image());

        let img_meta = FileMetadata {
            size: 0,
            mime_type: "image/jpeg".to_string(),
        };
        assert!(img_meta.is_image());
        assert!(!img_meta.is_pdf());
    }
}
