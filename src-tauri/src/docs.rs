use calamine::{open_workbook_auto, Reader};
use quick_xml::events::Event;
use quick_xml::Reader as XmlReader;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use zip::ZipArchive;

use crate::db::StoredDocWithChunks;

#[derive(Debug, Clone)]
pub struct ParsedDocument {
    pub file_name: String,
    pub file_type: String,
    pub text: String,
    pub chunks: Vec<String>,
}

/// Extract text from PDF, DOCX, XLSX/XLS/ODS, or plain text/code files and split into chunks.
pub fn parse_document_file(path: &Path, chunk_size_chars: usize) -> Result<ParsedDocument, String> {
    if !path.exists() {
        return Err(format!("Không tìm thấy tệp: {}", path.display()));
    }

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("document")
        .to_string();

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let text = match ext.as_str() {
        "pdf" => extract_pdf(path)?,
        "docx" => extract_docx(path)?,
        "xlsx" | "xls" | "ods" | "xlsm" => extract_spreadsheet(path)?,
        _ => extract_plain_text(path)?,
    };

    let cleaned = normalize_whitespace(&text);
    if cleaned.is_empty() {
        return Err(format!(
            "Không trích xuất được nội dung văn bản từ '{}'. Nếu đây là PDF dạng ảnh scan, hãy chụp ảnh trang đó rồi dán (Ctrl+V) vào khung chat để Qwen3-VL đọc trực tiếp!",
            file_name
        ));
    }

    let chunk_size = chunk_size_chars.clamp(400, 6000);
    let overlap = (chunk_size / 8).clamp(80, 300);
    let chunks = chunk_text(&cleaned, chunk_size, overlap);

    Ok(ParsedDocument {
        file_name,
        file_type: if ext.is_empty() { "txt".into() } else { ext },
        text: cleaned,
        chunks,
    })
}

fn extract_plain_text(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Lỗi đọc tệp văn bản: {e}"))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn extract_pdf(path: &Path) -> Result<String, String> {
    pdf_extract::extract_text(path).map_err(|e| {
        format!(
            "Không thể giải mã PDF ({e}). Nếu file PDF có mật khẩu hoặc là ảnh scan, hãy chụp ảnh/gỡ mật khẩu trước."
        )
    })
}

fn extract_docx(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("Không thể mở file DOCX: {e}"))?;
    let mut archive = ZipArchive::new(file).map_err(|e| format!("File DOCX không hợp lệ: {e}"))?;

    let mut xml_content = String::new();
    {
        let mut doc_xml = archive
            .by_name("word/document.xml")
            .map_err(|_| "Không tìm thấy word/document.xml bên trong file DOCX".to_string())?;
        doc_xml
            .read_to_string(&mut xml_content)
            .map_err(|e| format!("Lỗi đọc XML trong DOCX: {e}"))?;
    }

    extract_text_from_docx_xml(&xml_content)
}

pub fn extract_text_from_docx_xml(xml: &str) -> Result<String, String> {
    let mut reader = XmlReader::from_str(xml);
    reader.config_mut().trim_text(false);

    let mut out = String::new();
    let mut in_text_node = false;
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => {
                let name = e.local_name();
                if name.as_ref() == b"t" {
                    in_text_node = true;
                } else if name.as_ref() == b"tab" {
                    out.push('\t');
                } else if name.as_ref() == b"br" || name.as_ref() == b"cr" {
                    out.push('\n');
                }
            }
            Ok(Event::Empty(ref e)) => {
                let name = e.local_name();
                if name.as_ref() == b"tab" {
                    out.push('\t');
                } else if name.as_ref() == b"br" || name.as_ref() == b"cr" {
                    out.push('\n');
                }
            }
            Ok(Event::Text(e)) => {
                if in_text_node {
                    if let Ok(unescaped) = e.unescape() {
                        out.push_str(&unescaped);
                    }
                }
            }
            Ok(Event::End(ref e)) => {
                let name = e.local_name();
                if name.as_ref() == b"t" {
                    in_text_node = false;
                } else if name.as_ref() == b"p" {
                    out.push('\n');
                } else if name.as_ref() == b"tc" {
                    out.push_str(" | ");
                } else if name.as_ref() == b"tr" {
                    out.push('\n');
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => return Err(format!("Lỗi phân tích XML của DOCX: {e}")),
            _ => {}
        }
        buf.clear();
    }

    Ok(out)
}

fn extract_spreadsheet(path: &Path) -> Result<String, String> {
    let mut workbook = open_workbook_auto(path)
        .map_err(|e| format!("Không thể mở file bảng tính (XLSX/XLS/ODS): {e}"))?;

    let sheet_names = workbook.sheet_names().to_vec();
    let mut out = String::new();

    for name in sheet_names {
        if let Ok(range) = workbook.worksheet_range(&name) {
            out.push_str(&format!("### Sheet: {}\n", name));
            let mut row_count = 0usize;
            for row in range.rows() {
                let cells: Vec<String> = row
                    .iter()
                    .map(|c| c.to_string().trim().replace('\n', " "))
                    .collect();
                if cells.iter().all(|c| c.is_empty()) {
                    continue;
                }
                out.push_str(&cells.join(" | "));
                out.push('\n');
                row_count += 1;
                if row_count >= 2000 {
                    out.push_str("...(đã cắt bớt sau 2000 dòng để tiết kiệm bộ nhớ)...\n");
                    break;
                }
            }
            out.push('\n');
        }
    }

    Ok(out)
}

fn normalize_whitespace(input: &str) -> String {
    let mut lines = Vec::new();
    let mut blank_streak = 0usize;
    for raw in input.replace("\r\n", "\n").replace('\r', "\n").lines() {
        let trimmed = raw.trim_end();
        if trimmed.trim().is_empty() {
            blank_streak += 1;
            if blank_streak <= 1 {
                lines.push(String::new());
            }
        } else {
            blank_streak = 0;
            lines.push(trimmed.to_string());
        }
    }
    lines.join("\n").trim().to_string()
}

/// Split UTF-8 text cleanly along paragraph/line/character boundaries with overlap.
pub fn chunk_text(text: &str, max_chars: usize, overlap_chars: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return vec![];
    }
    if chars.len() <= max_chars {
        return vec![text.to_string()];
    }

    let mut chunks = Vec::new();
    let mut start = 0usize;
    let total = chars.len();

    while start < total {
        let hard_end = (start + max_chars).min(total);
        let mut end = hard_end;

        // Try to break at a newline or space in the last 25% of the window
        if hard_end < total {
            let search_floor = start + (max_chars * 3) / 4;
            let mut found_break = None;
            for i in (search_floor..hard_end).rev() {
                if chars[i] == '\n' {
                    found_break = Some(i + 1);
                    break;
                }
            }
            if found_break.is_none() {
                for i in (search_floor..hard_end).rev() {
                    if chars[i].is_whitespace() {
                        found_break = Some(i + 1);
                        break;
                    }
                }
            }
            if let Some(pos) = found_break {
                end = pos;
            }
        }

        let piece: String = chars[start..end].iter().collect();
        let trimmed = piece.trim();
        if !trimmed.is_empty() {
            chunks.push(trimmed.to_string());
        }

        if end >= total {
            break;
        }
        let step_back = overlap_chars.min(end.saturating_sub(start) / 2);
        start = end.saturating_sub(step_back);
    }

    chunks
}

fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|tok| tok.chars().count() >= 2)
        .map(|s| s.to_string())
        .collect()
}

/// Build a compact context block from attached conversation documents.
/// If total size is small (<= 10,000 chars), include all chunks directly.
/// Otherwise rank chunks by keyword relevance + TF/IDF overlap so local 8B models stay fast and within VRAM.
pub fn build_document_context(
    docs: &[StoredDocWithChunks],
    query: &str,
    max_chunks: usize,
) -> Option<String> {
    if docs.is_empty() {
        return None;
    }

    let total_chars: usize = docs.iter().map(|d| d.meta.char_count).sum();
    let total_chunks: usize = docs.iter().map(|d| d.chunks.len()).sum();

    if total_chunks == 0 {
        return None;
    }

    let mut selected: Vec<(String, usize, String)> = Vec::new();

    if total_chars <= 10_000 && total_chunks <= max_chunks.max(8) {
        for doc in docs {
            for (idx, chunk) in doc.chunks.iter().enumerate() {
                selected.push((doc.meta.file_name.clone(), idx + 1, chunk.clone()));
            }
        }
    } else {
        // Compute document frequency across all chunks for lightweight BM25-like scoring
        let query_tokens: HashSet<String> = tokenize(query).into_iter().collect();
        let mut df: HashMap<String, usize> = HashMap::new();
        let mut chunk_entries: Vec<(String, usize, &String, HashMap<String, usize>)> = Vec::new();

        for doc in docs {
            for (idx, chunk) in doc.chunks.iter().enumerate() {
                let mut tf: HashMap<String, usize> = HashMap::new();
                for tok in tokenize(chunk) {
                    *tf.entry(tok).or_insert(0) += 1;
                }
                for tok in tf.keys() {
                    *df.entry(tok.clone()).or_insert(0) += 1;
                }
                chunk_entries.push((doc.meta.file_name.clone(), idx + 1, chunk, tf));
            }
        }

        let n = chunk_entries.len().max(1) as f64;
        let mut scored: Vec<(f64, usize, String, usize, String)> = chunk_entries
            .into_iter()
            .enumerate()
            .map(|(order, (fname, cidx, chunk, tf))| {
                let mut score = 0.0_f64;
                if query_tokens.is_empty() {
                    // For generic queries like "tóm tắt", favor early chunks
                    score = 1.0 / (cidx as f64);
                } else {
                    for qt in &query_tokens {
                        if let Some(&freq) = tf.get(qt) {
                            let doc_freq = *df.get(qt).unwrap_or(&1) as f64;
                            let idf = ((n + 1.0) / (doc_freq + 0.5)).ln() + 1.0;
                            score += (1.0 + (freq as f64).ln()) * idf;
                        }
                    }
                    // Tiny bonus for chunk 1 (titles/headers)
                    if cidx == 1 {
                        score += 0.15;
                    }
                }
                (score, order, fname, cidx, chunk.clone())
            })
            .collect();

        scored.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });

        let take_n = max_chunks.max(1).min(scored.len());
        let mut top: Vec<_> = scored.into_iter().take(take_n).collect();
        // Restore natural document order for readability
        top.sort_by_key(|item| item.1);

        for (_, _, fname, cidx, chunk) in top {
            selected.push((fname, cidx, chunk));
        }
    }

    let mut out = String::from(
        "=== TÀI LIỆU ĐÍNH KÈM TRONG CUỘC TRÒ CHUYỆN ===\nHãy dựa vào các đoạn trích dưới đây để trả lời chính xác câu hỏi của người dùng:\n\n",
    );
    for (fname, cidx, chunk) in selected {
        out.push_str(&format!("[Tệp: {} — Đoạn #{}]\n{}\n\n", fname, cidx, chunk));
    }
    out.push_str("=== HẾT TÀI LIỆU ===\n");
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::AttachedDoc;

    #[test]
    fn test_docx_xml_extraction() {
        let sample = r#"
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
              <w:body>
                <w:p><w:r><w:t>Hợp đồng thuê nhà</w:t></w:r></w:p>
                <w:p><w:r><w:t>Giá thuê:</w:t><w:tab/><w:t>12.000.000 VNĐ/tháng</w:t></w:r></w:p>
              </w:body>
            </w:document>
        "#;
        let text = extract_text_from_docx_xml(sample).expect("parse docx xml");
        assert!(text.contains("Hợp đồng thuê nhà"));
        assert!(text.contains("12.000.000 VNĐ/tháng"));
    }

    #[test]
    fn test_chunking_and_retrieval() {
        let long_text = (0..10)
            .map(|i| {
                if i == 7 {
                    format!("Đoạn {i}: Chính sách hoàn tiền trong vòng 30 ngày cho khách hàng VIP.\n")
                } else {
                    format!("Đoạn {i}: Nội dung mô tả chung về sản phẩm và hướng dẫn cài đặt phần mềm.\n")
                }
            })
            .collect::<String>();

        let chunks = chunk_text(&long_text, 120, 20);
        assert!(chunks.len() >= 4);

        let stored = vec![StoredDocWithChunks {
            meta: AttachedDoc {
                id: "1".into(),
                conversation_id: "c1".into(),
                file_name: "chinh_sach.docx".into(),
                file_path: "/tmp/chinh_sach.docx".into(),
                file_type: "docx".into(),
                char_count: 25_000, // force ranked retrieval
                chunk_count: chunks.len(),
                created_at: "2026-01-01".into(),
            },
            chunks,
        }];

        let ctx = build_document_context(&stored, "chính sách hoàn tiền VIP", 2)
            .expect("should build context");
        assert!(ctx.contains("hoàn tiền trong vòng 30 ngày"));
        assert!(ctx.contains("chinh_sach.docx"));
    }
}
