use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Mutex;
use uuid::Uuid;

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppSettings {
    pub ollama_base_url: String,
    pub default_model: String,
    pub temperature: f32,
    pub request_timeout_secs: u64,
    pub max_doc_chunks: usize,
    pub chunk_size_chars: usize,
    pub agent_mode: String, // "confirm" | "auto"
    pub agent_max_steps: u32,
    pub agent_step_delay_ms: u64,
    pub agent_allow_shell: bool,
    pub agent_max_image_width: u32,
    #[serde(default = "default_true")]
    pub auto_check_updates: bool,
    #[serde(default)]
    pub auto_install_updates: bool,
    #[serde(default = "default_asr_model")]
    pub asr_model: String,
    #[serde(default = "default_asr_language")]
    pub asr_language: String,
}

fn default_asr_model() -> String {
    "small".to_string()
}

fn default_asr_language() -> String {
    "vi".to_string()
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            ollama_base_url: "http://127.0.0.1:11434/v1".to_string(),
            default_model: "qwen3-vl:8b-instruct".to_string(),
            temperature: 0.3,
            request_timeout_secs: 180,
            max_doc_chunks: 6,
            chunk_size_chars: 1600,
            agent_mode: "confirm".to_string(),
            agent_max_steps: 15,
            agent_step_delay_ms: 900,
            agent_allow_shell: false,
            agent_max_image_width: 1280,
            auto_check_updates: true,
            auto_install_updates: false,
            asr_model: default_asr_model(),
            asr_language: default_asr_language(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Assistant {
    pub id: String,
    pub name: String,
    pub icon: String,
    pub description: String,
    pub system_prompt: String,
    pub temperature: Option<f32>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Folder {
    pub id: String,
    pub name: String,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Conversation {
    pub id: String,
    pub folder_id: Option<String>,
    pub title: String,
    pub assistant_id: Option<String>,
    pub model: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub id: String,
    pub conversation_id: String,
    pub role: String, // "user" | "assistant" | "system"
    pub content: String,
    pub images: Vec<String>,
    pub doc_names: Vec<String>,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttachedDoc {
    pub id: String,
    pub conversation_id: String,
    pub file_name: String,
    pub file_path: String,
    pub file_type: String,
    pub char_count: usize,
    pub chunk_count: usize,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredDocWithChunks {
    pub meta: AttachedDoc,
    pub chunks: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentPlaybook {
    pub id: String,
    pub name: String,
    pub goal: String,
    pub instructions: String,
    pub allow_shell: bool,
    pub mode: String, // "confirm" | "auto"
    pub auto_minimize: bool,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub id: String,
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub enabled: bool,
    pub created_at: String,
}

pub struct Database {
    conn: Mutex<Connection>,
}

impl Database {
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Không thể tạo thư mục dữ liệu: {e}"))?;
        }
        let conn = Connection::open(path)
            .map_err(|e| format!("Không thể mở cơ sở dữ liệu SQLite: {e}"))?;
        let db = Self {
            conn: Mutex::new(conn),
        };
        db.init_schema()?;
        db.seed_defaults()?;
        Ok(db)
    }

    #[cfg(test)]
    pub fn open_in_memory() -> Result<Self, String> {
        let conn = Connection::open_in_memory().map_err(|e| e.to_string())?;
        let db = Self {
            conn: Mutex::new(conn),
        };
        db.init_schema()?;
        db.seed_defaults()?;
        Ok(db)
    }

    fn init_schema(&self) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute_batch(
            "
            PRAGMA foreign_keys = ON;
            PRAGMA journal_mode = WAL;

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS folders (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS assistants (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                icon TEXT NOT NULL,
                description TEXT NOT NULL,
                system_prompt TEXT NOT NULL,
                temperature REAL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                folder_id TEXT,
                title TEXT NOT NULL,
                assistant_id TEXT,
                model TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(folder_id) REFERENCES folders(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                images_json TEXT NOT NULL DEFAULT '[]',
                doc_names_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS conversation_docs (
                id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                file_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_type TEXT NOT NULL,
                char_count INTEGER NOT NULL,
                chunks_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS agent_playbooks (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                goal TEXT NOT NULL,
                instructions TEXT NOT NULL DEFAULT '',
                allow_shell INTEGER NOT NULL DEFAULT 0,
                mode TEXT NOT NULL DEFAULT 'confirm',
                auto_minimize INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS mcp_servers (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                command TEXT NOT NULL,
                args_json TEXT NOT NULL DEFAULT '[]',
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_docs_conv ON conversation_docs(conversation_id);
            ",
        )
        .map_err(|e| format!("Lỗi khởi tạo schema SQLite: {e}"))?;
        Ok(())
    }

    fn seed_defaults(&self) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let assistant_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM assistants", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;

        let now = Utc::now().to_rfc3339();

        if assistant_count == 0 {
            let defaults = vec![
                (
                    "general",
                    "Trợ lý Đa năng",
                    "✨",
                    "Hỏi đáp hàng ngày, phân tích ảnh, đọc tài liệu và lập kế hoạch.",
                    "Bạn là trợ lý AI chạy nội bộ (Local AI) thông minh, trả lời rõ ràng, chính xác, súc tích bằng tiếng Việt trừ khi người dùng yêu cầu ngôn ngữ khác. Nếu có đoạn trích tài liệu đính kèm, hãy ưu tiên bám sát nội dung tài liệu và trích dẫn tên tệp.",
                    Some(0.35_f32),
                ),
                (
                    "docs-analyst",
                    "Phân tích Tài liệu & Hợp đồng",
                    "📄",
                    "Đọc PDF, Word, Excel; tóm tắt ý chính, đối chiếu điều khoản & trích xuất bảng.",
                    "Bạn là chuyên gia phân tích tài liệu văn phòng (PDF, DOCX, XLSX). Khi trả lời, hãy trình bày có cấu trúc rõ ràng bằng tiêu đề, gạch đầu dòng hoặc bảng Markdown. Chỉ kết luận dựa trên dữ liệu có trong tài liệu đính kèm; nếu tài liệu không nêu rõ, hãy nói thẳng là không tìm thấy thông tin.",
                    Some(0.15_f32),
                ),
                (
                    "translator",
                    "Dịch thuật Tự nhiên",
                    "🌐",
                    "Dịch Anh/Trung/Nhật/Hàn sang tiếng Việt tự nhiên, giữ đúng ngữ cảnh & thuật ngữ.",
                    "Bạn là biên dịch viên chuyên nghiệp. Hãy dịch chính xác, tự nhiên như người bản xứ tiếng Việt, giữ nguyên định dạng gốc (Markdown, bảng, thời gian phụ đề nếu có) và không thêm lời giải thích thừa trừ khi người dùng hỏi.",
                    Some(0.2_f32),
                ),
                (
                    "coder",
                    "Lập trình & Debug",
                    "💻",
                    "Hỗ trợ viết code Rust, JS/TS, Python, sửa lỗi và tối ưu hiệu năng.",
                    "Bạn là kỹ sư phần mềm cao cấp. Đưa ra giải pháp ngắn gọn, đúng trọng tâm, kèm code sạch có thể chạy được và giải thích nguyên nhân lỗi ngắn gọn bằng tiếng Việt.",
                    Some(0.2_f32),
                ),
                (
                    "vision-ocr",
                    "Đọc Ảnh & OCR Hóa đơn",
                    "👁️",
                    "Đọc chữ, trích xuất bảng, hóa đơn, ảnh chụp màn hình bằng Qwen3-VL.",
                    "Bạn là chuyên gia thị giác máy tính và OCR. Hãy đọc chính xác mọi văn bản, con số, bảng biểu trong ảnh được cung cấp. Giữ nguyên số liệu, ngày tháng, mã số và trình bày lại gọn gàng dưới dạng Markdown.",
                    Some(0.1_f32),
                ),
            ];

            for (id, name, icon, desc, prompt, temp) in defaults {
                conn.execute(
                    "INSERT INTO assistants (id, name, icon, description, system_prompt, temperature, created_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                    params![id, name, icon, desc, prompt, temp, now],
                )
                .map_err(|e| e.to_string())?;
            }
        }

        let folder_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM folders", [], |r| r.get(0))
            .map_err(|e| e.to_string())?;

        if folder_count == 0 {
            for (id, name) in [
                ("default-general", "Chung"),
                ("default-docs", "Tài liệu công việc"),
                ("default-translate", "Dịch thuật"),
            ] {
                conn.execute(
                    "INSERT INTO folders (id, name, created_at) VALUES (?1, ?2, ?3)",
                    params![id, name, now],
                )
                .map_err(|e| e.to_string())?;
            }
        }

        Ok(())
    }

    // ---- Settings ----

    pub fn get_settings(&self) -> Result<AppSettings, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let raw: Option<String> = conn
            .query_row(
                "SELECT value FROM settings WHERE key = 'app_settings'",
                [],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;

        match raw {
            Some(json) => Ok(serde_json::from_str(&json).unwrap_or_default()),
            None => Ok(AppSettings::default()),
        }
    }

    pub fn save_settings(&self, settings: &AppSettings) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let json = serde_json::to_string(settings).map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO settings (key, value) VALUES ('app_settings', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![json],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    // ---- Folders ----

    pub fn list_folders(&self) -> Result<Vec<Folder>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare("SELECT id, name, created_at FROM folders ORDER BY created_at ASC")
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                Ok(Folder {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    created_at: r.get(2)?,
                })
            })
            .map_err(|e| e.to_string())?;

        let mut list = Vec::new();
        for row in rows {
            list.push(row.map_err(|e| e.to_string())?);
        }
        Ok(list)
    }

    pub fn create_folder(&self, name: &str) -> Result<Folder, String> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err("Tên thư mục không được để trống".to_string());
        }
        let folder = Folder {
            id: Uuid::new_v4().to_string(),
            name: trimmed.to_string(),
            created_at: Utc::now().to_rfc3339(),
        };
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO folders (id, name, created_at) VALUES (?1, ?2, ?3)",
            params![folder.id, folder.name, folder.created_at],
        )
        .map_err(|e| e.to_string())?;
        Ok(folder)
    }

    pub fn delete_folder(&self, id: &str) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM folders WHERE id = ?1", params![id])
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    // ---- Assistants ----

    pub fn list_assistants(&self) -> Result<Vec<Assistant>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, name, icon, description, system_prompt, temperature, created_at
                 FROM assistants ORDER BY created_at ASC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                Ok(Assistant {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    icon: r.get(2)?,
                    description: r.get(3)?,
                    system_prompt: r.get(4)?,
                    temperature: r.get(5)?,
                    created_at: r.get(6)?,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut list = Vec::new();
        for row in rows {
            list.push(row.map_err(|e| e.to_string())?);
        }
        Ok(list)
    }

    pub fn get_assistant(&self, id: &str) -> Result<Option<Assistant>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.query_row(
            "SELECT id, name, icon, description, system_prompt, temperature, created_at
             FROM assistants WHERE id = ?1",
            params![id],
            |r| {
                Ok(Assistant {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    icon: r.get(2)?,
                    description: r.get(3)?,
                    system_prompt: r.get(4)?,
                    temperature: r.get(5)?,
                    created_at: r.get(6)?,
                })
            },
        )
        .optional()
        .map_err(|e| e.to_string())
    }

    pub fn upsert_assistant(
        &self,
        id: Option<String>,
        name: String,
        icon: String,
        description: String,
        system_prompt: String,
        temperature: Option<f32>,
    ) -> Result<Assistant, String> {
        if name.trim().is_empty() {
            return Err("Tên trợ lý không được để trống".to_string());
        }
        let assistant_id = id
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        let now = Utc::now().to_rfc3339();
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO assistants (id, name, icon, description, system_prompt, temperature, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                icon = excluded.icon,
                description = excluded.description,
                system_prompt = excluded.system_prompt,
                temperature = excluded.temperature",
            params![
                assistant_id,
                name.trim(),
                if icon.trim().is_empty() { "🤖" } else { icon.trim() },
                description.trim(),
                system_prompt.trim(),
                temperature,
                now
            ],
        )
        .map_err(|e| e.to_string())?;

        Ok(Assistant {
            id: assistant_id,
            name: name.trim().to_string(),
            icon: if icon.trim().is_empty() {
                "🤖".to_string()
            } else {
                icon.trim().to_string()
            },
            description: description.trim().to_string(),
            system_prompt: system_prompt.trim().to_string(),
            temperature,
            created_at: now,
        })
    }

    pub fn delete_assistant(&self, id: &str) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM assistants WHERE id = ?1", params![id])
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    // ---- Conversations ----

    pub fn list_conversations(&self) -> Result<Vec<Conversation>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, folder_id, title, assistant_id, model, created_at, updated_at
                 FROM conversations ORDER BY updated_at DESC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                Ok(Conversation {
                    id: r.get(0)?,
                    folder_id: r.get(1)?,
                    title: r.get(2)?,
                    assistant_id: r.get(3)?,
                    model: r.get(4)?,
                    created_at: r.get(5)?,
                    updated_at: r.get(6)?,
                })
            })
            .map_err(|e| e.to_string())?;

        let mut list = Vec::new();
        for row in rows {
            list.push(row.map_err(|e| e.to_string())?);
        }
        Ok(list)
    }

    pub fn create_conversation(
        &self,
        title: Option<String>,
        folder_id: Option<String>,
        assistant_id: Option<String>,
        model: Option<String>,
    ) -> Result<Conversation, String> {
        let now = Utc::now().to_rfc3339();
        let conv = Conversation {
            id: Uuid::new_v4().to_string(),
            folder_id,
            title: title
                .filter(|t| !t.trim().is_empty())
                .unwrap_or_else(|| "Cuộc trò chuyện mới".to_string()),
            assistant_id: assistant_id.or_else(|| Some("general".to_string())),
            model,
            created_at: now.clone(),
            updated_at: now,
        };
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO conversations (id, folder_id, title, assistant_id, model, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                conv.id,
                conv.folder_id,
                conv.title,
                conv.assistant_id,
                conv.model,
                conv.created_at,
                conv.updated_at
            ],
        )
        .map_err(|e| e.to_string())?;
        Ok(conv)
    }

    pub fn update_conversation(
        &self,
        id: &str,
        title: Option<String>,
        folder_id: Option<Option<String>>,
        assistant_id: Option<Option<String>>,
        model: Option<Option<String>>,
    ) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let now = Utc::now().to_rfc3339();
        if let Some(t) = title {
            conn.execute(
                "UPDATE conversations SET title = ?1, updated_at = ?2 WHERE id = ?3",
                params![t.trim(), now, id],
            )
            .map_err(|e| e.to_string())?;
        }
        if let Some(f) = folder_id {
            conn.execute(
                "UPDATE conversations SET folder_id = ?1, updated_at = ?2 WHERE id = ?3",
                params![f, now, id],
            )
            .map_err(|e| e.to_string())?;
        }
        if let Some(a) = assistant_id {
            conn.execute(
                "UPDATE conversations SET assistant_id = ?1, updated_at = ?2 WHERE id = ?3",
                params![a, now, id],
            )
            .map_err(|e| e.to_string())?;
        }
        if let Some(m) = model {
            conn.execute(
                "UPDATE conversations SET model = ?1, updated_at = ?2 WHERE id = ?3",
                params![m, now, id],
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn get_conversation(&self, id: &str) -> Result<Option<Conversation>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.query_row(
            "SELECT id, folder_id, title, assistant_id, model, created_at, updated_at
             FROM conversations WHERE id = ?1",
            params![id],
            |r| {
                Ok(Conversation {
                    id: r.get(0)?,
                    folder_id: r.get(1)?,
                    title: r.get(2)?,
                    assistant_id: r.get(3)?,
                    model: r.get(4)?,
                    created_at: r.get(5)?,
                    updated_at: r.get(6)?,
                })
            },
        )
        .optional()
        .map_err(|e| e.to_string())
    }

    pub fn delete_conversation(&self, id: &str) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM conversations WHERE id = ?1", params![id])
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    // ---- Messages ----

    pub fn list_messages(&self, conversation_id: &str) -> Result<Vec<ChatMessage>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, conversation_id, role, content, images_json, doc_names_json, created_at
                 FROM messages WHERE conversation_id = ?1 ORDER BY created_at ASC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![conversation_id], |r| {
                let images_json: String = r.get(4)?;
                let doc_names_json: String = r.get(5)?;
                Ok(ChatMessage {
                    id: r.get(0)?,
                    conversation_id: r.get(1)?,
                    role: r.get(2)?,
                    content: r.get(3)?,
                    images: serde_json::from_str(&images_json).unwrap_or_default(),
                    doc_names: serde_json::from_str(&doc_names_json).unwrap_or_default(),
                    created_at: r.get(6)?,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut list = Vec::new();
        for row in rows {
            list.push(row.map_err(|e| e.to_string())?);
        }
        Ok(list)
    }

    pub fn add_message(
        &self,
        conversation_id: &str,
        role: &str,
        content: &str,
        images: &[String],
        doc_names: &[String],
    ) -> Result<ChatMessage, String> {
        let now = Utc::now().to_rfc3339();
        let msg = ChatMessage {
            id: Uuid::new_v4().to_string(),
            conversation_id: conversation_id.to_string(),
            role: role.to_string(),
            content: content.to_string(),
            images: images.to_vec(),
            doc_names: doc_names.to_vec(),
            created_at: now.clone(),
        };
        let images_json = serde_json::to_string(&msg.images).map_err(|e| e.to_string())?;
        let doc_names_json = serde_json::to_string(&msg.doc_names).map_err(|e| e.to_string())?;

        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO messages (id, conversation_id, role, content, images_json, doc_names_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                msg.id,
                msg.conversation_id,
                msg.role,
                msg.content,
                images_json,
                doc_names_json,
                msg.created_at
            ],
        )
        .map_err(|e| e.to_string())?;

        conn.execute(
            "UPDATE conversations SET updated_at = ?1 WHERE id = ?2",
            params![now, conversation_id],
        )
        .map_err(|e| e.to_string())?;

        Ok(msg)
    }

    pub fn clear_messages(&self, conversation_id: &str) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute(
            "DELETE FROM messages WHERE conversation_id = ?1",
            params![conversation_id],
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    // ---- Documents attached to conversations ----

    pub fn add_conversation_doc(
        &self,
        conversation_id: &str,
        file_name: &str,
        file_path: &str,
        file_type: &str,
        char_count: usize,
        chunks: &[String],
    ) -> Result<AttachedDoc, String> {
        let now = Utc::now().to_rfc3339();
        let doc = AttachedDoc {
            id: Uuid::new_v4().to_string(),
            conversation_id: conversation_id.to_string(),
            file_name: file_name.to_string(),
            file_path: file_path.to_string(),
            file_type: file_type.to_string(),
            char_count,
            chunk_count: chunks.len(),
            created_at: now.clone(),
        };
        let chunks_json = serde_json::to_string(chunks).map_err(|e| e.to_string())?;
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO conversation_docs
                (id, conversation_id, file_name, file_path, file_type, char_count, chunks_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                doc.id,
                doc.conversation_id,
                doc.file_name,
                doc.file_path,
                doc.file_type,
                doc.char_count as i64,
                chunks_json,
                doc.created_at
            ],
        )
        .map_err(|e| e.to_string())?;
        Ok(doc)
    }

    pub fn list_conversation_docs(&self, conversation_id: &str) -> Result<Vec<AttachedDoc>, String> {
        let full = self.list_conversation_docs_with_chunks(conversation_id)?;
        Ok(full.into_iter().map(|d| d.meta).collect())
    }

    pub fn list_conversation_docs_with_chunks(
        &self,
        conversation_id: &str,
    ) -> Result<Vec<StoredDocWithChunks>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, conversation_id, file_name, file_path, file_type, char_count, chunks_json, created_at
                 FROM conversation_docs WHERE conversation_id = ?1 ORDER BY created_at ASC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![conversation_id], |r| {
                let chunks_json: String = r.get(6)?;
                let chunks: Vec<String> = serde_json::from_str(&chunks_json).unwrap_or_default();
                let char_count: i64 = r.get(5)?;
                Ok(StoredDocWithChunks {
                    meta: AttachedDoc {
                        id: r.get(0)?,
                        conversation_id: r.get(1)?,
                        file_name: r.get(2)?,
                        file_path: r.get(3)?,
                        file_type: r.get(4)?,
                        char_count: char_count.max(0) as usize,
                        chunk_count: chunks.len(),
                        created_at: r.get(7)?,
                    },
                    chunks,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut list = Vec::new();
        for row in rows {
            list.push(row.map_err(|e| e.to_string())?);
        }
        Ok(list)
    }

    pub fn delete_conversation_doc(&self, doc_id: &str) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM conversation_docs WHERE id = ?1", params![doc_id])
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    // ---------------- PC Agent Playbooks ----------------

    pub fn list_agent_playbooks(&self) -> Result<Vec<AgentPlaybook>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, name, goal, instructions, allow_shell, mode, auto_minimize, created_at, updated_at
                 FROM agent_playbooks ORDER BY updated_at DESC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                Ok(AgentPlaybook {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    goal: r.get(2)?,
                    instructions: r.get(3)?,
                    allow_shell: r.get::<_, i64>(4)? != 0,
                    mode: r.get(5)?,
                    auto_minimize: r.get::<_, i64>(6)? != 0,
                    created_at: r.get(7)?,
                    updated_at: r.get(8)?,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut list = Vec::new();
        for row in rows {
            list.push(row.map_err(|e| e.to_string())?);
        }
        Ok(list)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn save_agent_playbook(
        &self,
        id: Option<String>,
        name: &str,
        goal: &str,
        instructions: &str,
        allow_shell: bool,
        mode: &str,
        auto_minimize: bool,
    ) -> Result<AgentPlaybook, String> {
        let clean_name = name.trim();
        let clean_goal = goal.trim();
        if clean_name.is_empty() {
            return Err("Tên quy trình không được để trống.".to_string());
        }
        if clean_goal.is_empty() {
            return Err("Mục tiêu quy trình không được để trống.".to_string());
        }
        let clean_mode = if mode == "auto" { "auto" } else { "confirm" };
        let now = Utc::now().to_rfc3339();
        let pb_id = id
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| Uuid::new_v4().to_string());

        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let existing_created: Option<String> = conn
            .query_row(
                "SELECT created_at FROM agent_playbooks WHERE id = ?1",
                params![&pb_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let created_at = existing_created.unwrap_or_else(|| now.clone());

        conn.execute(
            "INSERT INTO agent_playbooks (id, name, goal, instructions, allow_shell, mode, auto_minimize, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(id) DO UPDATE SET
               name = excluded.name,
               goal = excluded.goal,
               instructions = excluded.instructions,
               allow_shell = excluded.allow_shell,
               mode = excluded.mode,
               auto_minimize = excluded.auto_minimize,
               updated_at = excluded.updated_at",
            params![
                &pb_id,
                clean_name,
                clean_goal,
                instructions.trim(),
                if allow_shell { 1i64 } else { 0i64 },
                clean_mode,
                if auto_minimize { 1i64 } else { 0i64 },
                &created_at,
                &now
            ],
        )
        .map_err(|e| e.to_string())?;

        Ok(AgentPlaybook {
            id: pb_id,
            name: clean_name.to_string(),
            goal: clean_goal.to_string(),
            instructions: instructions.trim().to_string(),
            allow_shell,
            mode: clean_mode.to_string(),
            auto_minimize,
            created_at,
            updated_at: now,
        })
    }

    pub fn delete_agent_playbook(&self, id: &str) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM agent_playbooks WHERE id = ?1", params![id])
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    // ---------------- MCP Servers ----------------

    pub fn list_mcp_servers(&self) -> Result<Vec<McpServerConfig>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "SELECT id, name, command, args_json, enabled, created_at
                 FROM mcp_servers ORDER BY created_at ASC",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |r| {
                let args_json: String = r.get(3)?;
                let args: Vec<String> = serde_json::from_str(&args_json).unwrap_or_default();
                Ok(McpServerConfig {
                    id: r.get(0)?,
                    name: r.get(1)?,
                    command: r.get(2)?,
                    args,
                    enabled: r.get::<_, i64>(4)? != 0,
                    created_at: r.get(5)?,
                })
            })
            .map_err(|e| e.to_string())?;
        let mut list = Vec::new();
        for row in rows {
            list.push(row.map_err(|e| e.to_string())?);
        }
        Ok(list)
    }

    pub fn save_mcp_server(
        &self,
        id: Option<String>,
        name: &str,
        command: &str,
        args: &[String],
        enabled: bool,
    ) -> Result<McpServerConfig, String> {
        let clean_name = name.trim();
        let clean_cmd = command.trim();
        if clean_name.is_empty() || clean_cmd.is_empty() {
            return Err("Tên và lệnh chạy MCP server không được để trống.".to_string());
        }
        let srv_id = id
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        let args_json = serde_json::to_string(args).map_err(|e| e.to_string())?;
        let now = Utc::now().to_rfc3339();

        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let existing_created: Option<String> = conn
            .query_row(
                "SELECT created_at FROM mcp_servers WHERE id = ?1",
                params![&srv_id],
                |r| r.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let created_at = existing_created.unwrap_or_else(|| now.clone());

        conn.execute(
            "INSERT INTO mcp_servers (id, name, command, args_json, enabled, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(id) DO UPDATE SET
               name = excluded.name,
               command = excluded.command,
               args_json = excluded.args_json,
               enabled = excluded.enabled",
            params![
                &srv_id,
                clean_name,
                clean_cmd,
                &args_json,
                if enabled { 1i64 } else { 0i64 },
                &created_at
            ],
        )
        .map_err(|e| e.to_string())?;

        Ok(McpServerConfig {
            id: srv_id,
            name: clean_name.to_string(),
            command: clean_cmd.to_string(),
            args: args.to_vec(),
            enabled,
            created_at,
        })
    }

    pub fn delete_mcp_server(&self, id: &str) -> Result<(), String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute("DELETE FROM mcp_servers WHERE id = ?1", params![id])
            .map_err(|e| e.to_string())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_db_defaults_and_crud() {
        let db = Database::open_in_memory().expect("open in-memory db");

        // Seeded defaults
        let assistants = db.list_assistants().expect("list assistants");
        assert!(assistants.len() >= 5);
        let folders = db.list_folders().expect("list folders");
        assert!(folders.len() >= 3);

        // Settings save & load
        let mut s = db.get_settings().expect("get default settings");
        assert_eq!(s.default_model, "qwen3-vl:8b-instruct");
        assert_eq!(s.agent_mode, "confirm");
        s.agent_mode = "auto".to_string();
        s.agent_max_steps = 20;
        db.save_settings(&s).expect("save settings");
        let loaded = db.get_settings().expect("reload settings");
        assert_eq!(loaded.agent_mode, "auto");
        assert_eq!(loaded.agent_max_steps, 20);

        // Conversation + messages + docs cascade
        let conv = db
            .create_conversation(Some("Test hợp đồng".into()), None, Some("docs-analyst".into()), None)
            .expect("create conv");
        db.add_message(&conv.id, "user", "Tóm tắt file này", &[], &["hopdong.pdf".into()])
            .expect("add user msg");
        db.add_conversation_doc(
            &conv.id,
            "hopdong.pdf",
            "/tmp/hopdong.pdf",
            "pdf",
            250,
            &["Điều 1: Thời hạn hợp đồng 12 tháng.".into()],
        )
        .expect("add doc");

        assert_eq!(db.list_messages(&conv.id).unwrap().len(), 1);
        assert_eq!(db.list_conversation_docs(&conv.id).unwrap().len(), 1);

        db.delete_conversation(&conv.id).expect("delete conv");
        assert_eq!(db.list_messages(&conv.id).unwrap().len(), 0);
        assert_eq!(db.list_conversation_docs(&conv.id).unwrap().len(), 0);

        // Playbooks CRUD
        let pb = db
            .save_agent_playbook(
                None,
                "Xuất báo cáo cuối ngày",
                "Mở Excel và lưu báo cáo",
                "Bước 1: Mở file.\nBước 2: Nhấn Ctrl+S.",
                false,
                "confirm",
                true,
            )
            .expect("save playbook");
        assert_eq!(db.list_agent_playbooks().unwrap().len(), 1);
        db.delete_agent_playbook(&pb.id).expect("delete playbook");
        assert_eq!(db.list_agent_playbooks().unwrap().len(), 0);

        // MCP Servers CRUD
        let srv = db
            .save_mcp_server(
                None,
                "playwright",
                "npx",
                &["-y".into(), "@playwright/mcp@latest".into()],
                true,
            )
            .expect("save mcp server");
        assert_eq!(db.list_mcp_servers().unwrap().len(), 1);
        db.delete_mcp_server(&srv.id).expect("delete mcp server");
        assert_eq!(db.list_mcp_servers().unwrap().len(), 0);
    }
}
