# AI Local Studio (Rust + Tauri v2)

Ứng dụng Desktop viết bằng **Rust + Tauri v2** để làm việc trực tiếp với **AI Local (Ollama)** trên máy tính cá nhân — kết hợp trải nghiệm **Chat & Tài liệu giống Cherry Studio** với **PC GUI Agent tự thao tác máy tính giống OpenClaw / UI-TARS Desktop**.

Được tối ưu sẵn cho máy Windows **RTX 3060 12GB VRAM** chạy **`qwen3-vl:8b-instruct`** trên Ollama.

---

## Tính năng nổi bật

### 1. 💬 Chat & Làm việc với Tài liệu (phong cách Cherry Studio)
- **Kết nối trực tiếp Ollama** (`http://127.0.0.1:11434/v1`), tự động quét model đã cài, hiển thị dung lượng & nhãn `👁️ Vision`.
- **Đọc tài liệu hàng ngày ngay trên máy (100% offline):** hỗ trợ **PDF, Word (`.docx`), Excel (`.xlsx`, `.xls`, `.ods`), CSV, TXT, Markdown, SRT/VTT, mã nguồn**. Tự động chia đoạn và lọc đoạn liên quan nhất (local RAG) để không tràn 12GB VRAM.
- **Đa phương thức (Vision):** dán ảnh trực tiếp bằng **`Ctrl+V`**, kéo thả hoặc chọn từ máy để `qwen3-vl:8b-instruct` đọc hóa đơn, ảnh màn hình, OCR.
- **Tổ chức công việc:** phân loại cuộc trò chuyện theo **Thư mục**, tìm kiếm nhanh, bộ **Trợ lý / System Prompt** dựng sẵn (Phân tích hợp đồng, Dịch thuật tự nhiên, Lập trình, OCR...).
- **Streaming mượt & nút Dừng**, hiển thị Markdown gọn đẹp, hỗ trợ khối suy luận `<think>` và nút sao chép code 1 chạm.

### 2. 🖥️ PC GUI Agent (phong cách OpenClaw / UI-TARS Desktop)
- **Nhìn màn hình & tự thao tác PC:** chụp màn hình đa màn hình (`xcap`), gửi ảnh tối ưu 1280px cho `qwen3-vl:8b-instruct`, quy đổi tọa độ chuẩn hóa `[0..1000]` về pixel màn hình thực và điều khiển chuột/bàn phím/tổ hợp phím bằng Rust (`enigo`).
- **2 chế độ linh hoạt (chuyển ngay bằng 1 nút bấm):**
  - **🛡️ Hỏi từng bước (An toàn — mặc định):** Trước mỗi cú click/gõ phím, app hiển thị **ảnh màn hình kèm vòng ngắm đỏ** vào vị trí dự kiến + lý do của AI, chờ bạn bấm **Chấp nhận**, **Bỏ qua**, hoặc **Dừng**.
  - **⚡ Tự chạy liên tục:** Tự động thực hiện từng bước theo độ trễ cấu hình cho tới khi hoàn thành hoặc chạm giới hạn bước.
- **🛑 Dừng khẩn cấp tức thì:** Bấm nút đỏ **DỪNG KHẨN CẤP** hoặc nhấn phím **`Esc`** bất kỳ lúc nào để cắt vòng lặp ngay lập tức.
- **Tùy chọn Shell an toàn:** Quyền chạy lệnh PowerShell/CMD mặc định **TẮT**, chỉ kích hoạt khi bạn chủ động tick bật.

### 3. 🚀 Tự động cập nhật (Auto-Update — từ v0.3.0)
- **Tự kiểm tra bản mới mỗi khi mở app** từ GitHub Releases (`update-manifest.json`, không bị giới hạn rate limit).
- **Cập nhật 1 chạm hoặc tự động hoàn toàn:** Tải bản mới ngay trong ứng dụng với thanh tiến trình, xác thực mã toàn vẹn **SHA-256**, tự nhận diện bạn đang dùng **bản Setup (NSIS)** hay **bản Portable** để tự cài đè an toàn (có cơ chế dự phòng `.bak` cho Portable) và tự khởi động lại ứng dụng mà không cần tải thủ công.

---

## Cài đặt & Sử dụng trên Windows 10/11

### Bước 1: Chuẩn bị Ollama + model Vision
Đảm bảo bạn đã cài [Ollama](https://ollama.com) và tải model `qwen3-vl:8b-instruct`:
```powershell
ollama pull qwen3-vl:8b-instruct
```
*(Khuyến nghị cho RTX 3060 12GB: đặt biến môi trường `OLLAMA_KV_CACHE_TYPE=q8_0` và `OLLAMA_ORIGINS=*`.)*

### Bước 2: Tải file `.exe` từ GitHub Releases
1. Vào mục **[Releases](https://github.com/Zinit-mid/AI-local/releases)** trên repo này.
2. Tải một trong hai bản:
   - **`AI-Local-Studio-*-setup.exe`**: Bộ cài đặt chuẩn Windows.
   - **`AI-Local-Studio-*-portable.exe`**: Chạy trực tiếp không cần cài đặt.
3. Mở app — ứng dụng tự động kết nối `http://127.0.0.1:11434/v1` và nhận diện `qwen3-vl:8b-instruct`.

---

## Build từ mã nguồn (dành cho lập trình viên)

Yêu cầu: Rust toolchain (`rustup`) và Tauri CLI v2 (`cargo install tauri-cli --version "^2"`).

```bash
cd src-tauri
cargo test
cargo tauri dev     # Chạy thử chế độ phát triển
cargo tauri build   # Đóng gói bản release (.exe + NSIS installer)
```

---

## Cấu trúc mã nguồn

- `src-tauri/src/db.rs` — Cơ sở dữ liệu SQLite cục bộ (cài đặt, thư mục, trợ lý, lịch sử chat, đoạn tài liệu).
- `src-tauri/src/docs.rs` — Trình trích xuất PDF/DOCX/XLSX/TXT + chia đoạn & lọc ngữ cảnh BM25 cục bộ.
- `src-tauri/src/llm.rs` — Client Ollama / OpenAI-compatible hỗ trợ quét model, Vision và streaming SSE có hủy ngang.
- `src-tauri/src/pc_agent.rs` — Bộ chụp màn hình `xcap`, parser JSON hành động Qwen3-VL `[0..1000]`, điều khiển `enigo`, cơ chế duyệt từng bước & dừng khẩn cấp.
- `src-tauri/src/lib.rs` — Tauri v2 IPC commands & vòng lặp sự kiện bất đồng bộ.
- `ui/` — Giao diện desktop tối giản phong cách Cherry Studio + PC Agent.
