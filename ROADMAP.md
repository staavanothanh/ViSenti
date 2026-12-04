# Lộ trình nâng cấp ViSenti

Tài liệu tổng hợp các hướng phát triển tiếp theo cho hệ thống **ViSenti** (nền tảng hiện tại: `141,126` mẫu sạch từ `20` bộ dữ liệu tiếng Việt, Hybrid Knowledge Distillation từ `5CD-AI/Vietnamese-Sentiment-visobert` + `Qwen2.5-7B-Instruct`, `FeatureUnion` 4 nhánh gồm Word N-gram, Char N-gram, `SentencePiece` `8,000` subwords & Dual-View không dấu, dự đoán điểm cảm xúc liên tục `[0.00, 1.00]` với vùng trung lập `0.40 - 0.60`, đóng gói gọn qua Joblib và phục vụ qua Flask API).

Mục tiêu cốt lõi của lộ trình: **Tăng khả năng hiểu emoji, từ ghép tiếng Việt và khôi phục chính tả/dấu câu cho các ca khó mà vẫn giữ tốc độ phản hồi nhanh cho đại đa số truy vấn thông thường.**

---

## 1. Bảo toàn Unicode Emoji *(tham khảo từ `uitnlp/visobert`)*

- **Hạn chế hiện tại:** Bộ lọc ký tự trong [src/preprocessing.py](file:///d:/Learning_Programing/Semester2/FML/edunect/demo_sentiment/src/preprocessing.py) mới giữ emoticon ASCII (`:))`, `:(`), còn các **Unicode Emoji** (`❤️`, `👍`, `😡`, `😭`, `🔥`) bị loại bỏ bởi regex `_ALLOWED_CHARS_RE`.
- **Bài học từ `ViSoBERT`:** Khi pre-train trên dữ liệu mạng xã hội Việt Nam (Facebook, TikTok, YouTube), tác giả giữ nguyên emoji vì emoji là tín hiệu cảm xúc trực tiếp, giúp phân biệt rõ câu nói ngược (ví dụ: *"Đẹp xuất sắc luôn á 😡"* vs *"Xấu điên đảo 😍"*).
- **Cách nâng cấp:**
  - Chuyển đổi các nhóm Unicode Emoji phổ biến thành token ngữ nghĩa (như `emo_heart`, `emo_angry`, `emo_cry`, `emo_fire`) trước bước lọc ký tự đặc biệt.
  - Không làm mất thông tin cảm xúc phi ngôn từ của người dùng Việt.

---

## 2. Tách từ ghép tiếng Việt — Word Segmentation *(tham khảo từ `vinai/phobert-base-v2`)*

- **Hạn chế hiện tại:** Hiện mới ghép từ phủ định (`_bind_negations`: `không_tốt`, `chưa_đẹp`) và dùng `ngram_range=(1, 3)`. Các từ ghép thuần Việt như `hài lòng`, `đáng tiền`, `thất vọng`, `lừa đảo` vẫn tách thành từng âm tiết rời ở nhánh Word TF-IDF.
- **Bài học từ `PhoBERT`:** Tác giả dùng bộ tách từ `RDRsegmenter` để ghép thành từ ghép chuẩn (`hài_lòng`, `đáng_tiền`, `giao_hàng`) trước khi đưa vào mô hình, giúp giảm nhiễu khi các âm tiết đơn lẻ xuất hiện ở ngữ cảnh trái ngược.
- **Cách nâng cấp:**
  - Tích hợp thư viện tách từ tiếng Việt nhẹ (như `pyvi` hoặc `underthesea`) vào `clean_text()` trước bước `TfidfVectorizer`.
  - Kết hợp cùng từ điển `TEENCODE_MAP` hiện có để đảm bảo cả từ chuẩn lẫn từ viết tắt đều được ghép đúng nghĩa.

---

## 3. Hybrid Cascade + Seq2Seq Khôi phục dấu & Sửa lỗi chính tả nặng *(Hướng B — tham khảo `bmd1905/vietnamese-correction-v2`)*

- **Hạn chế hiện tại:** Hướng A (Dual-View `unaccented_tfidf` + Accent-Drop Augmentation) giúp ViSenti đọc mượt tiếng Việt không dấu/nửa dấu trong `< 5ms` bằng Joblib thuần, nhưng vẫn yếu với các ca **sai chính tả nặng / méo âm tiết** (*"chất lượg tệ qá"*, *"sinh diên khoa jọc"*) hoặc câu không dấu dài có nhiều từ đa nghĩa theo ngữ cảnh xa.
- **Giải pháp kiến trúc Hybrid Cascade + Lớp Decision Router:**
  1. **Luồng A — Fast Path (`< 5ms`):** Mọi câu đầu vào đi qua ViSenti Dual-View trước, trả về `score` và `oov_rate` từ `DriftMonitor`.
  2. **Lớp Decision Router (`< 0.1ms`):** Kích hoạt Luồng B **chỉ khi** gặp ca khó (~5–15% truy vấn):
     - `oov_rate >= 0.25`, **hoặc**
     - `(0.30 <= score <= 0.70) and (oov_rate >= 0.15)` (mô hình phân vân kèm từ lạ).
  3. **Luồng B — Seq2Seq Correction (`bmd1905/vietnamese-correction-v2`, nền `vinai/bartpho-syllable`):**
     - **Lazy-loading** khi có ca đầu tiên kích hoạt, chạy CPU với `num_beams=1` (~250–600ms/câu).
     - Chuẩn hóa teencode & **mask bảo vệ từ tiếng Anh** (`cost`, `fail`, `ship`, `quality`) trước khi qua BARTpho để không bị sửa nhầm thành từ tiếng Việt, sau đó unmask và chấm điểm lại qua Luồng A.
     - **Graceful Degradation:** Bật/tắt qua cờ `ENABLE_SEQ2SEQ_FALLBACK` trong `src/config.py`; nếu môi trường không cài `torch`/`transformers` thì tự hạ cấp về Luồng A.

---

## Tổng kết lộ trình triển khai gợi ý (ViSenti Next)

| Giai đoạn | Hạng mục | Tác động chính | Độ phức tạp |
|---|---|---|---|
| **Phase 1 (Nhanh)** | Ý 1 (Unicode Emoji) | Bắt mỉa mai & sắc thái cảm xúc qua emoji chính xác hơn | Thấp (chỉ sửa `src/preprocessing.py`) |
| **Phase 2 (Ngôn ngữ)** | Ý 2 (Word Segmentation) | Giảm nhiễu âm tiết rời cho các từ ghép tiếng Việt | Trung bình (cần đồng bộ lại vocabulary khi train) |
| **Phase 3 (Big Update)** | Ý 3 (Hybrid Cascade + Seq2Seq BARTpho) | Khôi phục dấu ngữ cảnh xa & sửa lỗi chính tả nặng qua Decision Router | Cao (thêm `torch`/`transformers`, lazy-loading & masking) |
