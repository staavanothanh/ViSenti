# Lộ trình nâng cấp ViSenti (5 Hướng phát triển từ ViSoBERT, PhoBERT & LLM)

Tài liệu tổng hợp **5 hướng nâng cấp kỹ thuật** cho hệ thống **ViSenti** (hiện tại: `CalibratedLinearSVC`, `2.11 MB`, `92.80% Accuracy` trên `100,647` mẫu sạch), rút ra từ kiến trúc và kinh nghiệm huấn luyện của các mô hình mã nguồn mở tiếng Việt hàng đầu trên Hugging Face (`uitnlp/visobert`, `5CD-AI/Vietnamese-Sentiment-visobert`, `vinai/phobert-base-v2`, `Qwen2.5/Qwen3`, `sail/Sailor2`).

Mục tiêu cốt lõi của lộ trình: **Tăng khả năng hiểu ngữ cảnh sâu, teencode, emoji và nói ngược, nhưng vẫn giữ tốc độ phản hồi nhanh (`< 10ms`) và gọn nhẹ khi triển khai qua Flask.**

---

## 1. Bảo toàn Unicode Emoji *(tham khảo từ `uitnlp/visobert`)*

- **Hạn chế hiện tại:** Bộ lọc ký tự trong [src/preprocessing.py](file:///d:/Learning_Programing/Semester2/FML/edunect/demo_sentiment/src/preprocessing.py) mới giữ emoticon ASCII (`:))`, `:(`), còn các **Unicode Emoji** (`❤️`, `👍`, `😡`, `😭`, `🔥`) bị loại bỏ bởi regex `_ALLOWED_CHARS_RE`.
- **Bài học từ `ViSoBERT`:** Khi pre-train trên dữ liệu mạng xã hội Việt Nam (Facebook, TikTok, YouTube), tác giả giữ nguyên emoji vì emoji là tín hiệu cảm xúc trực tiếp, giúp phân biệt rõ câu nói ngược (ví dụ: *"Đẹp xuất sắc luôn á 😡"* vs *"Xấu điên đảo 😍"*).
- **Cách nâng cấp:**
  - Chuyển đổi các nhóm Unicode Emoji phổ biến thành token ngữ nghĩa (như `emo_heart`, `emo_angry`, `emo_cry`, `emo_fire`) trước bước lọc ký tự đặc biệt.
  - Không làm mất thông tin cảm xúc phi ngôn từ của người dùng Việt.

---

## 2. Tách từ ghép tiếng Việt — Word Segmentation *(tham khảo từ `vinai/phobert-base-v2`)*

- **Hạn chế hiện tại:** Hiện chỉ mới ghép từ phủ định (`_bind_negations`: `không_tốt`, `chưa_đẹp`) và dùng `ngram_range=(1, 3)`. Các từ ghép thuần Việt như `hài lòng`, `đáng tiền`, `thất vọng`, `lừa đảo` vẫn bị tách thành từng âm tiết rời.
- **Bài học từ `PhoBERT`:** Tác giả dùng bộ tách từ `RDRsegmenter` để ghép thành từ ghép chuẩn (`hài_lòng`, `đáng_tiền`, `giao_hàng`) trước khi đưa vào mô hình, giúp giảm nhiễu khi các âm tiết đơn lẻ xuất hiện ở ngữ cảnh trái ngược.
- **Cách nâng cấp:**
  - Tích hợp thư viện tách từ tiếng Việt nhẹ (như `pyvi` hoặc `underthesea`) vào `clean_text()` trước bước `TfidfVectorizer`.
  - Kết hợp cùng từ điển `TEENCODE_MAP` hiện có để đảm bảo cả từ chuẩn lẫn từ viết tắt đều được ghép đúng nghĩa.

---

## 3. Chuyển từ Word-level sang Subword / Embedding *(tham khảo từ `XLM-R` & `ViSoBERT`)*

- **Hạn chế hiện tại:** Dù đã kết hợp `char_wb` N-gram (`3–5` ký tự), `word_tfidf` vẫn phụ thuộc vào từ điển cố định (`vocabulary_`). Khi gặp từ lóng Gen Z mới hoặc biến thể gõ sai chưa có trong `TEENCODE_MAP`, tỷ lệ `OOV` vẫn tăng.
- **Bài học từ `ViSoBERT`:** Sử dụng **SentencePiece (Subword Tokenization)** trên nền `XLM-RoBERTa`, giúp bẻ nhỏ mọi từ lạ, teencode (`dt 11 prm`, `ko khít`) và từ tiếng Anh chêm vào mà không bao giờ gặp lỗi `Out-of-Vocabulary`.
- **Cách nâng cấp:**
  - Huấn luyện **SentencePiece tokenizer** riêng trên `100,647+` bình luận đa ngành hàng trong `data/cleaned_sentiment.csv`, hoặc dùng **FastText subword embeddings** làm vector đầu vào cho mô hình phân loại.
  - Giữ được khả năng tổng quát hóa với từ mới mà kích thước model vẫn nhỏ gọn hơn nhiều so với Transformer đầy đủ.

---

## 4. Chưng cất tri thức — Knowledge Distillation *(kết hợp `5CD-AI` / `Sailor2` làm Teacher)*

- **Bài toán thực tế:** Dữ liệu lấy từ thang `1–5 sao` vẫn tồn tại **~4% nhãn nhiễu** (ví dụ: bấm **1 sao nhưng viết khen** để người mua sau đọc được, hoặc bấm **5 sao để hỏi lỗi kỹ thuật**). Dù đã giảm `sample_weight = 0.65` trong [src/dataset.py](file:///d:/Learning_Programing/Semester2/FML/edunect/demo_sentiment/src/dataset.py), các mẫu nhiễu này vẫn cần được làm sạch triệt để.
- **Giải pháp (Không cần chạy model nặng trên máy Flask server):**
  1. **Bước Offline (chạy 1 lần trên Google Colab GPU hoặc lọc chọn lọc ~3,000–5,000 câu nghi ngờ nhiễu trên CPU):** Dùng **`5CD-AI/Vietnamese-Sentiment-visobert`** (hoặc LLM như `Qwen2.5` / `sail/Sailor2`) làm **Teacher Model** để chấm lại nhãn và sinh xác suất mềm (*soft-labels*) cho các câu mâu thuẫn giữa số sao và nội dung chữ.
  2. **Bước Train Student:** Dùng **ViSenti** (`CalibratedLinearSVC` hoặc PyTorch TextMLP nhẹ) làm **Student Model** học lại từ bộ dữ liệu đã được Teacher làm sạch.
- **Kết quả kỳ vọng:** ViSenti giữ nguyên kích thước ~2–5 MB, tốc độ `< 5ms` trên CPU khi phục vụ Flask API, nhưng thừa hưởng độ hiểu ngữ cảnh của model Transformer lớn.

---

## 5. Chuyển từ nhãn rời rạc sang Điểm cảm xúc liên tục `score ∈ [0, 1]` *(Continuous Decision Model)*

- **Hạn chế của nhãn rời rạc (`0/1` hoặc `0/0.5/1`):** Khi ép mô hình chỉ trả về nhãn cứng, hệ thống mất đi thông tin về **cường độ cảm xúc** (ví dụ *"Mặc tạm ổn"* khác hoàn toàn *"Quá xuất sắc"*) và không thể điều chỉnh ngưỡng xử lý theo nghiệp vụ nếu không train lại.
- **Hướng nâng cấp chuẩn Production:**
  1. **Tận dụng toàn bộ dữ liệu `3 sao` / `NEU` / `neutral`:** Thay vì loại bỏ ~20,000+ mẫu trung lập, quy đổi toàn bộ về thang điểm liên tục `[0.0, 1.0]` (`1★/NEG → 0.0`, `2★ → 0.25`, `3★/NEU → 0.50`, `4★ → 0.75`, `5★/POS → 1.0`).
  2. **Huấn luyện mô hình hồi quy (`Ridge` / `SGDRegressor` / `VotingRegressor`):** Dự đoán điểm thực `score ∈ [0, 1]`, đánh giá bằng **MAE**, **RMSE**, **R²** và **Band Accuracy**.
  3. **Tách biệt Model Score và Business Thresholds:** Mặc định `≤ 0.35` là **Tiêu cực**, `0.35–0.65` là **Trung lập**, `≥ 0.65` là **Tích cực**; kết hợp chỉ số `OOV` để phân biệt câu *trung lập thật* (`OOV` thấp) với câu *lạ / Data Drift* (`OOV` cao).

---

## Tổng kết lộ trình triển khai gợi ý (ViSenti v2)

| Giai đoạn | Hạng mục | Tác động chính | Độ phức tạp |
|---|---|---|---|
| **Phase 1 (Nhanh)** | Ý 1 (Unicode Emoji) + Ý 2 (Tách từ ghép) | Bắt mỉa mai & cụm từ tiếng Việt chính xác hơn | Thấp (chỉ sửa `src/preprocessing.py`) |
| **Phase 2 (Dữ liệu)** | Ý 4 (Knowledge Distillation lọc nhiễu 1–5 sao) | Loại bỏ ~4% nhãn nhiễu, tăng độ sạch tập train | Trung bình (chạy offline 1 lần) |
| **Phase 3 (Sản phẩm)** | Ý 3 (SentencePiece) + Ý 5 (Điểm liên tục `[0, 1]`) | Giảm OOV với slang mới, trả điểm số thực linh hoạt theo ngưỡng | Đã triển khai Ý 5 ở ViSenti v1.5 |
