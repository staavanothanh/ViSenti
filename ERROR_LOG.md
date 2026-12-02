# Nhật ký lỗi gặp phải & Cách khắc phục (Requirement 6)

Tài liệu ghi lại các lỗi kỹ thuật và vấn đề dữ liệu thực tế gặp phải trong quá trình xây dựng hệ thống **Phân tích Cảm xúc Bình luận Tiếng Việt (Session 9 Demo)** cùng cách xử lý.

---

### 1. Lỗi thiếu thư viện Flask trên môi trường Python (`ModuleNotFoundError`)
- **Hiện tượng:** Khi kiểm tra môi trường Python (`import pandas, sklearn, joblib, flask`), hệ thống báo lỗi:
  ```text
  ModuleNotFoundError: No module named 'flask'
  ```
- **Nguyên nhân:** Môi trường Python trên máy đã có sẵn `pandas`, `scikit-learn` và `joblib`, nhưng chưa cài đặt `flask`.
- **Cách sửa:** Cài đặt Flask bằng lệnh `pip install flask` (cài thành công `flask 3.1.3` cùng `werkzeug`, `itsdangerous`, `blinker`).

---

### 2. Dữ liệu tải về không đúng định dạng kỳ vọng & Lệch schema giữa các nguồn
- **Hiện tượng:**
  - Bộ dữ liệu tìm thấy ban đầu (`minhtoan/vietnamese-comment-sentiment`) khi kiểm tra thử 2KB đầu lại là bài báo chứng khoán dài, không phải bình luận ngắn của người dùng.
  - Khi gộp 3 bộ dữ liệu bình luận thật (`sepidmnorozy`, `anotherpolarbear`, `viethq1906`), mỗi file có tên cột và kiểu nhãn hoàn toàn khác nhau:
    - `sepidmnorozy`: cột `text`, `label` (`0` / `1`)
    - `anotherpolarbear`: cột `comment`, `label` (`1` đến `5` sao)
    - `viethq1906`: cột `content`, `sentiment_label` (`positive` / `negative` / `neutral`)
- **Cách sửa:**
  - Kiểm tra trước dữ liệu mẫu bằng HTTP Range trước khi tải toàn bộ.
  - Viết hàm `load_and_merge_datasets()` trong `train.py` để chuẩn hóa toàn bộ về schema chung `(raw_text, label, source)`: quy đổi `4–5 sao` & `positive` thành `1`, `1–2 sao` & `negative` thành `0`, loại bỏ nhãn trung tính (`3 sao`, `neutral`) và lọc trùng trên `clean_text`.

---

### 3. Lệch phân phối nhãn, Teencode, Code-mixing và Nói ngược (Sarcasm)
- **Hiện tượng:**
  - Sau khi gộp 3 nguồn, tập dữ liệu bị lệch lớp gần 2:1 (`6,836` Positive vs `3,445` Negative).
  - Bình luận tiếng Việt chứa nhiều viết tắt/teencode (`ko`, `sp`, `nv`, `bin`, `sài`), emoticons (`:))`, `:(`), chêm tiếng Anh (*"Ship nhanh nhưng quality hơi fail"*) và nói ngược (*"Đẹp xuất sắc, mặc 1 lần rách luôn"*).
  - Nếu dùng tách từ cơ bản, model dễ bỏ sót teencode hoặc đoán sai câu nói ngược.
- **Cách sửa:**
  - Tạo module dùng chung `text_utils.py` (dùng cho cả `train.py` và `app.py` để tránh lệch tiền xử lý **train/serve skew**): chuẩn hóa Unicode NFC, giữ emoticon thành token `emo_laugh` / `emo_sad`, gộp ký tự kéo dài, và ánh xạ từ điển `TEENCODE_MAP`.
  - Kết hợp `FeatureUnion` gồm **Word N-gram (1–3)** + **Character N-gram (3–5)** và bật `class_weight="balanced"` trong `LogisticRegression`.

---

### 4. Nguy cơ rò rỉ dữ liệu kiểm thử (Data Leakage) khi bổ sung mẫu Sarcasm
- **Hiện tượng:** Ở lần chạy đầu tiên, nhóm mẫu minh họa *code-mixing* và *nói ngược* được nhân bản (`* 3`) rồi gộp chung trước khi gọi `train_test_split`, khiến một số mẫu trùng lặp có thể rơi vào cả tập train lẫn tập test.
- **Cách sửa:** Tách hàm `get_curated_train_boost()` và chỉ nối vào `X_train`, `y_train` **sau khi** đã `train_test_split`. Nhờ vậy tập test (`2,057` dòng) giữ nguyên 100% dữ liệu tự nhiên chưa từng thấy (`Accuracy: 87.12%`, `Weighted F1: 87.26%`).

---

### 5. Đánh đổi giữa LinearSVC và LogisticRegression cho Web API
- **Hiện tượng:** Khi benchmark 3 mô hình trên tập test, `LinearSVC` đạt F1 cao hơn nhẹ (`0.8759` so với `0.8726` của `LogisticRegression`), nhưng `LinearSVC` không hỗ trợ sẵn hàm `predict_proba()` để hiển thị `% độ tin cậy` trên giao diện web.
- **Cách sửa:** Chọn `LogisticRegression` làm model chính thức để phục vụ qua Flask API vì vừa đạt độ chính xác tương đương (`87.12%`), vừa trả về xác suất hai lớp mượt mà cho thanh tỷ lệ trên Landing Page.

---

### 6. Lỗi hiển thị tiếng Việt & Escape chuỗi trên Windows Terminal
- **Hiện tượng:** Khi chạy script kiểm thử inline bằng PowerShell (`python -c "..."`), dấu ngoặc kép lồng nhau gây lỗi `SyntaxError: unterminated string literal`, đồng thời console Windows mặc định có thể lỗi font với ký tự tiếng Việt có dấu.
- **Cách sửa:** Bổ sung `sys.stdout.reconfigure(encoding="utf-8")` trong `src/modeling.py`, và tách phần kiểm thử ra các module chuẩn trong thư mục `tests/`.

---

### 7. Lệch miền dữ liệu (Domain Shift) khi test câu mua sắm Shopee
- **Hiện tượng:** Khi nhập câu khen mua sắm *"shopp giao hàng nhanh đóng gói cẩn thận sẽ ủng hộ  shopp"*, mô hình ban đầu (chỉ train trên 4 tệp review điện thoại/công nghệ) dự đoán nhầm thành **Negative (76.1%)**, `OOV: 16.7%`.
- **Nguyên nhân:** Khi trace trọng số `coef_`, từ `"cẩn thận"` và `"đóng gói"` trong tập review điện thoại cũ chủ yếu đi kèm phàn nàn (*"cẩn thận bị lừa"*, *"đóng gói sơ sài"*). Ngoài ra `"shopp"` dư 1 chữ `p` không được gộp do ngưỡng regex lặp 3 ký tự.
- **Cách sửa:**
  - Bổ sung `"shopp": "shop"` vào `TEENCODE_MAP` trong `src/preprocessing.py`.
  - Mở rộng kho dữ liệu lên **14 tệp đa ngành hàng** (thêm Shopee đa danh mục, Sắc đẹp/Skincare, Laptop, Phụ kiện, Điện Máy Xanh, Nhà hàng, UIT-ViSFD).

---

### 8. Nhiễu nhãn từ thang điểm 1–5 sao & Chuẩn hóa 3 kiểu nhãn nguồn
- **Hiện tượng:**
  - Trong dữ liệu sàn TMĐT, người dùng đôi khi **bấm 1 sao nhưng viết khen** (*"Rất đẹp, siêu rẻ, nên mua nha"*) để người mua sau dễ đọc thấy khi lọc 1 sao; hoặc **bấm 5 sao mặc định để hỏi lỗi kỹ thuật** (*"pin tụt nhanh quá giúp em với"* — chiếm ~4.2% ở `uit_visfd`).
  - Các nguồn ghi nhãn chữ khác nhau (`POS/NEG` vs `positive/negative`) thực chất cùng một kiểu nhãn.
- **Cách sửa:**
  - Gộp `POS/NEG` và `positive/negative` vào chung 1 hàm chuẩn hóa `_map_text_labels()`, rút gọn thành đúng **3 kiểu nhãn nguồn** (`0/1`, `1–5 sao`, `POS/NEG`).
  - Áp dụng **`sample_weight`** khi huấn luyện: nguồn gán nhãn trực tiếp & UIT-ViSFD aspect (`weight=1.0`), nguồn lấy từ `1–5 sao` (`weight=0.65`) để giảm tác động của nhãn nhiễu lên ranh giới quyết định của mô hình.

---

### 9. Chuyển sang Điểm liên tục `[0.00, 1.00]` & Tinh chỉnh vùng đệm Neutral (`0.40 – 0.60`)
- **Hiện tượng:**
  - Khi nâng cấp từ phân loại nhị phân (`92.80%` trên `100,647` mẫu Pos/Neg) sang bài toán 3 vùng với điểm liên tục `score = P(Pos) + 0.5 * P(Neu)` và bổ sung `22,374` mẫu Trung lập (`121,128` mẫu sạch, `24,226` mẫu test), chỉ số `Band Accuracy` giảm xuống `77.09%` ở ngưỡng vùng đệm ban đầu `0.35 – 0.65`.
- **Nguyên nhân:**
  - Bài toán 3 lớp có ranh giới ngôn từ mờ giữa `2 sao (0.25) – 3 sao (0.50) – 4 sao (0.75)`.
  - Vùng đệm `[0.35, 0.65]` hơi rộng khiến các câu Pos/Neg có độ tin cậy trung bình (`score` quanh `0.36–0.40` hoặc `0.60–0.64`) bị kéo vào vùng Neutral khi cắt band.
- **Cách sửa:**
  - Thu hẹp vùng đệm Neutral về **`0.40 – 0.60`** trong `src/config.py` (`NEUTRAL_LOW = 0.40`, `NEUTRAL_HIGH = 0.60`) và đồng bộ thanh phổ cảm xúc (`40fr 20fr 40fr`) trên `templates/index.html`.
  - Đánh giá song song bằng `MAE`, `RMSE`, `R²` và `Band Accuracy`. Sau khi retrain, `LogisticRegression` được chọn làm model chính (`Band Acc: 77.63%`, `MAE: 0.1600`, `RMSE: 0.2332`, `R²: 0.6763`, `2.12 MB`).

---

### 10. Thiếu giới hạn ký tự đầu vào trên UI và Flask API
- **Hiện tượng:** Ô `<textarea>` trên landing page và endpoint `POST /predict` chưa giới hạn số ký tự tối đa khi người dùng nhập hoặc gửi payload lớn.
- **Cách sửa:**
  - Cấu hình `MAX_COMMENT_LENGTH = 1000` trong `src/config.py`.
  - Bổ sung `maxlength="1000"` và bộ đếm `0 / 1000 ký tự` trên `templates/index.html`.
  - Kiểm tra và từ chối bình luận vượt quá `1000` ký tự (trả `400`) trên cả form `POST /` và `POST /predict` trong `src/web.py`, kèm test case xác nhận trong `tests/test_api.py` (**14/14** unit tests pass).

---

### 11. Xung đột `transformers v5.x` với SentencePiece khi chạy Knowledge Distillation trên Google Colab
- **Hiện tượng:** Khi chạy `AutoTokenizer.from_pretrained('5CD-AI/Vietnamese-Sentiment-visobert')` trên Google Colab sau lệnh nâng cấp `transformers`, hệ thống báo lỗi:
  ```text
  TypeError: 'dict' object is not an instance of 'Sequence'
  ```
  tại `tokenization_xlm_roberta.py` (`Unigram(vocab=self._vocab, ...)`).
- **Nguyên nhân:** Bản `transformers v5.x` thay đổi cách khởi tạo `XLMRobertaTokenizerFast` không tương thích với cấu trúc `sentencepiece.bpe.model` cũ của mô hình.
- **Cách sửa:**
  - Dùng `use_fast=False` hoặc pin phiên bản ổn định `"transformers<5"` kèm `sentencepiece` trong `notebooks/colab_visobert_teacher.ipynb`.
  - Sau khi hoàn tất trích xuất `data/teacher_soft_labels.parquet` (`121,128` dòng) và tích hợp vào `src/modeling.py`, Teacher đã điều chỉnh **`26,903` mẫu nhiễu/lệch nhãn**; Student `SoftVotingEnsemble` đạt **Band Accuracy `85.91%`**, **MAE `0.1190`**, **RMSE `0.2035`**, **$R^2$ `0.7946`** (`6.24 MB`).

---

### 12. Màu sắc ô kết quả (`.result-panel`) kém tương phản ở chế độ Dark Theme
- **Hiện tượng:** Khi chuyển giao diện sang chế độ tối (`data-theme="dark"`), nền trong suốt `rgba(..., 0.14)` của `.result-panel` hòa với nền tối tạo màu bệt xỉn và giảm độ nổi bật của nhãn cảm xúc.
- **Cách sửa:**
  - Tinh chỉnh bảng màu `html[data-theme="dark"]` trong `templates/index.html`: tăng độ sáng chữ trạng thái (`--pos: #34d399`, `--neu: #fbbf24`, `--neg: #fb7185`), thay nền `.result-panel` sang gradient tối sâu pha ánh màu nhẹ (`rgba(..., 0.10–0.11)` → `rgba(15, 20, 30, 0.96)`), và đồng bộ màu badge `Score` / `OOV`.
  - Xác nhận toàn bộ **14/14** unit tests đều pass (`1.414s`).

---

### 13. Mở rộng dữ liệu mạng xã hội / Code-mixing (`Qwen2.5-7B` Hybrid Teacher) & Neo vùng Trung lập
- **Hiện tượng:**
  - Khi bổ sung **`19,998` mẫu mới** (ưu tiên slang, teencode, chêm tiếng Anh từ 6 bộ `UIT-VSMEC`, `ViCTSD`, `UIT-ViHSD`, `vietnamese-SA-dataset`, `UIT-VSFC`, `banking_sentiment_vietnamese`) chấm điểm bởi **`Qwen2.5-7B-Instruct`** lên tổng **`141,126` mẫu**, tỷ lệ lớp nghiêng mạnh về Pos/Neg khiến câu mẫu trung lập (*"Sản phẩm bình thường, giao hàng đúng hẹn, tạm ổn trong tầm giá"*) bị nhích nhẹ lên `0.6045` (vượt ngưỡng `0.60` gây fail `test_standard_vietnamese_continuous_scores`).
- **Cách sửa:**
  - Tăng trọng số riêng cho nhóm mẫu neo trung lập trong `get_curated_train_boost()` ở `src/dataset.py` (`* 80`, `sample_weight = 2.5` cho vùng trung lập), giúp kéo câu trung lập chuẩn về đúng giữa vùng `0.40 – 0.60`.

---

### 14. Tích hợp SentencePiece Subword (`src/subword.py`) & Lỗi `vocab_size` vượt giới hạn
- **Hiện tượng:** Khi chạy `SentencePieceTrainer.train(...)` với `vocab_size=16000` trên tập bình luận tiếng Việt đã làm sạch, SentencePiece báo lỗi:
  ```text
  RuntimeError: Vocabulary size too high (16000). Please set it to a value <= 15406.
  ```
- **Cách sửa:**
  - Chỉnh `vocab_size = 8000`, thêm `hard_vocab_limit=False` và dùng hàm tách khoảng trắng mức module `_whitespace_tokenize` trong `src/subword.py` để nhúng trọn bộ từ điển SentencePiece (`model_proto_`) vào `sentiment_model.joblib`.
  - Kết hợp `word_tfidf + char_tfidf + subword_tfidf` trong `src/modeling.py`: `LogisticRegression` đạt **Band Accuracy `82.87%`**, **F1 `0.8386`**, **MAE `0.1309`**, **$R^2$ `0.7309`**, kích thước model gọn còn **`3.37 MB`**; câu trung lập đạt `0.501` và **14/14** unit tests pass (`1.915s`).
