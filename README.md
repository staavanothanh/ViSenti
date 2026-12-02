# ViSenti — Vietnamese Sentiment Analysis Demo (Session 9)

Demo hoàn chỉnh quy trình **Model Deployment & Maintenance** (Session 9): Đọc & làm sạch dữ liệu → Huấn luyện & đánh giá mô hình → Đóng gói bằng **Joblib** → Phục vụ qua **Flask Web API & Landing Page**.

## Cấu trúc thư mục (Modular Architecture)
- `app.py` — Entrypoint chạy Flask server (`python app.py`)
- `train.py` — Entrypoint chạy toàn bộ quy trình làm sạch, train và lưu model (`python train.py`)
- `requirements.txt` — Danh sách thư viện cần thiết
- `src/` — Mã nguồn chính được chia module rõ ràng:
  - `config.py` — Đường dẫn và hằng số cấu hình dùng chung
  - `preprocessing.py` — Chuẩn hóa Unicode, emoticons và từ điển teencode (`clean_text`)
  - `dataset.py` — Tải, hợp nhất schema 3 bộ dữ liệu và chuẩn bị dữ liệu huấn luyện
  - `modeling.py` — Xây dựng Pipeline (`FeatureUnion` + Classifier), đánh giá và lưu/nạp Joblib
  - `predictor.py` — `SentimentService` nạp model & metadata để suy luận
  - `web.py` — Flask App Factory (`create_app`) định nghĩa các route `/`, `/predict`, `/health`
- `tests/` — Bộ kiểm thử tự động tách theo từng tầng:
  - `test_preprocessing.py` — Unit test hàm làm sạch văn bản
  - `test_model.py` — Unit test nạp model Joblib và dự đoán tiếng Việt / code-mixing / nói ngược
  - `test_api.py` — Integration test Flask routes, HTML form, JSON API và static assets
- `data/raw/` & `data/cleaned_sentiment.csv` — Dữ liệu gốc từ Hugging Face và bản đã làm sạch
- `models/` — Tệp `sentiment_model.joblib` và `metrics.json`
- `templates/` & `static/` — Giao diện Landing Page (Light/Dark theme) cùng icons/diagrams
- `ERROR_LOG.md` — Nhật ký các lỗi gặp phải và cách khắc phục

## Cách chạy demo & kiểm thử
```powershell
cd d:\Learning_Programing\Semester2\FML\edunect\demo_sentiment

# 1. Chạy toàn bộ unit & integration tests
python -m unittest discover -s tests -v

# 2. (Tùy chọn) Train lại model từ đầu
python train.py

# 3. Khởi động Web App
python app.py
```
Mở trình duyệt tại: **http://127.0.0.1:5000**
