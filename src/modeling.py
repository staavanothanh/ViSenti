"""3-class calibrated probabilistic pipeline mapped to continuous score [0, 1]."""

import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge, SGDRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    LLM_TEACHER_LABELS_PATH,
    METRICS_PATH,
    MODEL_PATH,
    NEUTRAL_HIGH,
    NEUTRAL_LOW,
    RANDOM_STATE,
    TEACHER_LABELS_PATH,
    TEST_SIZE,
)
from src.dataset import get_curated_train_boost, load_and_merge_datasets, score_to_band
from src.preprocessing import clean_text, strip_accents, strip_partial_accents
from src.subword import SentencePieceTfidf


def build_features() -> FeatureUnion:
    """Build the 4-branch FeatureUnion (word + char_wb + SentencePiece subword + unaccented TF-IDF)."""
    return FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 3),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=35000,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    min_df=3,
                    max_features=35000,
                ),
            ),
            (
                "subword_tfidf",
                SentencePieceTfidf(
                    vocab_size=8000,
                    ngram_range=(1, 2),
                    max_features=35000,
                    min_df=2,
                ),
            ),
            (
                "unaccented_tfidf",
                TfidfVectorizer(
                    preprocessor=strip_accents,
                    ngram_range=(1, 3),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=35000,
                ),
            ),
        ]
    )


def build_pipeline(classifier) -> Pipeline:
    """Build a FeatureUnion + Classifier pipeline."""
    return Pipeline([("features", build_features()), ("clf", classifier)])


def probs_to_continuous_score(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Compute expected continuous score in [0, 1]: 0*P(Neg) + 0.5*P(Neu) + 1*P(Pos)."""
    idx = {int(c): i for i, c in enumerate(classes)}
    p_pos = proba[:, idx[1]] if 1 in idx else 0.0
    p_neu = proba[:, idx[2]] if 2 in idx else 0.0
    return np.clip(p_pos + 0.5 * p_neu, 0.0, 1.0)


def run_training() -> dict:
    """Train 3-class calibrated models, evaluate MAE/RMSE/R2/BandAcc, and save via Joblib."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=== BƯỚC 1: ĐỌC & CHUẨN HÓA DỮ LIỆU LIÊN TỤC [0, 1] ===")
    df, data_stats = load_and_merge_datasets()
    if TEACHER_LABELS_PATH.exists():
        teacher_df = pd.read_parquet(TEACHER_LABELS_PATH).sort_values("row_id").reset_index(drop=True)
        distill_input_path = TEACHER_LABELS_PATH.parent / "distill_input.parquet"
        if len(teacher_df) == len(df):
            raw_disagreement = int((df["band"].values != teacher_df["teacher_band"].values).sum())
            df["score"] = teacher_df["teacher_score"].astype(float).values
            df["band"] = teacher_df["teacher_band"].astype(int).values
            df["sample_weight"] = 1.0
            data_stats["distilled_from"] = "5CD-AI/Vietnamese-Sentiment-visobert"
            data_stats["teacher_relabelled_count"] = raw_disagreement
            print(
                f"[Knowledge Distillation] Áp dụng soft-labels từ Teacher "
                f"(điều chỉnh {raw_disagreement:,} mẫu nhiễu/lệch nhãn)."
            )
        elif distill_input_path.exists():
            distill_in = pd.read_parquet(distill_input_path, columns=["row_id", "raw_text"])
            merged_t = distill_in.merge(
                teacher_df[["row_id", "teacher_score", "teacher_band"]], on="row_id", how="inner"
            ).drop_duplicates(subset=["raw_text"], keep="first")
            score_map = dict(zip(merged_t["raw_text"], merged_t["teacher_score"].astype(float)))
            band_map = dict(zip(merged_t["raw_text"], merged_t["teacher_band"].astype(int)))

            mapped_score = df["raw_text"].map(score_map)
            mapped_band = df["raw_text"].map(band_map)
            mask = mapped_score.notna() & mapped_band.notna()
            matched = int(mask.sum())
            raw_disagreement = int((df.loc[mask, "band"].values != mapped_band.loc[mask].astype(int).values).sum())
            df.loc[mask, "score"] = mapped_score.loc[mask].astype(float)
            df.loc[mask, "band"] = mapped_band.loc[mask].astype(int)
            df.loc[mask, "sample_weight"] = 1.0
            data_stats["distilled_from"] = "5CD-AI/Vietnamese-Sentiment-visobert"
            data_stats["teacher_relabelled_count"] = raw_disagreement
            print(
                f"[Knowledge Distillation] Áp dụng soft-labels từ Teacher "
                f"(khớp {matched:,}/{len(df):,} mẫu, điều chỉnh {raw_disagreement:,} mẫu nhiễu/lệch nhãn)."
            )
    if LLM_TEACHER_LABELS_PATH.exists():
        llm_df = pd.read_parquet(LLM_TEACHER_LABELS_PATH)
        existing_clean = set(df["clean_text"].dropna())
        llm_rows = pd.DataFrame(
            {
                "raw_text": llm_df["raw_text"].fillna("").astype(str),
                "clean_text": llm_df["clean_text"].fillna("").astype(str),
                "score": llm_df["teacher_score"].astype(float),
                "band": llm_df["teacher_band"].astype(int),
                "source": llm_df["source"].astype(str),
                "sample_weight": 1.0,
            }
        )
        llm_rows = llm_rows[
            (llm_rows["clean_text"].str.len() >= 4) & (~llm_rows["clean_text"].isin(existing_clean))
        ].drop_duplicates(subset=["clean_text"])
        if not llm_rows.empty:
            df = pd.concat([df, llm_rows], ignore_index=True)
            data_stats["total_raw_files"] = int(data_stats.get("total_raw_files", 14)) + 6
            data_stats["llm_distill_samples"] = int(len(llm_rows))
            prev_distill = data_stats.get("distilled_from")
            data_stats["distilled_from"] = (
                f"{prev_distill} + Qwen2.5-7B-Instruct" if prev_distill else "Qwen2.5-7B-Instruct"
            )
            print(f"[LLM Teacher] Bổ sung {len(llm_rows):,} mẫu mới (teencode/slang/code-mixing).")

    data_stats["total_after_clean"] = int(len(df))
    data_stats["positive_count"] = int((df["band"] == 1).sum())
    data_stats["neutral_count"] = int((df["band"] == 2).sum())
    data_stats["negative_count"] = int((df["band"] == 0).sum())
    print(
        f"Tổng {data_stats['total_raw_files']} file dữ liệu gốc: {data_stats['total_raw_rows']:,} mẫu | "
        f"Sau làm sạch & lọc trùng: {data_stats['total_after_clean']:,} mẫu "
        f"(Pos: {data_stats['positive_count']:,} | Neu: {data_stats['neutral_count']:,} | Neg: {data_stats['negative_count']:,})"
    )

    (
        X_train,
        X_test,
        X_train_raw,
        X_test_raw,
        y_train_band,
        y_test_band,
        y_train_score,
        y_test_score,
        w_train,
        _,
    ) = train_test_split(
        df["clean_text"],
        df["raw_text"],
        df["band"],
        df["score"],
        df["sample_weight"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["band"],
    )

    # 30% Dual-View Accent-Drop Augmentation strictly on X_train (15% full, 15% partial)
    aug_rng = np.random.default_rng(RANDOM_STATE)
    aug_n = int(len(X_train) * 0.30)
    aug_indices = aug_rng.choice(len(X_train), size=aug_n, replace=False)
    split_point = aug_n // 2
    full_idx = aug_indices[:split_point]
    partial_idx = aug_indices[split_point:]

    aug_texts: list[str] = []
    aug_bands: list[int] = []
    aug_scores: list[float] = []
    aug_weights: list[float] = []

    for idx in full_idx:
        cleaned_aug = clean_text(strip_accents(str(X_train_raw.iloc[idx])))
        if len(cleaned_aug) >= 3:
            aug_texts.append(cleaned_aug)
            aug_bands.append(int(y_train_band.iloc[idx]))
            aug_scores.append(float(y_train_score.iloc[idx]))
            aug_weights.append(0.75)

    for idx in partial_idx:
        cleaned_aug = clean_text(strip_partial_accents(str(X_train_raw.iloc[idx]), ratio=0.5, rng=aug_rng))
        if len(cleaned_aug) >= 3:
            aug_texts.append(cleaned_aug)
            aug_bands.append(int(y_train_band.iloc[idx]))
            aug_scores.append(float(y_train_score.iloc[idx]))
            aug_weights.append(0.75)

    X_boost, y_boost_score, w_boost = get_curated_train_boost()
    y_boost_band = y_boost_score.apply(score_to_band)
    X_train = pd.concat([X_train, pd.Series(aug_texts), X_boost], ignore_index=True)
    y_train_band = pd.concat([y_train_band, pd.Series(aug_bands), y_boost_band], ignore_index=True)
    y_train_score = pd.concat([y_train_score, pd.Series(aug_scores), y_boost_score], ignore_index=True)
    w_train = pd.concat([w_train, pd.Series(aug_weights), w_boost], ignore_index=True)
    data_stats["unaccented_aug_samples"] = int(len(aug_texts))
    data_stats["curated_train_boost"] = int(len(X_boost))

    print("\n=== BƯỚC 2: TRÍCH XUẤT ĐẶC TRƯNG & HUẤN LUYỆN STUDENT MODELS → CONTINUOUS SCORE [0, 1] ===")
    features = build_features()
    X_train_vec = features.fit_transform(X_train)
    X_test_vec = features.transform(X_test)
    print(f"Đã vector hóa FeatureUnion 4 nhánh: train={X_train_vec.shape}, test={X_test_vec.shape}")

    candidates = {
        "CalibratedLinearSVC": (
            "band",
            CalibratedClassifierCV(
                LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE), cv=2
            ),
        ),
        "LogisticRegression": (
            "band",
            LogisticRegression(max_iter=500, tol=5e-4, C=2.0, class_weight="balanced"),
        ),
        "SoftVotingEnsemble": (
            "band",
            VotingClassifier(
                estimators=[
                    ("svc", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE), cv=2)),
                    ("lr", LogisticRegression(max_iter=500, tol=5e-4, C=2.0, class_weight="balanced")),
                ],
                voting="soft",
                weights=[0.6, 1.4],
            ),
        ),
        "RidgeDistill": (
            "score",
            Ridge(alpha=1.5, random_state=RANDOM_STATE),
        ),
        "HuberSGDDistill": (
            "score",
            SGDRegressor(loss="huber", alpha=1e-5, max_iter=1000, tol=1e-4, random_state=RANDOM_STATE),
        ),
    }

    best_name = None
    best_clf = None
    best_band_acc = -1.0
    comparison = {}

    for name, (target_type, clf) in candidates.items():
        y_target = y_train_score if target_type == "score" else y_train_band
        clf.fit(X_train_vec, y_target, sample_weight=w_train)

        if target_type == "score":
            cont_scores = np.clip(clf.predict(X_test_vec), 0.0, 1.0)
        else:
            proba = clf.predict_proba(X_test_vec)
            classes = clf.classes_
            cont_scores = probs_to_continuous_score(proba, classes)
        pred_bands = np.array([score_to_band(s) for s in cont_scores])

        mae = mean_absolute_error(y_test_score, cont_scores)
        rmse = root_mean_squared_error(y_test_score, cont_scores)
        r2 = r2_score(y_test_score, cont_scores)
        band_acc = accuracy_score(y_test_band, pred_bands)
        weighted_f1 = f1_score(y_test_band, pred_bands, average="weighted")

        comparison[name] = {
            "mae": round(float(mae), 4),
            "rmse": round(float(rmse), 4),
            "r2": round(float(r2), 4),
            "band_accuracy": round(float(band_acc), 4),
            "weighted_f1": round(float(weighted_f1), 4),
        }
        print(
            f"- {name:20s} | Band Acc: {band_acc:.4f} | F1: {weighted_f1:.4f} | "
            f"MAE: {mae:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f}"
        )

        if band_acc > best_band_acc:
            best_band_acc = band_acc
            best_name = name
            best_clf = clf

    best_pipeline = Pipeline([("features", features), ("clf", best_clf)])
    best_stats = comparison[best_name]
    print(f"\nMô hình được chọn: {best_name} (Band Acc={best_stats['band_accuracy']:.4f}, MAE={best_stats['mae']:.4f})")

    # 3-View Test Evaluation (Accented / Partial-accent / Unaccented)
    eval_rng = np.random.default_rng(RANDOM_STATE + 1)
    X_test_partial = pd.Series(
        [clean_text(strip_partial_accents(str(t), ratio=0.5, rng=eval_rng)) for t in X_test_raw]
    )
    X_test_unaccented = pd.Series([clean_text(strip_accents(str(t))) for t in X_test_raw])

    def _eval_view(x_eval: pd.Series) -> tuple[float, float]:
        if hasattr(best_pipeline, "predict_proba"):
            proba_v = best_pipeline.predict_proba(x_eval)
            classes_v = best_pipeline.named_steps["clf"].classes_
            scores_v = probs_to_continuous_score(proba_v, classes_v)
        else:
            scores_v = np.clip(best_pipeline.predict(x_eval), 0.0, 1.0)
        bands_v = np.array([score_to_band(s) for s in scores_v])
        return round(float(accuracy_score(y_test_band, bands_v)), 4), round(
            float(mean_absolute_error(y_test_score, scores_v)), 4
        )

    partial_acc, partial_mae = _eval_view(X_test_partial)
    unacc_acc, unacc_mae = _eval_view(X_test_unaccented)
    print(
        f"Đánh giá 3 chế độ ({best_name}):\n"
        f"  - Có dấu gốc (Accented)     | Band Acc: {best_stats['band_accuracy']:.4f} | MAE: {best_stats['mae']:.4f}\n"
        f"  - Nửa dấu (Partial 50%)     | Band Acc: {partial_acc:.4f} | MAE: {partial_mae:.4f}\n"
        f"  - Không dấu 100% (Unaccent) | Band Acc: {unacc_acc:.4f} | MAE: {unacc_mae:.4f}"
    )

    print("\n=== BƯỚC 3: LƯU MODEL BẰNG JOBLIB & LOAD LẠI ===")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH, compress=3)
    model_size_mb = round(MODEL_PATH.stat().st_size / (1024 * 1024), 2)
    print(f"Đã lưu model tại: {MODEL_PATH} ({model_size_mb} MB)")

    metrics_payload = {
        "mode": "calibrated_continuous",
        "best_model": best_name,
        "mae": best_stats["mae"],
        "rmse": best_stats["rmse"],
        "r2": best_stats["r2"],
        "band_accuracy": best_stats["band_accuracy"],
        "weighted_f1": best_stats["weighted_f1"],
        "unaccented_eval": {
            "partial_accent_band_acc": partial_acc,
            "partial_accent_mae": partial_mae,
            "unaccented_band_acc": unacc_acc,
            "unaccented_mae": unacc_mae,
        },
        "thresholds": {"neutral_low": NEUTRAL_LOW, "neutral_high": NEUTRAL_HIGH},
        "comparison": comparison,
        "data_stats": data_stats,
        "model_size_mb": model_size_mb,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    reloaded_model = joblib.load(MODEL_PATH)
    print("Load lại model thành công! Kiểm thử nhanh:")
    for sample in [
        "Sản phẩm xài rất mượt, pin trâu, đáng tiền",
        "Sản phẩm bình thường, giao hàng đúng hẹn, tạm ổn trong tầm giá",
        "Ship nhanh nhưng quality hơi fail, không đáng tiền",
        "Đẹp xuất sắc luôn á, mặc đúng 1 lần rách luôn",
        "Xấu điên đảo, lỡ tay mua hẳn 3 cái rồi",
        "shopp giao hàng nhanh đóng gói cẩn thận sẽ ủng hộ  shopp",
        "Chất lượng sản phẩm này khá tệ, tôi đã dùng nó được 2 tuần và bây giờ bị lỗi gì đó k phát đc âm thanh, một chiếc tôi mua trên tiktok shop với giá 50k mà dùng đc cả năm và rồi bị hư vì ngấm nước, còn chiếc này tôi đã cố giữ nó thật cẩn thận mà vẫn bị hư một cách vô lý, mong shop hãy quan tâm đến chất lượng sản phẩm hơn 😒",
        "dep xuat sac luon a, moi mac 3 lan ma rach roi",
        "sp này khong dep lam mà cost hoi cao, mn k nên mua nhé",
    ]:
        cleaned = clean_text(sample)
        if hasattr(reloaded_model, "predict_proba"):
            classes = reloaded_model.named_steps["clf"].classes_
            proba = reloaded_model.predict_proba([cleaned])
            score = float(probs_to_continuous_score(proba, classes)[0])
        else:
            score = float(np.clip(reloaded_model.predict([cleaned])[0], 0.0, 1.0))
        zone = "Positive" if score >= NEUTRAL_HIGH else "Negative" if score <= NEUTRAL_LOW else "Neutral"
        print(f"  [{zone:8s} | score={score:.3f}] {sample[:70]}")

    return metrics_payload
