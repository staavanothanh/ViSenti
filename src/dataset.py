"""Dataset loading, 3-schema continuous score [0, 1] normalization, and sample_weight."""

import pandas as pd

from src.config import CLEANED_DATA_PATH, NEUTRAL_HIGH, NEUTRAL_LOW, RANDOM_STATE, RAW_DATA_DIR
from src.preprocessing import clean_text, strip_accents

_TEXT_SCORE_MAP = {
    "pos": 1.0,
    "positive": 1.0,
    "neu": 0.5,
    "neutral": 0.5,
    "neg": 0.0,
    "negative": 0.0,
}

_STAR_SCORE_MAP = {
    1: 0.0,
    2: 0.25,
    3: 0.5,
    4: 0.75,
    5: 1.0,
}


def score_to_band(score: float) -> int:
    """Convert continuous score [0, 1] into decision band: 0=Neg, 2=Neu, 1=Pos."""
    if score >= NEUTRAL_HIGH:
        return 1
    if score <= NEUTRAL_LOW:
        return 0
    return 2


def _map_binary(df: pd.DataFrame, text_col: str, label_col: str, source: str, weight: float = 1.0) -> tuple[pd.DataFrame, int]:
    """Schema 1: Binary labels (0 -> 0.0, 1 -> 1.0)."""
    raw_count = len(df)
    sub = df[df[label_col].isin([0, 1])].copy()
    sub["score"] = sub[label_col].astype(float)
    sub = sub.rename(columns={text_col: "raw_text"})
    sub["source"] = source
    sub["sample_weight"] = weight
    return sub[["raw_text", "score", "source", "sample_weight"]], raw_count


def _map_stars(df: pd.DataFrame, text_col: str, star_col: str, source: str, weight: float = 0.65) -> tuple[pd.DataFrame, int]:
    """Schema 2: 1-5 star ratings mapped to [0.0, 0.25, 0.50, 0.75, 1.0] with lower weight."""
    raw_count = len(df)
    sub = df[df[star_col].isin([1, 2, 3, 4, 5])].copy()
    sub["score"] = sub[star_col].map(_STAR_SCORE_MAP)
    sub = sub.rename(columns={text_col: "raw_text"})
    sub["source"] = source
    sub["sample_weight"] = weight
    return sub[["raw_text", "score", "source", "sample_weight"]], raw_count


def _map_text_labels(df: pd.DataFrame, text_col: str, label_col: str, source: str, weight: float = 1.0) -> tuple[pd.DataFrame, int]:
    """Schema 3: Unified text labels (POS/NEU/NEG & positive/neutral/negative)."""
    raw_count = len(df)
    norm_lbl = df[label_col].astype(str).str.strip().str.lower()
    mask = norm_lbl.isin(_TEXT_SCORE_MAP.keys())
    sub = df[mask].copy()
    sub["score"] = norm_lbl[mask].map(_TEXT_SCORE_MAP)
    sub = sub.rename(columns={text_col: "raw_text"})
    sub["source"] = source
    sub["sample_weight"] = weight
    return sub[["raw_text", "score", "source", "sample_weight"]], raw_count


def _map_uit_visfd(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Map UIT-ViSFD human-annotated aspect labels to 0.0 / 0.5 / 1.0."""
    raw_count = len(df)
    lbl_str = df["label"].astype(str)
    has_pos = lbl_str.str.contains("#Positive", na=False)
    has_neg = lbl_str.str.contains("#Negative", na=False)
    has_neu = lbl_str.str.contains("#Neutral", na=False)

    pure_pos = has_pos & ~has_neg
    pure_neg = has_neg & ~has_pos
    neutral_or_mixed = (has_pos & has_neg) | (~has_pos & ~has_neg & has_neu)

    parts = []
    for mask, val in [(pure_pos, 1.0), (pure_neg, 0.0), (neutral_or_mixed, 0.5)]:
        sub = df[mask].copy()
        sub["score"] = val
        sub["sample_weight"] = 1.0
        parts.append(sub)

    out = pd.concat(parts, ignore_index=True).rename(columns={"comment": "raw_text"})
    out["source"] = "uit_visfd"
    return out[["raw_text", "score", "source", "sample_weight"]], raw_count


def load_and_merge_datasets() -> tuple[pd.DataFrame, dict]:
    """Load all 14 multi-category datasets into continuous [0.0, 1.0] scores."""
    stats = {"total_raw_files": 14, "label_schemas": 3}
    frames: list[pd.DataFrame] = []
    total_raw_rows = 0

    # 1-2. sepidmnorozy
    df_sep_raw = pd.concat(
        [
            pd.read_csv(RAW_DATA_DIR / "sepidmnorozy_train.csv"),
            pd.read_csv(RAW_DATA_DIR / "sepidmnorozy_test.csv"),
        ],
        ignore_index=True,
    )
    df_sep, sep_raw = _map_binary(df_sep_raw, "text", "label", "sepidmnorozy", weight=1.0)
    stats["sepidmnorozy_raw"] = sep_raw
    total_raw_rows += sep_raw
    frames.append(df_sep)

    # 3. anotherpolarbear (1-5 stars, including 3 stars -> 0.5)
    df_bear, bear_raw = _map_stars(
        pd.read_csv(RAW_DATA_DIR / "anotherpolarbear_train.csv"), "comment", "label", "anotherpolarbear", weight=0.65
    )
    stats["anotherpolarbear_raw"] = bear_raw
    total_raw_rows += bear_raw
    frames.append(df_bear)

    # 4. viethq1906 (positive/neutral/negative)
    df_emo, emo_raw = _map_text_labels(
        pd.read_csv(RAW_DATA_DIR / "viethq1906_emoticon.csv"), "content", "sentiment_label", "viethq1906", weight=1.0
    )
    stats["viethq1906_raw"] = emo_raw
    total_raw_rows += emo_raw
    frames.append(df_emo)

    # 5. Shopee Multi-Category Reviews (POS/NEU/NEG)
    df_shopee, shopee_raw = _map_text_labels(
        pd.read_csv(RAW_DATA_DIR / "shopee_reviews.csv"), "content", "label", "shopee_reviews", weight=1.0
    )
    stats["shopee_raw"] = shopee_raw
    total_raw_rows += shopee_raw
    frames.append(df_shopee)

    # 6. Shopee Skincare & Beauty (balanced sample: 10k Pos, 10k Neg, 5k Neu)
    df_skin_raw = pd.read_csv(RAW_DATA_DIR / "shopee_skincare_merged.csv", usecols=["comment", "rating_star"])
    df_skin, skin_raw = _map_stars(df_skin_raw, "comment", "rating_star", "shopee_skincare", weight=0.65)
    stats["shopee_skincare_raw"] = skin_raw
    total_raw_rows += skin_raw
    skin_pos = df_skin[df_skin["score"] >= NEUTRAL_HIGH].sample(
        n=min(10000, (df_skin["score"] >= NEUTRAL_HIGH).sum()), random_state=RANDOM_STATE
    )
    skin_neg = df_skin[df_skin["score"] <= NEUTRAL_LOW].sample(
        n=min(10000, (df_skin["score"] <= NEUTRAL_LOW).sum()), random_state=RANDOM_STATE
    )
    skin_neu = df_skin[(df_skin["score"] > NEUTRAL_LOW) & (df_skin["score"] < NEUTRAL_HIGH)].sample(
        n=min(5000, ((df_skin["score"] > NEUTRAL_LOW) & (df_skin["score"] < NEUTRAL_HIGH)).sum()),
        random_state=RANDOM_STATE,
    )
    frames.extend([skin_pos, skin_neg, skin_neu])

    # 7-9. TGDD Laptop, Phone & Accessories Reviews
    tgdd_raw_count = 0
    for fn, src in [
        ("tgdd_laptop_reviews.csv", "tgdd_laptop"),
        ("tgdd_phone_reviews.csv", "tgdd_phone"),
        ("tgdd_phukien_reviews.csv", "tgdd_phukien"),
    ]:
        df_sub, cnt = _map_stars(pd.read_csv(RAW_DATA_DIR / fn), "content", "stars", src, weight=0.65)
        tgdd_raw_count += cnt
        frames.append(df_sub)
    stats["tgdd_multi_raw"] = tgdd_raw_count
    total_raw_rows += tgdd_raw_count

    # 10-12. UIT-ViSFD
    visfd_raw_count = 0
    for fn in ["uit_visfd_train.csv", "uit_visfd_dev.csv", "uit_visfd_test.csv"]:
        df_sub, cnt = _map_uit_visfd(pd.read_csv(RAW_DATA_DIR / fn))
        visfd_raw_count += cnt
        frames.append(df_sub)
    stats["uit_visfd_raw"] = visfd_raw_count
    total_raw_rows += visfd_raw_count

    # 13. Vietnamese Restaurant Reviews (0=Neg, 1=Pos, 2=Neu -> 0.5)
    df_rest_raw = pd.read_parquet(RAW_DATA_DIR / "restaurant_reviews.parquet")
    stats["restaurant_raw"] = len(df_rest_raw)
    total_raw_rows += len(df_rest_raw)
    df_rest = df_rest_raw[df_rest_raw["label"].isin([0, 1, 2])].copy()
    df_rest["score"] = df_rest["label"].map({0: 0.0, 1: 1.0, 2: 0.5})
    df_rest = df_rest.rename(columns={"review": "raw_text"})
    df_rest["source"] = "restaurant_reviews"
    df_rest["sample_weight"] = 1.0
    frames.append(df_rest[["raw_text", "score", "source", "sample_weight"]])

    # 14. Dien May Xanh Home Appliances & Electronics
    df_dmx, dmx_raw = _map_stars(
        pd.read_parquet(RAW_DATA_DIR / "dienmayxanh_reviews.parquet"), "text", "rating", "dienmayxanh", weight=0.65
    )
    stats["dienmayxanh_raw"] = dmx_raw
    total_raw_rows += dmx_raw
    frames.append(df_dmx)

    stats["total_raw_rows"] = total_raw_rows
    stats["ecommerce_group_raw"] = stats["shopee_raw"] + stats["shopee_skincare_raw"]
    stats["electronics_group_raw"] = (
        stats["anotherpolarbear_raw"] + stats["tgdd_multi_raw"] + stats["uit_visfd_raw"] + stats["dienmayxanh_raw"]
    )
    stats["social_food_group_raw"] = stats["sepidmnorozy_raw"] + stats["viethq1906_raw"] + stats["restaurant_raw"]

    merged = pd.concat(frames, ignore_index=True)
    stats["total_before_clean"] = len(merged)

    merged = merged.dropna(subset=["raw_text", "score"]).copy()
    merged["clean_text"] = merged["raw_text"].astype(str).apply(clean_text)
    merged = merged[merged["clean_text"].str.len() >= 3].copy()

    merged = merged.sort_values(by="sample_weight", ascending=False)
    final_df = merged.drop_duplicates(subset=["clean_text"], keep="first").reset_index(drop=True)
    final_df["band"] = final_df["score"].apply(score_to_band)

    stats["total_after_clean"] = len(final_df)
    stats["positive_count"] = int((final_df["band"] == 1).sum())
    stats["neutral_count"] = int((final_df["band"] == 2).sum())
    stats["negative_count"] = int((final_df["band"] == 0).sum())

    CLEANED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(CLEANED_DATA_PATH, index=False, encoding="utf-8-sig")
    return final_df, stats


def get_curated_train_boost() -> tuple[pd.Series, pd.Series, pd.Series]:
    """Curated Vietnamese code-mixing, sarcasm & neutral examples injected ONLY into X_train."""
    curated_samples = [
        ("Ship nhanh nhưng quality hơi fail, không đáng tiền", 0.05),
        ("Delivery nhanh nhưng service quá tệ, rất thất vọng", 0.05),
        ("Packaging đẹp mà product bên trong bị lỗi, quá fail", 0.05),
        ("Giá hơi high mà chất lượng low quá, không recommend", 0.05),
        ("Review toàn seeding chứ thực tế bad lắm", 0.05),
        ("Order size M mà giao nhầm, support trả lời chậm", 0.10),
        ("Hàng đẹp xuất sắc, quality quá đỉnh, highly recommend", 0.95),
        ("Ship siêu fast, đóng gói careful, rất hài lòng", 0.95),
        ("Service tuyệt vời, nhân viên friendly và nhiệt tình", 0.95),
        ("Giá hợp lý mà chất lượng xịn xò, 10 điểm", 0.95),
        ("Đẹp xuất sắc luôn á, mặc đúng 1 lần rách luôn", 0.05),
        ("Tuyệt vời quá trời, đợi giao hàng có 2 tiếng đồng hồ chứ mấy", 0.05),
        ("Xịn quá cơ, vừa bóc hộp ra đã gãy làm đôi", 0.05),
        ("Tốt ghê gớm, dùng được đúng 2 hôm thì hỏng luôn", 0.05),
        ("Chất lượng đỉnh cao, mua về làm giẻ lau luôn", 0.05),
        ("Quá hài lòng luôn, nhắn tin 3 ngày không thèm trả lời", 0.05),
        ("Xấu điên đảo, lỡ tay mua hẳn 3 cái rồi", 0.90),
        ("Chê nha, bán gì mà đẹp quá làm tốn tiền mua hoài", 0.90),
        ("Quá đáng lắm luôn, giao nhanh làm chưa kịp chuẩn bị tiền", 0.90),
        ("Tức ghê, đồ xịn quá mặc hoài không chịu hư để mua cái mới", 0.90),
        ("Bực mình thật sự, ngon quá ăn hết sạch không chừa miếng nào", 0.90),
        ("Sản phẩm bình thường, giao hàng đúng hẹn, tạm ổn trong tầm giá", 0.50),
        ("Mặc cũng tạm được, không quá xuất sắc nhưng chấp nhận được", 0.50),
        ("Chất lượng trung bình, tiền nào của nấy thôi", 0.50),
    ]
    unaccented_curated = [(strip_accents(text), score) for text, score in curated_samples]
    df_c = pd.DataFrame(curated_samples * 80 + unaccented_curated * 40, columns=["raw_text", "score"])
    df_c["clean_text"] = df_c["raw_text"].apply(clean_text)
    df_c["sample_weight"] = df_c["score"].apply(lambda s: 4.5 if 0.40 < s < 0.60 else 1.5)
    return df_c["clean_text"], df_c["score"], df_c["sample_weight"]
