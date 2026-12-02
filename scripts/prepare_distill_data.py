"""Export cleaned dataset to a compact Parquet file for Google Colab Teacher inference."""

from pathlib import Path
import sys

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import CLEANED_DATA_PATH, DATA_DIR  # noqa: E402

OUTPUT_PATH = DATA_DIR / "distill_input.parquet"


def main() -> None:
    if not CLEANED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {CLEANED_DATA_PATH}. Hãy chạy `python train.py` trước."
        )

    df = pd.read_csv(CLEANED_DATA_PATH)
    export_df = pd.DataFrame(
        {
            "row_id": range(len(df)),
            "raw_text": df["raw_text"].fillna("").astype(str),
            "score": df["score"].astype("float32"),
            "band": df["band"].astype("int8"),
            "source": df["source"].astype(str),
            "sample_weight": df["sample_weight"].astype("float32"),
        }
    )
    export_df.to_parquet(OUTPUT_PATH, index=False, compression="snappy")
    size_mb = OUTPUT_PATH.stat().st_size / (1024 * 1024)
    print(f"Đã xuất {len(export_df):,} mẫu -> {OUTPUT_PATH} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
