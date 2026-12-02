"""Portable SentencePiece subword TF-IDF transformer embeddable inside Joblib pipelines."""

from pathlib import Path
import tempfile

import sentencepiece as spm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer


def _whitespace_tokenize(text: str) -> list[str]:
    return text.split()


class SentencePieceTfidf(BaseEstimator, TransformerMixin):
    """Trains a SentencePiece unigram tokenizer and vectorizes subword 1-2 grams via TF-IDF."""

    def __init__(
        self,
        vocab_size: int = 8000,
        model_type: str = "unigram",
        ngram_range: tuple[int, int] = (1, 2),
        max_features: int = 35000,
        min_df: int = 2,
    ):
        self.vocab_size = vocab_size
        self.model_type = model_type
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df

    def _get_processor(self) -> spm.SentencePieceProcessor:
        if not hasattr(self, "_sp") or self._sp is None:
            self._sp = spm.SentencePieceProcessor(model_proto=self.model_proto_)
        return self._sp

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_sp"] = None
        return state

    def fit(self, X, y=None):
        texts = [str(t).strip() for t in X if str(t).strip()]
        with tempfile.TemporaryDirectory() as tmpdir:
            corpus_path = Path(tmpdir) / "corpus.txt"
            prefix_path = Path(tmpdir) / "spm"
            corpus_path.write_text("\n".join(texts), encoding="utf-8")

            # Fallback if tiny test corpus has fewer unique tokens than vocab_size
            effective_vocab = min(self.vocab_size, max(200, len(set(" ".join(texts).split())) + 100))
            spm.SentencePieceTrainer.train(
                input=str(corpus_path),
                model_prefix=str(prefix_path),
                vocab_size=effective_vocab,
                model_type=self.model_type,
                character_coverage=0.9995,
                normalization_rule_name="identity",
                hard_vocab_limit=False,
                minloglevel=2,
            )
            self.model_proto_ = Path(f"{prefix_path}.model").read_bytes()

        self._sp = spm.SentencePieceProcessor(model_proto=self.model_proto_)
        tokenized = self._encode_batch(X)
        self.tfidf_ = TfidfVectorizer(
            tokenizer=_whitespace_tokenize,
            preprocessor=None,
            lowercase=False,
            token_pattern=None,
            ngram_range=self.ngram_range,
            sublinear_tf=True,
            min_df=self.min_df,
            max_features=self.max_features,
        )
        self.tfidf_.fit(tokenized)
        return self

    def _encode_batch(self, X) -> list[str]:
        sp = self._get_processor()
        return [" ".join(sp.encode(str(t), out_type=str)) for t in X]

    def transform(self, X):
        tokenized = self._encode_batch(X)
        return self.tfidf_.transform(tokenized)
