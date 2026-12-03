"""Flask application factory and HTTP route definitions."""

from flask import Flask, jsonify, render_template, request, send_from_directory

from src.config import MAX_COMMENT_LENGTH, STATIC_DIR, TEMPLATES_DIR
from src.predictor import SentimentService


def create_app(service: SentimentService | None = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder=str(TEMPLATES_DIR),
        static_folder=str(STATIC_DIR),
    )
    sentiment_service = service or SentimentService()

    @app.route("/", methods=["GET", "POST"])
    def index():
        result = None
        error = None
        comment_text = ""

        if request.method == "POST":
            comment_text = request.form.get("comment", "").strip()
            if not comment_text:
                error = "Vui lòng nhập bình luận tiếng Việt trước khi phân tích."
            elif len(comment_text) > MAX_COMMENT_LENGTH:
                error = f"Bình luận vượt quá giới hạn {MAX_COMMENT_LENGTH} ký tự."
            else:
                try:
                    result = sentiment_service.predict(comment_text)
                except ValueError as exc:
                    error = str(exc)

        return render_template(
            "index.html",
            metrics=sentiment_service.metrics,
            drift=sentiment_service.get_drift_summary(),
            result=result,
            error=error,
            comment_text=comment_text,
            max_comment_length=MAX_COMMENT_LENGTH,
        )

    @app.route("/predict", methods=["POST"])
    def predict_api():
        payload = request.get_json(silent=True) or {}
        raw_text = str(payload.get("comment") or payload.get("text") or "").strip()

        if not raw_text:
            return jsonify({"error": "Thiếu trường 'comment' hoặc nội dung rỗng."}), 400
        if len(raw_text) > MAX_COMMENT_LENGTH:
            return jsonify({"error": f"Bình luận vượt quá giới hạn {MAX_COMMENT_LENGTH} ký tự."}), 400

        try:
            return jsonify(sentiment_service.predict(raw_text)), 200
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 422

    @app.route("/drift", methods=["GET"])
    def drift_api():
        return jsonify(sentiment_service.get_drift_summary()), 200

    @app.route("/favicon.ico")
    def favicon():
        return send_from_directory(
            str(STATIC_DIR / "icons"),
            "favicon.svg",
            mimetype="image/svg+xml",
        )

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "ok",
            "model_loaded": sentiment_service.model is not None,
            "model_type": sentiment_service.metrics.get("best_model", "Pipeline"),
            "drift_status": sentiment_service.get_drift_summary().get("status", "healthy"),
        }), 200

    return app
