"""Entrypoint to launch the Vietnamese Sentiment Analysis Flask server."""

from src.config import HOST, PORT
from src.web import create_app

app = create_app()

if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=False)
