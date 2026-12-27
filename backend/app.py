import sys
from pathlib import Path

# Ensure project root is in sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, send_from_directory
from backend.config import BASE_DIR, MAX_UPLOAD_BYTES
from backend.routes.api import api

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.register_blueprint(api)

FRONTEND = BASE_DIR / "frontend"

@app.get("/")
def index():
    return send_from_directory(FRONTEND, "index.html")

@app.get("/<page>")
def pages(page):
    allowed = {"dataset.html", "prediction.html", "results.html", "about.html"}
    if page not in allowed:
        return "Not found", 404
    return send_from_directory(FRONTEND, page)

@app.get("/css/<path:filename>")
def css(filename):
    return send_from_directory(FRONTEND / "css", filename)

@app.get("/js/<path:filename>")
def js(filename):
    return send_from_directory(FRONTEND / "js", filename)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
