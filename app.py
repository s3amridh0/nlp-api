from flask import Flask, jsonify, request
from flask_cors import CORS

from analyzer import NewsAnalyzer

app = Flask(__name__)
CORS(app)  # allow requests from your React frontend

# Load models once when server starts (not per request)
analyzer = NewsAnalyzer()


@app.route("/api/analyze", methods=["POST"])
def analyze():
    # Accept both JSON and form-data
    if request.is_json:
        data = request.get_json()
        text = data.get("text", "").strip()
    else:
        text = request.form.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 422

    if len(text) < 15:
        return jsonify({"error": "Text too short (min 15 chars)"}), 422

    if len(text) > 5000:
        return jsonify({"error": "Text too long (max 5000 chars)"}), 422

    try:
        result = analyzer.analyze(text)
        return jsonify(result), 200
    except Exception as e:
        print(f"[ERROR] {e}")
        return jsonify({"error": "Analysis failed"}), 500


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    app.run(debug=True, port=5000)
