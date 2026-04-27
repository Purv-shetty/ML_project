from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import pipeline

"""
Sentiment Analysis API Server
"""

app = Flask(__name__)

# Allow local + deployed frontend
CORS(app)

# Model config
SENTIMENT_MODEL_NAME = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
SENTIMENT_MODEL_REVISION = "714eb0f"

# Load model once (on startup)
sentiment_classifier = pipeline(
    task="sentiment-analysis",
    model=SENTIMENT_MODEL_NAME,
    revision=SENTIMENT_MODEL_REVISION
)

@app.route('/')
def home():
    return "Sentiment API is running 🚀"

@app.route('/analyze', methods=['POST'])
def analyze_sentiment():
    request_data = request.json
    input_text = request_data.get('text', '')

    if not input_text:
        return jsonify({
            "error": "No text provided. Please include 'text' field."
        }), 400

    try:
        analysis_result = sentiment_classifier(input_text)

        return jsonify({
            "sentiment": analysis_result[0]
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


# 🔥 THIS WAS MISSING — this starts your server
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)