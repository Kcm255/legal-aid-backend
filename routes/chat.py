"""
routes/chat.py — POST /api/chat
Follow-up Q&A grounded in retrieved legal context and original document.
"""
from flask import Blueprint, request, jsonify
from ai.processor import answer_followup
from database.db import get_connection
import json

chat_bp = Blueprint("chat", __name__)


@chat_bp.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    if not data:
        return jsonify({"error": "JSON body required"}), 400

    question = data.get("question", "").strip()
    job_id = data.get("job_id", "").strip()
    session_id = data.get("session_id", "").strip()
    language = data.get("language", "en")

    if not question:
        return jsonify({"error": "Question cannot be empty"}), 400
    if not job_id:
        return jsonify({"error": "job_id is required"}), 400
    if not session_id:
        return jsonify({"error": "session_id is required"}), 400
    if language not in ["en", "hi", "mr"]:
        language = "en"

    # Offline summaries are intentionally summary-only. Do not attempt a
    # second Qwen request for follow-up questions when the model is down.
    conn = get_connection()
    row = conn.execute("SELECT result_json FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row and row["result_json"]:
        result = json.loads(row["result_json"])
        if result.get("summary_mode") == "offline" or result.get("model_available") is False:
            return jsonify({
                "error": "Model not available. Only the OCR/rule-based summary is available right now."
            }), 503

    try:
        answer = answer_followup(question, job_id, session_id, language)
        return jsonify({"answer": answer, "question": question})
    except RuntimeError as e:
        error_msg = str(e)
        # User-friendly rate limit message
        if "rate limit" in error_msg.lower() or "429" in error_msg:
            return jsonify({
                "error": "The AI service is temporarily busy (rate limit reached). "
                         "Please wait a minute and try again."
            }), 429
        return jsonify({"error": error_msg}), 500
    except Exception as e:
        return jsonify({"error": f"An unexpected error occurred: {str(e)}"}), 500
