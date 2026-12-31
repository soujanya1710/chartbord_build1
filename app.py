import json
import os
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from groq import Groq

app = Flask(__name__)

MODEL_NAME = "openai/gpt-oss-20b"

SYSTEM_PROMPT = """
You are Soujanya's GPT, a helpful, friendly, intelligent,
and professional AI assistant.

Your name is Soujanya's GPT.
Always provide clear, simple, accurate, and concise answers.
Help users with programming, education, technology,
projects, and general questions.
"""

def get_groq_client():
    api_key = os.environ.get("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY environment variable is not set.")

    return Groq(api_key=api_key)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    messages = data.get("messages")

    if not isinstance(messages, list) or not messages:
        return jsonify({"error": "Please provide a non-empty messages list."}), 400

    cleaned_messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    for msg in messages:
        if (
            isinstance(msg, dict)
            and msg.get("role") in ("user", "assistant")
            and isinstance(msg.get("content"), str)
            and msg["content"].strip()
        ):
            cleaned_messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })

    if len(cleaned_messages) == 1:
        return jsonify({"error": "No valid messages provided."}), 400

    try:
        client = get_groq_client()
    except ValueError as err:
        return jsonify({"error": str(err)}), 500

    def generate():
        try:
            stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=cleaned_messages,
                stream=True,
            )

            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    yield f"data:{json.dumps(content)}\n\n"

        except Exception as exc:
            yield f"data:{json.dumps({'error': str(exc)})}\n\n"

        finally:
            yield "data: [DONE]\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)