from flask import Flask, request, jsonify
from ai_model import SmartRAG

app = Flask(__name__)
rag = SmartRAG(excel_path="clothes_data.xlsx")

@app.route("/process", methods=["POST"])
def process():
    data = request.json
    user_message = data.get("message", "")
    client_id = data.get("client_id", "default_client")

    if not user_message:
        return jsonify({"reply": "⚠️ الرسالة فارغة."})

    try:
        reply = rag.ask(user_message, client_id)
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"reply": f"❌ حدث خطأ: {e}"})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
