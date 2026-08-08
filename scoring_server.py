# -*- coding: utf-8 -*-
"""
말하는 수학 · 채점 백엔드 서버
--------------------------------------------------
브라우저(웹앱)는 '전사 텍스트'만 보내고, 이 서버가 채점해서 점수만 돌려준다.
→ API 키가 클라이언트에 노출되지 않고(보안), 채점 로직도 서버에 은닉(블랙박스).

실행 (로컬)
  pip install flask flask-cors
  pip install sentence-transformers      # (선택) 의미 임베딩 1차 채점
  set GEMINI_API_KEY=발급키               # (선택) 애매 케이스 대리채점
  python scoring_server.py                # http://localhost:8100/score

엔드포인트
  POST /score   body: {"question_id":"I-1-01-001","answer":"학생 설명 텍스트"}
                resp: {final_score, passed, coverage, similarity, matched, missed,
                       mode, source, backend, feedback}
  GET  /questions?sodanwon=I-1-01   → 프런트가 문항 목록을 서버에서 받을 때(선택)
  GET  /health
"""
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import scoring_engine as se

app = Flask(__name__)
CORS(app)  # 테스트용 전체 허용
QS = se.load_questions()

@app.post("/score")
def score():
    d = request.get_json(force=True, silent=True) or {}
    qid = d.get("question_id")
    ans = (d.get("answer") or "").strip()
    q = QS.get(qid)
    if not q:
        return jsonify({"error": f"unknown question_id: {qid}"}), 400
    if not ans:
        return jsonify({"error": "empty answer"}), 400
    r = se.score_answer(q, ans)
    llm = r.get("llm") or {}
    return jsonify({
        "question_id": qid,
        "final_score": r["final_score"], "passed": r["passed"],
        "coverage": r["coverage"], "similarity": r["similarity"],
        "matched": r["matched"], "missed": r["missed"],
        "mode": r["mode"], "source": r["source"], "backend": r["backend"],
        "feedback": llm.get("feedback", ""),
        "logic_ok": llm.get("logic_ok", None),
    })

@app.post("/refine")
def refine():
    """STT 표기 정제(보수적). body: {question_id, answer} → {refined, changed, note}"""
    d = request.get_json(force=True, silent=True) or {}
    q = QS.get(d.get("question_id"))
    if not q:
        return jsonify({"error": "unknown question_id"}), 400
    return jsonify(se.refine_transcript(q, d.get("answer") or ""))

@app.get("/questions")
def questions():
    so = request.args.get("sodanwon")
    items = [{"id": q["id"], "question": q["question"],
              "difficulty": q["difficulty"], "type": q["question_type"],
              "objective": q["objective"]}
             for q in QS.values() if (not so or q["id"].startswith(so))]
    return jsonify(items)

@app.get("/health")
@app.get("/")
def health():
    return jsonify({"ok": True, "questions": len(QS),
                    "backend": se.active_backend(),
                    "gemini": bool(se.GEMINI_KEY)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8100)))
