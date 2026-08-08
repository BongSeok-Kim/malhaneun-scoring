# -*- coding: utf-8 -*-
"""
말하는 수학 · 2단계 채점 엔진 프로토타입 (v2 · 임베딩 업그레이드)
--------------------------------------------------
1차(무료·로컬): 학생 답변을 모범답안/필수키워드와 '유사도'로 채점
   - 유사도 백엔드 2종:
       embedding : 문장 임베딩(sentence-transformers) 의미 유사도  ← 권장(로컬)
       lexical   : 문자 bigram + 토큰-셋 매칭 (모델 불필요, 어디서나 동작)
   - SIM_BACKEND=auto 이면 임베딩 로드 성공 시 embedding, 실패 시 lexical 로 자동 폴백
2차(에스컬레이션): 애매/경계 케이스만 Gemini(gemini-2.5-flash)로 '대리채점'
   - GEMINI_API_KEY 없으면 규칙 기반 오프라인 폴백

전제: STT 자기교정 루프(전사 확인 후 재녹음/타이핑 보정)로 '전사=학생 의도'를 가정.

사용
  # 로컬에서 의미 임베딩까지(권장):
  pip install sentence-transformers
  set GEMINI_API_KEY=발급키          (Windows CMD;  PowerShell: $env:GEMINI_API_KEY="...")
  python scoring_engine.py
  # 특정 문항:  python scoring_engine.py I-1-01-001 "학생 답변"
환경변수
  SIM_BACKEND = auto | embedding | lexical   (기본 auto)
  EMB_MODEL   = 임베딩 모델명 (기본 jhgan/ko-sroberta-multitask)
  GEMINI_API_KEY = Gemini 키
"""
import json, os, re, math, sys, difflib, urllib.request, urllib.error, time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")  # 2026: 2.5-flash는 신규차단, 2.0은 종료
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
SIM_BACKEND = os.environ.get("SIM_BACKEND", "auto").lower()
EMB_MODEL   = os.environ.get("EMB_MODEL", "jhgan/ko-sroberta-multitask")

# ---- 채점 파라미터(튜닝·캘리브레이션 지점) ----
W_COVERAGE   = 0.70     # 최종 점수에서 키워드 커버리지 가중
W_SIMILARITY = 0.30     # 문장 유사도(포함도) 가중
KW_FUZZY     = 0.72     # 어휘 토큰 유사매칭 임계(하다 활용형 흡수: 제곱하면↔제곱하여)
KW_EMB_THRESH= 0.55     # 임베딩: 키워드↔답변 의미매칭 임계
# 백엔드별 통과/미달 경계 (실데이터로 반드시 캘리브레이션)
THRESH = {
    "lexical":   {"pass_cov": 0.85, "pass_sim": 0.55, "fail_score": 30},
    "embedding": {"pass_cov": 0.85, "pass_sim": 0.62, "fail_score": 35},
}

# ---- 텍스트 정규화(발화형↔기호 흡수) ----
SYMBOL_MAP = {
    '√':' 루트 ', '²':' 제곱 ', '³':' 세제곱 ', '±':' 플러스마이너스 ',
    '×':' 곱하기 ', '÷':' 나누기 ', '≥':' 크거나같음 ', '≤':' 작거나같음 ',
    '≠':' 다름 ', '<':' 작다 ', '>':' 크다 ', '=':' 은 ',
}
STOP = {'은','는','이','가','을','를','의','에','와','과','도','로','으로','때','및','그','저','거','요','임','다','및'}

# 라틴 문자 → 한글 발음(STT는 변수·기호를 한글로 받아쓴다: x→엑스, a→에이 …)
LATIN = {'x':'엑스','y':'와이','z':'제트','a':'에이','b':'비','c':'씨','d':'디','e':'이',
         'f':'에프','g':'지','h':'에이치','i':'아이','j':'제이','k':'케이','l':'엘','m':'엠',
         'n':'엔','o':'오','p':'피','q':'큐','r':'알','s':'에스','t':'티','u':'유','v':'브이','w':'더블유'}
def read_sino(n):
    """숫자 → 한글 수사(16→십육). STT가 '십육'으로 받아써도 매칭되게."""
    if n == 0: return '영'
    if n > 9999: return str(n)
    d = ['','일','이','삼','사','오','육','칠','팔','구']; u = ['','십','백','천']
    s = ''; ds = [int(c) for c in str(n)]; L = len(ds)
    for i, dig in enumerate(ds):
        pos = L - 1 - i
        if dig == 0: continue
        s += (u[pos] if (dig == 1 and pos > 0) else d[dig] + u[pos])
    return s
def norm(s):
    """발화형↔기호 정규화: 기호→말, 숫자→수사, 라틴→한글발음 통일."""
    s = (s or '').lower()
    for k, v in SYMBOL_MAP.items():
        s = s.replace(k, v)
    s = re.sub(r'\d+', lambda m: ' ' + read_sino(int(m.group())) + ' ', s)
    s = re.sub(r'[a-z]', lambda m: ' ' + LATIN.get(m.group(), m.group()) + ' ', s)
    s = re.sub(r'[^0-9a-z가-힣]+', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()
def nospace(s):
    return norm(s).replace(' ', '')
def content_tokens(s):
    return [t for t in norm(s).split() if t not in STOP]

# ---- 어휘(lexical) 유사도 ----
def bigrams(s):
    s = nospace(s)
    if len(s) < 2:
        return Counter({s: 1}) if s else Counter()
    return Counter(s[i:i+2] for i in range(len(s) - 1))
def bigram_cosine(a, b):
    ca, cb = bigrams(a), bigrams(b)
    if not ca or not cb:
        return 0.0
    common = set(ca) & set(cb)
    dot = sum(ca[x] * cb[x] for x in common)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb) if na and nb else 0.0
def bigram_containment(model, answer):
    """모범답안이 답변에 얼마나 담겼는지(포함도). 답변의 잡말은 감점하지 않음."""
    cm, ca = bigrams(model), bigrams(answer)
    if not cm:
        return 0.0
    inter = sum(min(c, ca.get(x, 0)) for x, c in cm.items())
    return inter / sum(cm.values())

def _tok_in(tok, ans_ns):
    tn = tok.replace(' ', '')
    if not tn:
        return False
    if tn in ans_ns:
        return True
    m = difflib.SequenceMatcher(None, tn, ans_ns).find_longest_match(0, len(tn), 0, len(ans_ns))
    return (m.size / len(tn)) >= KW_FUZZY
def kw_met_lexical(answer, kw):
    """토큰-셋 매칭: 키워드의 핵심 토큰이 답변에 충분히 등장하면 met"""
    ans_ns = nospace(answer)
    kwn = nospace(kw)
    if kwn and kwn in ans_ns:
        return True
    ktoks = content_tokens(kw)
    if not ktoks:
        return False
    hit = sum(1 for t in ktoks if _tok_in(t, ans_ns))
    return (hit / len(ktoks)) >= 0.75

# ---- 임베딩 백엔드(로컬) ----
_embedder = None
_embed_tried = False
def get_embedder():
    global _embedder, _embed_tried
    if _embed_tried:
        return _embedder
    _embed_tried = True
    if SIM_BACKEND == "lexical":
        return None
    try:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMB_MODEL)
    except Exception as e:
        _embedder = None
        sys.stderr.write(f"[임베딩 비활성: {type(e).__name__}] → lexical 백엔드로 진행 (로컬에서 `pip install sentence-transformers`)\n")
    return _embedder
_ACTIVE = None
def active_backend():
    global _ACTIVE
    if _ACTIVE:
        return _ACTIVE
    _ACTIVE = "embedding" if (SIM_BACKEND in ("auto", "embedding") and get_embedder() is not None) else "lexical"
    return _ACTIVE

# ---- 데이터 로드 ----
def load_questions():
    with open(os.path.join(HERE, "qa_dataset.json"), encoding="utf-8") as f:
        data = json.load(f)
    return {q["id"]: q for q in data["qa"]}

# ---- 1차 채점 ----
def _criteria(question):
    """루브릭이 있으면 그 기준을, 없으면 required_keywords로 간이 기준 생성."""
    rub = question.get("rubric")
    if rub and rub.get("criteria"):
        return rub["criteria"]
    return [{"concept": k, "keywords": [k], "synonyms": [], "weight": 1}
            for k in (question.get("required_keywords", []) or [])]

def _crit_met_lexical(answer, c):
    for term in list(c.get("keywords", [])) + list(c.get("synonyms", [])):
        if kw_met_lexical(answer, term):
            return True
    return False

def tier1(question, answer):
    crits = _criteria(question)
    model_ans = question.get("model_answer", "")
    if active_backend() == "embedding":
        import numpy as np
        emb = get_embedder()
        terms = [" ".join([c["concept"]] + c.get("keywords", []) + c.get("synonyms", [])) for c in crits]
        vecs = emb.encode([answer, model_ans] + terms, normalize_embeddings=True)
        va, vm, cvs = vecs[0], vecs[1], vecs[2:]
        sim = float(np.dot(va, vm))
        matched = [c for c, cv in zip(crits, cvs)
                   if float(np.dot(va, cv)) >= KW_EMB_THRESH or _crit_met_lexical(answer, c)]
    else:
        sim = bigram_containment(model_ans, answer)   # 포함도(잡말 비감점)
        matched = [c for c in crits if _crit_met_lexical(answer, c)]
    mset = {id(c) for c in matched}
    total_w = sum(c.get("weight", 1) for c in crits) or 1
    got_w = sum(c.get("weight", 1) for c in matched)
    coverage = got_w / total_w
    score = round(100 * (W_COVERAGE * coverage + W_SIMILARITY * sim))
    return {"coverage": round(coverage, 3), "similarity": round(sim, 3),
            "matched": [c["concept"] for c in matched],
            "missed": [c["concept"] for c in crits if id(c) not in mset],
            "tier1_score": score}

def decide(t1, answer):
    th = THRESH[active_backend()]
    n = len(nospace(answer))
    if n < 6:                              # 거의 빈 답
        return "confident_fail"
    if t1["coverage"] >= th["pass_cov"] and t1["similarity"] >= th["pass_sim"]:
        return "confident_pass"
    # 짧고 약하면 로컬 미달, 길면(패러프레이즈 가능성) LLM에 맡겨 구제 기회
    if t1["tier1_score"] < th["fail_score"] and n < 25:
        return "confident_fail"
    return "escalate"

# ---- 2차: Gemini 대리채점 ----
def build_prompt(question, answer, t1):
    kws = question.get("required_keywords", []) or []
    mistakes = question.get("common_mistakes", []) or []
    rubric = "\n".join(f"- {k}" for k in kws) or "- (없음)"
    reds = "\n".join(f"- {m}" for m in mistakes) or "- (없음)"
    return f"""너는 중학교 수학 서술형(말로 설명하기) 채점자다. 학생이 개념을 '말로 설명'한 텍스트를 채점한다.
STT(음성인식) 특성상 표현이 어눌하거나 기호가 풀어써질 수 있으니, 표현보다 '의미와 논리'로 판단하라.

[문항] {question.get('question','')}
[학습목적] {question.get('objective','')}
[모범답안] {question.get('model_answer','')}

[반드시 포함되어야 할 핵심 개념(루브릭)]
{rubric}

[자주 하는 실수(있으면 감점 근거)]
{reds}

[학생 답변]
{answer}

채점 규칙:
1) 각 핵심 개념이 '의미상' 포함됐는지 met(true/false)와 근거(evidence)를 판단.
2) 키워드만 나열하고 논리가 없으면 logic_ok=false 로 낮게 평가(암송 방지).
3) 0~100 정수 score. 통과 기준 80점.
4) 아래 JSON 형식만 출력(다른 말 금지):
{{"criteria":[{{"concept":"...","met":true,"evidence":"..."}}],
 "logic_ok":true,"logic_comment":"...","misconception":"...",
 "score":0,"feedback":"학생에게 줄 한두 문장 피드백"}}"""

def _loads_tolerant(text):
    """모델이 살짝 어긋난 JSON을 내도 최대한 파싱."""
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r'\{.*\}', text, re.S)
        if not m:
            raise
        s = re.sub(r',\s*([}\]])', r'\1', m.group(0))   # 후행 콤마 제거
        return json.loads(s)

def _gemini_json(prompt, retries=4):
    """Gemini 호출 + 429 백오프 재시도 + 관용 JSON 파싱."""
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}],
                       "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}).encode("utf-8")
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(GEMINI_URL + "?key=" + GEMINI_KEY, data=body,
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=45) as r:
                resp = json.loads(r.read().decode("utf-8"))
            return _loads_tolerant(resp["candidates"][0]["content"]["parts"][0]["text"])
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 429 and attempt < retries - 1:
                time.sleep(10 * (attempt + 1))     # 10·20·30초 백오프(무료 티어 분당 한도)
                continue
            raise
        except Exception as e:
            last = e
            if attempt < retries - 1:
                time.sleep(2); continue
            raise
    raise last

def gemini_grade(question, answer, t1):
    return _gemini_json(build_prompt(question, answer, t1))

def refine_transcript(question, raw):
    """STT 오인식으로 깨진 '표기'만 문맥에 맞게 다듬는다.
    ⚠ 점수 인플레 방지: 내용 추가·의미 변경·정답으로 고치기 금지, 모범답안 미제공(주제만 참고)."""
    raw = (raw or "").strip()
    if not raw:
        return {"refined": raw, "changed": False, "note": "빈 입력"}
    if not GEMINI_KEY:
        return {"refined": raw, "changed": False, "note": "GEMINI_API_KEY 미설정 — 원문 유지"}
    prompt = f"""다음은 학생이 수학 개념을 '말로 설명'한 것을 음성인식(STT)한 텍스트다.
STT 오인식으로 한국어가 아닌 이상한 표기나 깨진 단어가 섞일 수 있다. 너의 임무는 '표기 교정'뿐이다.

규칙(반드시 준수):
- 오인식으로 깨진 부분만 학생이 실제로 말했을 법한 자연스러운 한국어로 다듬는다.
- 학생이 말하지 않은 내용을 추가/완성하지 않는다. 의미를 바꾸지 않는다.
- 학생이 틀리게 설명했으면 틀린 채로 둔다(절대 정답으로 고치지 않는다).
- 아래 '주제'는 분야 참고용일 뿐, 여기서 단어를 가져와 채워 넣지 않는다.
- 판단이 안 서면 원문을 그대로 둔다.

[주제] {question.get('objective','')}
[STT 원문] {raw}

JSON만 출력: {{"refined":"교정된 텍스트","changed":true/false}}"""
    try:
        g = _gemini_json(prompt)
        refined = (g.get("refined") or raw).strip()
        return {"refined": refined, "changed": bool(g.get("changed")) and refined != raw, "note": "gemini"}
    except Exception as e:
        return {"refined": raw, "changed": False, "note": f"정제 실패(원문 유지): {e}"}

def offline_escalation(question, answer, t1, reason="LLM 키 없음"):
    score = t1["tier1_score"]
    return {"criteria": [{"concept": k, "met": (k in t1["matched"]), "evidence": ""} for k in question.get("required_keywords", [])],
            "logic_ok": None, "logic_comment": f"(오프라인 폴백 — {reason})",
            "misconception": "", "score": score,
            "feedback": f"규칙 기반 잠정 점수 {score}점. 정확한 판정은 Gemini 대리채점 필요."}

# ---- 오케스트레이터 ----
def score_answer(question, answer):
    t1 = tier1(question, answer)
    mode = decide(t1, answer)
    result = {"question_id": question["id"], "mode": mode, "backend": active_backend(), **t1}
    if mode == "confident_pass":
        result["final_score"] = max(t1["tier1_score"], 80); result["source"] = "tier1"
    elif mode == "confident_fail":
        result["final_score"] = min(t1["tier1_score"], 55); result["source"] = "tier1"
    else:
        if GEMINI_KEY:
            try:
                g = gemini_grade(question, answer, t1)
                result["final_score"] = int(g.get("score", t1["tier1_score"])); result["source"] = "gemini"; result["llm"] = g
            except Exception as e:
                off = offline_escalation(question, answer, t1, f"Gemini 호출 실패: {e}")
                result["final_score"] = off["score"]; result["source"] = "offline_fallback"; result["llm"] = off; result["error"] = f"Gemini 호출 실패: {e}"
        else:
            off = offline_escalation(question, answer, t1, "GEMINI_API_KEY 미설정")
            result["final_score"] = off["score"]; result["source"] = "offline_fallback"; result["llm"] = off
    result["passed"] = result["final_score"] >= 80
    return result

def show(q, r):
    print("─" * 66)
    print(f"[{q['id']}] {q['question']}")
    print(f"  · 커버리지 {r['coverage']} (매칭 {r['matched']} / 누락 {r['missed']})")
    print(f"  · 유사도 {r['similarity']} · 1차점수 {r['tier1_score']} · 백엔드 {r['backend']}")
    print(f"  · 판정경로: {r['mode']}  →  최종 {r['final_score']}점  ({'통과' if r['passed'] else '재학습'})  [{r['source']}]")
    if r.get("error"):
        print(f"  · ⚠ {r['error']}")
    if r.get("llm") and r["source"] != "tier1":
        llm = r["llm"]
        if llm.get("logic_comment"): print(f"  · 논리: {llm.get('logic_ok')} — {llm['logic_comment']}")
        if llm.get("feedback"):      print(f"  · 피드백: {llm['feedback']}")

DEMO = [
    ("I-1-01-001", "어떤 수 x를 제곱해서 a가 되면, 그러니까 x의 제곱이 a일 때 그 x를 a의 제곱근이라고 해요.", "좋은 설명"),
    ("I-1-01-001", "제곱 제곱근 x제곱은 a", "키워드만 나열(암송)"),
    ("I-1-01-001", "제곱근은 그냥 큰 수예요", "오답"),
    ("I-1-01-001", "제곱해서 어떤 수가 되는 거요", "부분 설명"),
]

def main():
    qs = load_questions()
    print(f"문항 {len(qs)}개 · 유사도 백엔드: {active_backend()} ({EMB_MODEL if active_backend()=='embedding' else '모델 불필요'}) · Gemini 키: {'있음' if GEMINI_KEY else '없음(오프라인 폴백)'}")
    if len(sys.argv) >= 3:
        qid, ans = sys.argv[1], sys.argv[2]
        show(qs[qid], score_answer(qs[qid], ans)); return
    for qid, ans, label in DEMO:
        print(f"\n### {label}: “{ans}”")
        show(qs[qid], score_answer(qs[qid], ans))

if __name__ == "__main__":
    main()
