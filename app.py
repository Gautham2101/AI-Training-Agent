"""
app.py  —  Streamlit UI for the AI Training Assistant
Run:  streamlit run app.py

IMPORTANT: Create .streamlit/config.toml with:
    [theme]
    base = "dark"
    backgroundColor = "#0E0F14"
    secondaryBackgroundColor = "#16181F"
    textColor = "#E8E6E0"
    primaryColor = "#7C6FF7"
"""

import os
from pathlib import Path
from typing import Dict, List

import streamlit as st
from openai import OpenAI

st.set_page_config(
    page_title="AI Onboarding Assistant",
    page_icon="◈",
    layout="wide",
)

# ── Google Fonts ──────────────────────────────────────────────────────────────
st.markdown(
    '<link href="https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,300;9..40,400;9..40,500&family=DM+Mono:wght@400;500&display=swap" rel="stylesheet">',
    unsafe_allow_html=True,
)

# ── CSS — Dark Theme ──────────────────────────────────────────────────────────
_CSS = """
<style>
/* ── Reset & base ── */
html, body, [class*='css'] {
    font-family: 'DM Sans', sans-serif !important;
    color-scheme: dark !important;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding-top: 1.8rem !important;
    padding-bottom: 0 !important;
    max-width: 860px !important;
}

/* ── App backgrounds ── */
.stApp,
.main,
section[data-testid="stMain"],
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > div {
    background: #0E0F14 !important;
    color: #E8E6E0 !important;
}

/* ── Sidebar — fixed height, no scroll bleed ── */
[data-testid='stSidebar'] {
    background: #16181F !important;
    border-right: 1px solid rgba(255,255,255,0.06) !important;
    overflow: hidden !important;
}
[data-testid='stSidebar'] > div:first-child {
    overflow-y: auto !important;
    overflow-x: hidden !important;
    height: 100% !important;
    padding-bottom: 2rem !important;
}
/* Hide sidebar's own scrollbar visually but keep functionality */
[data-testid='stSidebar'] > div:first-child::-webkit-scrollbar {
    width: 3px;
}
[data-testid='stSidebar'] > div:first-child::-webkit-scrollbar-track {
    background: transparent;
}
[data-testid='stSidebar'] > div:first-child::-webkit-scrollbar-thumb {
    background: rgba(255,255,255,0.1);
    border-radius: 2px;
}
[data-testid='stSidebar'] .stMarkdown p,
[data-testid='stSidebar'] .stMarkdown li {
    font-size: 12.5px !important;
    color: #8A8880 !important;
    line-height: 1.7 !important;
}
[data-testid='stSidebar'] h1,
[data-testid='stSidebar'] h2,
[data-testid='stSidebar'] h3 {
    color: #E8E6E0 !important;
    font-weight: 500 !important;
}
[data-testid='stSidebar'] hr {
    border-color: rgba(255,255,255,0.07) !important;
    margin: 10px 0 !important;
}
[data-testid='stSidebar'] [data-testid='stCaptionContainer'] p {
    color: #8A8880 !important;
    font-size: 11px !important;
}

/* ── Route badges ── */
.route-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 10.5px;
    font-weight: 500;
    padding: 3px 10px;
    border-radius: 20px;
    border: 1px solid;
    margin-bottom: 8px;
    font-family: 'DM Sans', sans-serif;
    letter-spacing: 0.02em;
}
.badge-company  { background: rgba(124,111,247,0.15); color: #A89FF8; border-color: rgba(124,111,247,0.3); }
.badge-role     { background: rgba(29,158,117,0.15);  color: #5DCBA5; border-color: rgba(29,158,117,0.3); }
.badge-admin    { background: rgba(186,117,23,0.15);  color: #F0B054; border-color: rgba(186,117,23,0.35); }
.badge-direct   { background: rgba(138,136,128,0.12); color: #A8A6A0; border-color: rgba(138,136,128,0.25); }
.badge-clarify  { background: rgba(240,81,81,0.12);   color: #F08080; border-color: rgba(240,81,81,0.3); }

/* ── Warn note ── */
.warn-note {
    display: flex;
    align-items: flex-start;
    gap: 8px;
    background: rgba(186,117,23,0.12);
    border: 1px solid rgba(186,117,23,0.3);
    border-radius: 8px;
    padding: 9px 13px;
    font-size: 12.5px;
    color: #F0B054;
    margin-bottom: 8px;
}

/* ── Chat messages ── */
[data-testid='stChatMessage'] {
    background: #16181F !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 12px !important;
    padding: 14px 18px !important;
    margin-bottom: 10px !important;
    box-shadow: none !important;
    color: #E8E6E0 !important;
}
[data-testid='stChatMessage'] p,
[data-testid='stChatMessage'] li,
[data-testid='stChatMessage'] span {
    color: #E8E6E0 !important;
}

/* ── Chat input — kill dark arc + overlap ── */
[data-testid='stBottom'],
[data-testid='stBottom'] > div,
[data-testid='stBottom'] > div > div,
[data-testid='stBottom'] > div > div > div,
[data-testid='stBottom'] > div > div > div > div,
.stChatFloatingInputContainer,
div[class*="chatInputContainer"],
div[class*="stChatInput"] {
    background: #0E0F14 !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
}
[data-testid='stBottom'] {
    border-top: 1px solid rgba(255,255,255,0.06) !important;
    padding: 10px 0 14px !important;
    position: sticky !important;
    bottom: 0 !important;
    z-index: 100 !important;
}
[data-testid='stChatInput'] {
    background: #1E2029 !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 14px !important;
    box-shadow: none !important;
    outline: none !important;
    overflow: hidden !important;
}
[data-testid='stChatInput'] > div,
[data-testid='stChatInput'] > div > div,
[data-testid='stChatInput'] > div > div > div {
    background: #1E2029 !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    border-radius: 14px !important;
}
[data-testid='stChatInput']:focus-within {
    border-color: rgba(124,111,247,0.55) !important;
    box-shadow: 0 0 0 2px rgba(124,111,247,0.1) !important;
}
[data-testid='stChatInput'] textarea {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    background: #1E2029 !important;
    color: #E8E6E0 !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    border-radius: 14px !important;
    caret-color: #7C6FF7 !important;
}
[data-testid='stChatInput'] textarea::placeholder { color: #4A4A52 !important; }
[data-testid='stChatInput'] textarea:focus {
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
    background: #1E2029 !important;
}
[data-testid='stChatInput'] button {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #7C6FF7 !important;
}
[data-testid='stChatInput'] button:hover {
    background: rgba(124,111,247,0.15) !important;
    border-radius: 8px !important;
}

/* ── Suggestion buttons ── */
/* Make columns stretch to equal height */
[data-testid='stHorizontalBlock'] > div[data-testid='column'] {
    display: flex !important;
    flex-direction: column !important;
}
[data-testid='stHorizontalBlock'] > div[data-testid='column'] > div,
[data-testid='stHorizontalBlock'] > div[data-testid='column'] .stButton {
    flex: 1 !important;
    display: flex !important;
    flex-direction: column !important;
}
.stButton > button,
[data-testid='stHorizontalBlock'] button,
div[data-testid='column'] button {
    background: #16181F !important;
    border: 1px solid rgba(255,255,255,0.09) !important;
    border-radius: 12px !important;
    color: #C8C6C0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 400 !important;
    padding: 14px 18px !important;
    text-align: center !important;
    line-height: 1.4 !important;
    white-space: normal !important;
    width: 100% !important;
    height: 56px !important;
    min-height: 56px !important;
    max-height: 56px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover,
[data-testid='stHorizontalBlock'] button:hover,
div[data-testid='column'] button:hover {
    border-color: rgba(124,111,247,0.4) !important;
    background: rgba(124,111,247,0.1) !important;
    color: #A89FF8 !important;
}

/* ── Sidebar buttons ── */
[data-testid='stSidebar'] .stButton > button {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.09) !important;
    border-radius: 8px !important;
    color: #8A8880 !important;
    font-size: 12px !important;
    text-align: center !important;
    padding: 6px 12px !important;
    width: 100% !important;
}
[data-testid='stSidebar'] .stButton > button:hover {
    background: rgba(255,255,255,0.08) !important;
    color: #E8E6E0 !important;
}

/* ── Expander ── */
[data-testid='stExpander'] {
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 8px !important;
    background: #16181F !important;
}
[data-testid='stExpander'] summary {
    font-size: 12px !important;
    color: #8A8880 !important;
}
[data-testid='stExpander'] summary:hover { color: #E8E6E0 !important; }
[data-testid='stExpander'] code,
[data-testid='stExpander'] pre {
    font-family: 'DM Mono', monospace !important;
    font-size: 11.5px !important;
    background: #0E0F14 !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    border-radius: 6px !important;
    color: #A89FF8 !important;
}

/* ── Info / alert boxes ── */
[data-testid='stAlert'] {
    background: rgba(124,111,247,0.08) !important;
    border: 1px solid rgba(124,111,247,0.25) !important;
    border-radius: 8px !important;
    overflow: visible !important;
}
[data-testid='stAlert'] p,
[data-testid='stAlert'] span {
    color: #A89FF8 !important;
    font-size: 13px !important;
}

/* ── Headings & text ── */
h1 { font-weight: 500 !important; font-size: 22px !important; color: #E8E6E0 !important; }
h2, h3 { color: #E8E6E0 !important; }
p, li, span { color: #C8C6C0 !important; }
[data-testid='stCaptionContainer'] p { color: #5A5857 !important; font-size: 12px !important; }
hr { border-color: rgba(255,255,255,0.07) !important; }

/* ── Spinner ── */
[data-testid='stSpinner'] { color: #7C6FF7 !important; }

/* ── Scrollbar for main area ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 2px; }
</style>
"""
st.markdown(_CSS, unsafe_allow_html=True)

# ── Custom SVG logo for sidebar ───────────────────────────────────────────────
SIDEBAR_LOGO = """
<div style="padding: 4px 0 20px 0;">
  <svg width="38" height="38" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M14 2L25 8V20L14 26L3 20V8L14 2Z" fill="none" stroke="#7C6FF7" stroke-width="1.4"/>
    <path d="M14 7L20 10.5V17.5L14 21L8 17.5V10.5L14 7Z" fill="rgba(124,111,247,0.18)"/>
    <circle cx="14" cy="14" r="2.8" fill="#7C6FF7"/>
    <line x1="14" y1="11.2" x2="14" y2="7"    stroke="#7C6FF7" stroke-width="0.8" stroke-opacity="0.5"/>
    <line x1="14" y1="16.8" x2="14" y2="21"   stroke="#7C6FF7" stroke-width="0.8" stroke-opacity="0.5"/>
    <line x1="11.4" y1="12.6" x2="8"  y2="10.5" stroke="#7C6FF7" stroke-width="0.8" stroke-opacity="0.5"/>
    <line x1="16.6" y1="15.4" x2="20" y2="17.5" stroke="#7C6FF7" stroke-width="0.8" stroke-opacity="0.5"/>
    <line x1="16.6" y1="12.6" x2="20" y2="10.5" stroke="#7C6FF7" stroke-width="0.8" stroke-opacity="0.5"/>
    <line x1="11.4" y1="15.4" x2="8"  y2="17.5" stroke="#7C6FF7" stroke-width="0.8" stroke-opacity="0.5"/>
  </svg>
</div>
"""

# ── Constants ─────────────────────────────────────────────────────────────────
EMBED_MODEL             = "all-MiniLM-L6-v2"
CHROMA_DIR              = Path("chroma_db")
RETRIEVAL_SIM_THRESHOLD = 0.20
ROUTER_CONF_THRESHOLD   = 0.3
TOP_K                   = 4
LLM_MODEL               = "gpt-4o-mini"
VALID_ROUTES            = ["general_company", "role_specific", "admin_policy", "direct_llm"]

ROUTE_LABELS = {
    "general_company": "Company Knowledge",
    "role_specific":   "Role-Specific",
    "admin_policy":    "Admin & Policy",
    "direct_llm":      "Direct LLM",
}

ROUTE_BADGE_CLASS = {
    "general_company": "badge-company",
    "role_specific":   "badge-role",
    "admin_policy":    "badge-admin",
    "direct_llm":      "badge-direct",
}

# ── Load resources ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading embedding model…")
def load_resources():
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import Chroma
    import chromadb

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstores: Dict[str, Chroma] = {}
    if CHROMA_DIR.exists():
        try:
            chromadb.api.client.SharedSystemClient.clear_system_cache()
        except Exception:
            pass
        chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        for route in ["general_company", "role_specific", "admin_policy"]:
            col_name = f"col_{route}"
            try:
                chroma_client.get_collection(col_name)
                vs = Chroma(
                    client=chroma_client,
                    collection_name=col_name,
                    embedding_function=embeddings,
                )
                vectorstores[route] = vs
            except Exception:
                pass
    return embeddings, vectorstores

_, vectorstores = load_resources()

# ── Keyword fallback ───────────────────────────────────────────────────────────
ROUTE_KEYWORDS: Dict[str, List[str]] = {
    "general_company": [
        "mission", "core value", "customer-first", "ownership",
        "transparency", "continuous learning", "data-informed",
        "work hours", "remote work", "collaboration window",
        "communication norm", "internal chat", "project wiki",
        "org structure", "people operations", "about the company",
        "company overview", "work model", "common tools", "sso",
    ],
    "role_specific": [
        "data analyst", "product manager", "pm role", "analyst role",
        "my role", "my team", "core responsibilities",
        "first 30 day", "first 60 day", "first 90 day",
        "metrics report", "dashboard", "ad-hoc analysis",
        "metric definition", "data quality", "pipeline access",
        "sql", "bi dashboard", "version control", "data lead",
        "product goal", "success metric", "product backlog",
        "roadmap", "discovery", "stakeholder review", "prd",
        "feasibility", "engineering lead", "who to ask",
    ],
    "admin_policy": [
        "expense", "submit expense", "expense claim", "reimburs",
        "itemized receipt", "receipt", "cost center", "expense portal",
        "business travel", "meal limit", "non-reimbursable",
        "pto", "paid time off", "sick leave", "casual leave",
        "planned leave", "leave policy", "apply for leave",
        "hr portal", "7 days in advance", "medical note", "carry forward",
        "travel request", "itinerary", "it ticket", "access request",
        "day 1 access blocker", "company laptop", "password manager",
        "mfa", "security incident", "phishing", "data classification",
        "employment verification", "payslip", "hr ticket",
        "timesheet", "weekly submission", "onboarding checklist",
        "mandatory training", "onboarding buddy", "corporate email",
        "code of conduct", "harassment", "conflicts of interest",
    ],
    "direct_llm": [
        "my salary", "salary breakup", "tax deduction", "take home pay",
        "approve my leave", "can you approve", "please approve",
        "performance improvement plan", "pip", "write my review",
        "my manager said", "tell me my", "show me my",
    ],
}

CLARIFYING_QUESTIONS = {
    "general_company": "Could you clarify what aspect of the company you're asking about? For example: values, work hours, tools, or communication norms?",
    "role_specific":   "Could you tell me your role (e.g. Data Analyst, Product Manager) so I can give you the most relevant information?",
    "admin_policy":    "Could you be more specific? Are you asking about expenses, leave, IT access, timesheets, or another policy area?",
    "direct_llm":      "I'm not sure I can help with that. Could you rephrase or tell me more about what you're looking for?",
}

LLM_ROUTER_PROMPT = """You are a query router for an employee onboarding assistant.
Classify the employee question into exactly one of these categories:

- general_company : company mission, values, work hours, remote work, communication norms, org structure, internal tools.
- role_specific   : job responsibilities, role expectations, tools for a specific role, first 30/60/90 days, who to ask, PRDs, dashboards, metrics, roadmap.
- admin_policy    : expenses, reimbursements, leave/PTO, IT access, timesheets, security incidents, HR processes, onboarding checklist, travel, code of conduct, employment letters, passwords, MFA, phishing.
- direct_llm      : personal/confidential data (salary, tax, approving requests, personal reviews, private situations).

Reply with ONLY the category name — no explanation, no punctuation, nothing else."""


def keyword_classify(question: str) -> Dict:
    q = question.lower()
    scores = {r: sum(1 for kw in kws if kw in q) for r, kws in ROUTE_KEYWORDS.items()}
    best  = max(scores, key=scores.get)
    score = scores[best]
    if score == 0:
        return {"route": "general_company", "confidence": 0.0, "method": "keyword",
                "needs_clarification": True, "clarifying_question": CLARIFYING_QUESTIONS["general_company"]}
    conf  = round(min(score / max(len(ROUTE_KEYWORDS[best]) * 0.15, 1), 1.0), 2)
    needs = conf < ROUTER_CONF_THRESHOLD
    return {"route": best, "confidence": conf, "method": "keyword",
            "needs_clarification": needs,
            "clarifying_question": CLARIFYING_QUESTIONS[best] if needs else None}


def llm_classify(question: str, client: OpenAI) -> Dict:
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": LLM_ROUTER_PROMPT},
            {"role": "user",   "content": question},
        ],
        temperature=0, max_tokens=10,
    )
    route = response.choices[0].message.content.strip().lower()
    if route not in VALID_ROUTES:
        return None
    return {"route": route, "confidence": 1.0, "method": "llm",
            "needs_clarification": False, "clarifying_question": None}


def classify_query(question: str, client: OpenAI) -> Dict:
    try:
        result = llm_classify(question, client)
        return result if result else keyword_classify(question)
    except Exception:
        return keyword_classify(question)


def retrieve_context(question: str, route: str, top_k: int = TOP_K) -> Dict:
    if route == "direct_llm" or route not in vectorstores:
        return {"context_str": "", "citations": [], "top_similarity": 0.0,
                "evidence_sufficient": False, "weak_sources": []}

    results = vectorstores[route].similarity_search_with_score(question, k=top_k)
    context_parts, citations, weak_sources = [], [], []

    for doc, distance in results:
        similarity = round(max(0.0, 1 - (distance ** 2 / 2)), 3)
        src = doc.metadata.get("source", "unknown")
        cid = doc.metadata.get("chunk_id", "?")
        citation = {
            "source":       src,
            "chunk_id":     cid,
            "similarity":   similarity,
            "snippet":      doc.page_content[:150],
            "citation_tag": f"[{src}:{cid}]",
        }
        citations.append(citation)
        if similarity >= RETRIEVAL_SIM_THRESHOLD:
            context_parts.append(f"[{src}:{cid}]\n{doc.page_content}")
        else:
            weak_sources.append(citation)

    top_sim = max((c["similarity"] for c in citations), default=0.0)
    return {
        "context_str":         "\n\n".join(context_parts),
        "citations":           citations,
        "top_similarity":      top_sim,
        "evidence_sufficient": top_sim >= RETRIEVAL_SIM_THRESHOLD,
        "weak_sources":        weak_sources,
    }


SYSTEM_RAG = """You are an AI onboarding assistant for new employees.
Answer using ONLY the provided context. Include ALL key facts present in the context (3-5 sentences).
CITATION RULES: Every factual claim must have an inline citation in format [filename:chunk_id].
Place citations immediately after the sentence. Never hallucinate facts not in the context."""

SYSTEM_WEAK = """You are an AI onboarding assistant. Retrieved evidence is weak or incomplete.
Share what limited info you found, acknowledge the limitation, and recommend contacting HR/IT/manager.
Do NOT fabricate facts. Keep it to 2-3 sentences."""

SYSTEM_REFUSAL = """You are an AI onboarding assistant. This question involves personal, confidential,
or real-time data you cannot access. Politely decline and redirect:
HR portal for payroll/leave/letters, IT helpdesk for access, manager for approvals. Be warm and concise."""


def synthesize_answer(question: str, route: str, retrieval: Dict, client: OpenAI) -> str:
    if route == "direct_llm":
        system, user_msg = SYSTEM_REFUSAL, question
    elif not retrieval["evidence_sufficient"]:
        weak_info = "\n".join(f"{c['citation_tag']}: {c['snippet']}" for c in retrieval["citations"])
        system, user_msg = SYSTEM_WEAK, f"Weak context:\n{weak_info}\n\nQuestion: {question}"
    else:
        system, user_msg = SYSTEM_RAG, f"Context:\n{retrieval['context_str']}\n\nQuestion: {question}"

    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
        temperature=0.2, max_tokens=500,
    )
    return resp.choices[0].message.content.strip()


def route_badge_html(route: str, method: str) -> str:
    label = ROUTE_LABELS.get(route, route)
    cls   = ROUTE_BADGE_CLASS.get(route, "badge-direct")
    return f'<span class="route-badge {cls}">{label} &middot; via {method}</span>'


def handle_prompt(prompt: str, client: OpenAI):
    with st.chat_message("assistant"):
        with st.spinner("Routing and retrieving…"):
            routing   = classify_query(prompt, client)
            route     = routing["route"]
            retrieval = retrieve_context(prompt, route, top_k=TOP_K)

            if routing["needs_clarification"]:
                answer    = routing["clarifying_question"]
                citations = []
            else:
                answer    = synthesize_answer(prompt, route, retrieval, client)
                citations = retrieval["citations"]

        if routing["needs_clarification"]:
            st.markdown(
                '<span class="route-badge badge-clarify">&#9888; Low confidence &mdash; clarifying</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(route_badge_html(route, routing["method"]), unsafe_allow_html=True)

        if (
            not retrieval.get("evidence_sufficient")
            and route != "direct_llm"
            and not routing["needs_clarification"]
        ):
            st.markdown(
                '<div class="warn-note">&#9888; Weak evidence &mdash; answer may be incomplete. Consider checking with HR or your manager.</div>',
                unsafe_allow_html=True,
            )

        st.markdown(answer)

        if citations:
            with st.expander(f"📎 {len(citations)} source{'s' if len(citations) > 1 else ''} retrieved"):
                for c in citations:
                    weak = " ⚠ weak" if c["similarity"] < RETRIEVAL_SIM_THRESHOLD else ""
                    st.code(f"{c['citation_tag']}  sim={c['similarity']}{weak}\n{c['snippet']}")

    st.session_state.messages.append({
        "role":                "assistant",
        "content":             answer,
        "route":               route,
        "router_method":       routing["method"],
        "needs_clarification": routing["needs_clarification"],
        "evidence_sufficient": retrieval.get("evidence_sufficient", False),
        "citations":           citations,
    })


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(SIDEBAR_LOGO, unsafe_allow_html=True)
    st.caption("AI-powered onboarding assistant")
    st.divider()

    st.markdown("**Routing paths**")
    st.markdown(
        '<div style="display:flex;flex-direction:column;gap:4px;margin-bottom:4px">'
        '<span style="color:#A89FF8;font-size:12px">◈ Company Knowledge</span>'
        '<span style="color:#5DCBA5;font-size:12px">◈ Role-Specific</span>'
        '<span style="color:#F0B054;font-size:12px">◈ Admin & Policy</span>'
        '<span style="color:#8A8880;font-size:12px">◈ Direct LLM</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown("**Router**")
    st.markdown(
        '<span style="font-size:12px;color:#8A8880">LLM primary + keyword fallback</span>',
        unsafe_allow_html=True,
    )
    st.divider()

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── Main ───────────────────────────────────────────────────────────────────────
st.title("AI Training Assistant")
st.caption("Hybrid routing · LLM classifier + keyword fallback · RAG · Inline citations")

db_status = (
    f"✅ ChromaDB ready — {len(vectorstores)} collection{'s' if len(vectorstores) != 1 else ''} active"
    if vectorstores
    else "⚠️ ChromaDB not found — run Section 3 in the notebook first"
)
st.info(db_status)

openai_key = os.environ.get("OPENAI_API_KEY", "")

if "messages" not in st.session_state:
    st.session_state.messages = []

SUGGESTIONS = [
    "What are the company's core values?",
    "First 30 days goals as a Data Analyst?",
    "How do I submit an expense claim?",
    "I need some time off next week",
]

if not st.session_state.messages:
    st.markdown("**Try asking:**")
    cols = st.columns(2)
    for i, sug in enumerate(SUGGESTIONS):
        if cols[i % 2].button(sug, use_container_width=True):
            if not openai_key:
                st.error("OPENAI_API_KEY environment variable is not set.")
                st.stop()
            client = OpenAI(api_key=openai_key)
            st.session_state.messages.append({"role": "user", "content": sug})
            with st.chat_message("user"):
                st.markdown(sug)
            handle_prompt(sug, client)
            st.rerun()

# ── Chat history ───────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            route               = msg.get("route", "")
            method              = msg.get("router_method", "")
            needs_clarification = msg.get("needs_clarification", False)
            evidence_sufficient = msg.get("evidence_sufficient", True)

            if needs_clarification:
                st.markdown(
                    '<span class="route-badge badge-clarify">&#9888; Low confidence &mdash; clarifying</span>',
                    unsafe_allow_html=True,
                )
            elif route:
                st.markdown(route_badge_html(route, method), unsafe_allow_html=True)

            if not evidence_sufficient and route != "direct_llm" and not needs_clarification:
                st.markdown(
                    '<div class="warn-note">&#9888; Weak evidence &mdash; answer may be incomplete. Consider checking with HR or your manager.</div>',
                    unsafe_allow_html=True,
                )

            st.markdown(msg["content"])

            if msg.get("citations"):
                citations = msg["citations"]
                with st.expander(f"📎 {len(citations)} source{'s' if len(citations) > 1 else ''} retrieved"):
                    for c in citations:
                        weak = " ⚠ weak" if c["similarity"] < RETRIEVAL_SIM_THRESHOLD else ""
                        st.code(f"{c['citation_tag']}  sim={c['similarity']}{weak}\n{c['snippet']}")
        else:
            st.markdown(msg["content"])

# ── Chat input ─────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about onboarding…"):
    if not openai_key:
        st.error("OPENAI_API_KEY environment variable is not set.")
        st.stop()
    client = OpenAI(api_key=openai_key)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    handle_prompt(prompt, client)