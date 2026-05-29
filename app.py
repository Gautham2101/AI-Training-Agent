"""
app.py  —  Streamlit UI for the AI Training Assistant
Run:  streamlit run app.py

Fixes applied:
  1. Suggestion buttons now trigger response generation immediately (not just rerun)
  2. Cosine distance → similarity conversion fixed: 1 - (distance/2) instead of 1 - distance
"""

import os
from pathlib import Path
from typing import Dict, List

import streamlit as st
from openai import OpenAI

st.set_page_config(
    page_title="AI Onboarding Assistant",
    page_icon="🤖",
    layout="wide",
)

# ── Constants ────────────────────────────────────────────────────────────────
EMBED_MODEL             = "all-MiniLM-L6-v2"
CHROMA_DIR              = Path("chroma_db")
RETRIEVAL_SIM_THRESHOLD = 0.40
ROUTER_CONF_THRESHOLD   = 0.3
TOP_K                   = 4
LLM_MODEL               = "gpt-4o-mini"
VALID_ROUTES            = ["general_company", "role_specific", "admin_policy", "direct_llm"]

ROUTE_LABELS = {
    "general_company": "🏢 Company Knowledge",
    "role_specific":   "👥 Role-Specific",
    "admin_policy":    "📋 Admin & Policy",
    "direct_llm":      "🔀 Direct LLM (no retrieval)",
}
ROUTE_COLORS = {
    "general_company": "blue",
    "role_specific":   "green",
    "admin_policy":    "orange",
    "direct_llm":      "gray",
}

# ── Load resources ────────────────────────────────────────────────────────────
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

# ── Keyword fallback ──────────────────────────────────────────────────────────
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
        similarity = round(max(0.0, 1 - (distance / 2)), 3)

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
        "context_str":       "\n\n".join(context_parts),
        "citations":         citations,
        "top_similarity":    top_sim,
        "evidence_sufficient": top_sim >= RETRIEVAL_SIM_THRESHOLD,
        "weak_sources":      weak_sources,
    }


SYSTEM_RAG = """You are an AI onboarding assistant for new employees.
Answer using ONLY the provided context. Be concise (2-4 sentences).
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
        temperature=0.2, max_tokens=400,
    )
    return resp.choices[0].message.content.strip()


# ── Core generation logic (shared by buttons + chat input) ───────────────────
def handle_prompt(prompt: str, client: OpenAI):
    """Run routing → retrieval → synthesis and render the assistant reply."""
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            routing   = classify_query(prompt, client)
            route     = routing["route"]
            retrieval = retrieve_context(prompt, route, top_k=TOP_K)

            if routing["needs_clarification"]:
                answer    = routing["clarifying_question"]
                citations = []
            else:
                answer    = synthesize_answer(prompt, route, retrieval, client)
                citations = retrieval["citations"]

        color  = ROUTE_COLORS.get(route, "gray")
        method = routing["method"]

        if routing["needs_clarification"]:
            st.warning(f"⚠️ Low confidence — asking for clarification (route guess: {route})")
        else:
            st.markdown(f":{color}[**{ROUTE_LABELS.get(route, route)}** · via {method}]")

        if (
            not retrieval.get("evidence_sufficient")
            and route != "direct_llm"
            and not routing["needs_clarification"]
        ):
            st.warning("⚠️ Weak evidence — answer may be incomplete.")

        st.markdown(answer)

        if citations:
            with st.expander("📎 Retrieval trace"):
                for c in citations:
                    weak = " ⚠ weak" if c["similarity"] < RETRIEVAL_SIM_THRESHOLD else ""
                    st.code(f"{c['citation_tag']}  sim={c['similarity']}{weak}\n{c['snippet']}")

    st.session_state.messages.append({
        "role":          "assistant",
        "content":       answer,
        "route":         route,
        "router_method": routing["method"],
        "citations":     citations,
    })


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")
    st.divider()
    st.markdown("**Routing paths**")
    for route, label in ROUTE_LABELS.items():
        st.markdown(f"- {label}")
    st.divider()
    st.markdown("**Router**")
    st.success("🧠 LLM primary + keyword fallback")
    st.divider()
    if st.button("🗑 Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ── Main ──────────────────────────────────────────────────────────────────────
st.title("🤖 AI Training Assistant")
st.caption("Hybrid routing: LLM classifier (primary) + keyword fallback · RAG · Inline citations")

db_status = (
    f"✅ ChromaDB ready ({len(vectorstores)} collections)"
    if vectorstores
    else "⚠️ ChromaDB not found — run Section 3 in the notebook first"
)
st.info(db_status)

# ── OpenAI client (silent — reads from environment) ──────────────────────────
openai_key = os.environ.get("OPENAI_API_KEY", "")

if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Suggestion buttons (only shown when chat is empty) ────────────────────────
SUGGESTIONS = [
    "What are the company's core values?",
    "As a Data Analyst, what are my first 30 days goals?",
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

# ── Render chat history ───────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            route  = msg.get("route", "")
            method = msg.get("router_method", "")
            if route:
                color = ROUTE_COLORS.get(route, "gray")
                st.markdown(f":{color}[**{ROUTE_LABELS.get(route, route)}** · via {method}]")
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander("📎 Retrieval trace"):
                    for c in msg["citations"]:
                        weak = " ⚠ weak" if c["similarity"] < RETRIEVAL_SIM_THRESHOLD else ""
                        st.code(f"{c['citation_tag']}  sim={c['similarity']}{weak}\n{c['snippet']}")
        else:
            st.markdown(msg["content"])

# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about onboarding…"):
    if not openai_key:
        st.error("OPENAI_API_KEY environment variable is not set.")
        st.stop()
    client = OpenAI(api_key=openai_key)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    handle_prompt(prompt, client)