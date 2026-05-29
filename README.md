# AI Training Assistant for New Employees

An AI-powered onboarding assistant using RAG, query routing, ChromaDB, and OpenAI.

---

## Stack

| Layer | Tool |
|---|---|
| PDF parsing | pdfminer.six |
| Chunking | LangChain RecursiveCharacterTextSplitter |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (free, local) |
| Vector store | ChromaDB (persisted to `chroma_db/`) |
| Routing | Keyword classifier (4 paths) |
| LLM synthesis | OpenAI `gpt-4o-mini` |
| UI | Streamlit |

---

## Project Structure

```
project/
├── training_assistant.ipynb   ← Main notebook (run this first)
├── app.py                     ← Streamlit UI
├── requirements.txt
├── README.md
├── corpus/                    ← Your documents go here
│   ├── company/               → general_company route
│   ├── roles/                 → role_specific route
│   ├── policies/              → admin_policy route
│   ├── admin/                 → admin_policy route
│   └── faq/                   → admin_policy route
├── evaluation_set.csv         ← 20 labeled test questions
└── chroma_db/                 ← Auto-created by notebook Section 3
```

---

## Setup

### 1. Prerequisites
- Python 3.10 or higher
- VS Code with Python + Jupyter extensions
- `uv` package manager

### 2. Install uv

```bash
# Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Mac / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 3. Create virtual environment & install dependencies

```bash
uv venv
# Activate — Windows:
.venv\Scripts\activate
# Activate — Mac/Linux:
source .venv/bin/activate

uv pip install -r requirements.txt
```

### 4. Add your documents

Place your `.md`, `.txt`, or `.pdf` files inside `corpus/` in the correct subfolder:

```
corpus/company/      ← company overview, values, norms
corpus/roles/        ← data analyst, product manager guides
corpus/policies/     ← expense, leave, conduct, security
corpus/admin/        ← IT access, timesheets, HR processes
corpus/faq/          ← onboarding FAQ
```

### 5. Set your OpenAI API key

Either export it in your terminal:
```bash
export OPENAI_API_KEY=sk-...
```
Or paste it directly in the Streamlit sidebar when the app runs.

---

## Usage

### Step 1 — Run the notebook

Open `training_assistant.ipynb` in VS Code.  
Select your `.venv` as the kernel (bottom-right corner).  
Run all cells top to bottom (Ctrl+Shift+P → "Run All").

The notebook will:
1. Parse and chunk all documents in `corpus/`
2. Generate embeddings and save to `chroma_db/`
3. Test the router, retrieval, and OpenAI synthesis
4. Run the 20-question evaluation and save `eval_results.csv`

### Step 2 — Launch the Streamlit UI

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`

---

## Routing Logic

```
User Question
     │
     ▼
 Keyword Classifier
     │
     ├── general_company  → corpus/company/     → ChromaDB col_general_company
     ├── role_specific    → corpus/roles/        → ChromaDB col_role_specific
     ├── admin_policy     → corpus/policies/     → ChromaDB col_admin_policy
     │                      corpus/admin/
     │                      corpus/faq/
     └── direct_llm       → No retrieval → Polite refusal / redirect
```

---

## Evaluation

The notebook Section 7 runs all 20 questions from `evaluation_set.csv` and reports:

- **Routing accuracy** — predicted route vs expected route
- **Key-phrase match** — answer contains gold key phrases
- **Citation match** — retrieved the expected source file

Results are saved to `eval_results.csv`.

---

## Extending

- **Add more documents:** Drop files in the correct `corpus/` subfolder and re-run Section 3.
- **Improve routing:** Add keywords to `ROUTE_KEYWORDS` in the notebook and `app.py`.
- **Swap LLM:** Change `LLM_MODEL = "gpt-4o-mini"` to `"gpt-4o"` for higher quality.
- **Better embeddings:** Replace `all-MiniLM-L6-v2` with `text-embedding-3-small` (OpenAI) for improved retrieval.
