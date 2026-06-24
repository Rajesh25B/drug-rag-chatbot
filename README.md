---
title: Drug RAG Chatbot
emoji: 💊
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.19.0
app_file: app.py
pinned: false
---

# 💊 drug-rag-chatbot

A Retrieval-Augmented Generation (RAG) chatbot for querying drug information — side effects, uses, interactions, and safety advice. Built from scratch using Sentence-Transformers, ChromaDB, and Groq LLM, deployed on HuggingFace Spaces with Gradio.

🔗 **Live Demo:** [huggingface.co/spaces/rajeshb0425/drug-rag-chatbot](https://huggingface.co/spaces/rajeshb0425/drug-rag-chatbot)

---

## 🔍 What It Does

Ask natural language questions about medications and get grounded answers retrieved from a real-world drug information dataset.

**Example queries:**
- _"What are the side effects of Metformin?"_
- _"What drugs interact with Warfarin?"_
- _"What is Aspirin used for?"_
- _"Describe Amoxicillin."_

> ⚠️ **Disclaimer:** This chatbot is for informational purposes only. It is not a substitute for professional medical advice.

---

## 🏗️ How It Works

```
User Query
    │
    ▼
Sentence-Transformers (all-MiniLM-L6-v2) — embed the query
    │
    ▼
ChromaDB — similarity search over drug knowledge base
    │
    ▼
Top-3 Relevant Drug Records (context)
    │
    ▼
Groq LLM (llama-3.1-8b-instant) + Retrieved Context
    │
    ▼
Grounded Response
```

**Pipeline steps:**
1. Drug dataset (Excel) loaded and converted into structured text — one block per drug, combining name, uses, side effects, safety advice, etc.
2. Each text block embedded using `sentence-transformers/all-MiniLM-L6-v2`
3. Embeddings stored in a persistent ChromaDB collection (batched insertion)
4. At query time, the question is embedded and the top-3 most similar drug records are retrieved
5. Retrieved context + user question passed to Groq's `llama-3.1-8b-instant` model
6. Model generates a grounded, context-aware answer

Built directly from a from-scratch RAG implementation — custom `EmbeddingManager`, `VectorStore`, and `RAGRetriever` classes, no LangChain abstraction layer. Every component is hand-written and understood end-to-end.

---

## 🛠️ Tech Stack

| Component | Tool |
|-----------|------|
| Embeddings | Sentence-Transformers `all-MiniLM-L6-v2` |
| Vector Store | ChromaDB (persistent) |
| LLM | Groq `llama-3.1-8b-instant` |
| UI | Gradio `ChatInterface` |
| Dataset | Medicine Information Dataset (Kaggle), 3,000-row sample |
| Deployment | HuggingFace Spaces |

---

## 🚀 Getting Started Locally

### 1. Clone the repo

```bash
git clone https://github.com/Rajesh25B/drug-rag-chatbot.git
cd drug-rag-chatbot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your dataset

Place your drug information Excel file at `data/MID.xlsx`. Expected columns:
`Name, Link, Contains, ProductIntroduction, ProductUses, ProductBenefits, SideEffect, HowToUse, HowWorks, QuickTips, SafetyAdvice, Chemical_Class, Habit_Forming, Therapeutic_Class, Action_Class`

### 4. Set your Groq API key

```bash
export GROQ_API_KEY=your_groq_api_key_here
```

Get a free key at [console.groq.com](https://console.groq.com)

### 5. Run the app

```bash
python app.py
```

First run builds the ChromaDB vector store (a few minutes for 3,000 rows). Subsequent runs skip straight to launch.

Open `http://localhost:7860` in your browser.

---

## ⚙️ Design Decisions

- **Dataset sampled to 3,000 rows** — the full dataset has 190K+ entries; embedding all of them on a free-tier CPU isn't practical and isn't needed to demonstrate the pipeline.
- **Batched embedding + insertion** — both embedding generation and ChromaDB writes happen in batches with progress logging, to avoid silent hangs on large datasets.
- **Context truncated per query, `max_tokens` kept modest** — keeps each request well under Groq's free-tier rate limits.
- **`cache_examples=False`** — Gradio's `ChatInterface` pre-runs example queries at startup by default; disabled here to avoid firing multiple LLM calls simultaneously on launch.

---

## 🔮 Future Improvements

- RAGAS evaluation (faithfulness, answer relevancy, context recall)
- Hybrid search (semantic + keyword)
- Reranking retrieved results
- Multi-turn conversational memory
- Brand-name → generic-name query rewriting

---

## 👤 Author

**Rajesh Basvoju**
Python Full Stack Developer | Transitioning to AI/ML Engineering
[GitHub](https://github.com/Rajesh25B) · [HuggingFace](https://huggingface.co/rajeshb0425)

---

## 📄 License

MIT License
