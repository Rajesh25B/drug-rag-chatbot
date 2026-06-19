"""
app.py
Production-grade Gradio interface for the Drug Interaction RAG Chatbot.
Initializes the RAG chain once at startup and serves queries via Gradio UI.

Usage:
    python app.py
"""

# Standard imports
import logging
import sys
import gradio as gr

# Third-party imports
from typing import Dict, List, Tuple

# Local imports
from rag_chain import DrugRAGChain

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger = logging.getLogger(__name__)

# Initialize RAG chain once at startup
logger.info("Initializing DrugRAGChain — loading models and vectorstore...")

rag = DrugRAGChain()

logger.info("RAG chain ready. Launching Gradio interface...")

# Example queries
EXAMPLES = [
    "What are the side effects of Metformin?",
    "Can I take Ibuprofen with Warfarin?",
    "What is the mechanism of action of Aspirin?",
    "What drugs interact with Lisinopril?",
    "Describe the uses of Amoxicillin.",
]

# Chat handler
def respond(
    message: str,
    history: List[Dict[str, str]],
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], str]:
    """
    Handle user message and return updated chat history.

    Args:
        message: Current user input.
        history: List of {"role": ..., "content": ...} message dicts.

    Returns:
        Tuple of (updated chatbot, updated history state, cleared input box).
    """
    if not message.strip():
        return history, history, ""

    result = rag.query(message)
    answer = result["answer"]
    sources = result["sources"]

    if sources:
        source_line = "\n\n📚 **Sources:** " + ", ".join(sources)
        answer += source_line

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    return history, history, ""


def clear_conversation() -> Tuple[List, List, str]:
    """Reset conversation state and clear LLM memory."""
    rag.reset_memory()
    return [], [], ""


# Gradio UI
with gr.Blocks(
    title="Drug Interaction RAG Chatbot",
    theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
    css="""
        .disclaimer { font-size: 12px; color: #888; margin-top: 4px; }
        .example-btn { text-align: left !important; }
    """,
) as demo:

    # ── Header ────────────────────────────────────────────────────────────────
    gr.Markdown("""
    # 💊 Drug Interaction RAG Chatbot
    Ask about drug side effects, interactions, mechanisms of action, and indications.
    Powered by **LangChain · ChromaDB · HuggingFace Embeddings · Groq LLM**.
    """)

    gr.Markdown("""
    <div class="disclaimer">
    ⚠️ <strong>Disclaimer:</strong> This tool is for informational/testing purposes only and does not 
    constitute medical advice.
    
    Always consult a qualified healthcare professional before making any medical decisions.
    </div>
    """)

    # Layout
    with gr.Row():

        # Chat column
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="Drug Info Assistant",
                height=480,
            )

            with gr.Row():
                msg_box = gr.Textbox(
                    placeholder="e.g. What are the side effects of Metformin?",
                    label="Your Question",
                    scale=4,
                    autofocus=True,
                    lines=1,
                )
                submit_btn = gr.Button("Send ➤", variant="primary", scale=1)

            with gr.Row():
                clear_btn = gr.Button("🗑️ Clear Conversation", variant="secondary")

        # Sidebar: example queries
        with gr.Column(scale=1):
            gr.Markdown("### 💡 Try These Questions")
            for example in EXAMPLES:
                gr.Button(
                    value=example,
                    size="sm",
                    elem_classes="example-btn",
                ).click(
                    fn=lambda x=example: x,
                    outputs=msg_box,
                )

    # State
    history_state = gr.State([])

    # Events
    submit_btn.click(
        fn=respond,
        inputs=[msg_box, history_state],
        outputs=[chatbot, history_state, msg_box],
    )

    msg_box.submit(
        fn=respond,
        inputs=[msg_box, history_state],
        outputs=[chatbot, history_state, msg_box],
    )

    clear_btn.click(
        fn=clear_conversation,
        outputs=[chatbot, history_state, msg_box],
    )


# Launch
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
    )


# import os
# import uuid
# import numpy as np
# import pandas as pd
# import gradio as gr
# import chromadb

# from sentence_transformers import SentenceTransformer
# from langchain_groq import ChatGroq


# class EmbeddingManager:
#     def __init__(self, model_name="all-MiniLM-L6-v2"):
#         self.model = SentenceTransformer(model_name)
#         print(f"Embedding model loaded: {model_name}")

#     def generate_embeddings(self, texts):
#         return self.model.encode(texts, show_progress_bar=False)


# class VectorStore:
#     def __init__(self, collection_name="drug_documents", persist_directory="./chroma_db"):
#         os.makedirs(persist_directory, exist_ok=True)
#         self.client = chromadb.PersistentClient(path=persist_directory)
#         self.collection = self.client.get_or_create_collection(name=collection_name)
#         print(f"VectorStore ready. Docs in collection: {self.collection.count()}")

#     def add_documents(self, texts, embeddings):
#         ids = [f"doc_{uuid.uuid4().hex[:8]}_{i}" for i in range(len(texts))]
#         self.collection.add(
#             ids=ids,
#             embeddings=[e.tolist() for e in embeddings],
#             documents=texts
#         )
#         print(f"Added {len(texts)} docs. Total: {self.collection.count()}")

#     def count(self):
#         return self.collection.count()


# # Retriever (same as your notebook) 
# class RAGRetriever:
#     def __init__(self, vector_store, embedding_manager):
#         self.vector_store = vector_store
#         self.embedding_manager = embedding_manager

#     def retrieve(self, query, top_k=5):
#         query_embedding = self.embedding_manager.generate_embeddings([query])[0]
#         results = self.vector_store.collection.query(
#             query_embeddings=[query_embedding.tolist()],
#             n_results=top_k
#         )
#         docs = []
#         if results["documents"] and results["documents"][0]:
#             for doc, distance in zip(results["documents"][0], results["distances"][0]):
#                 similarity = 1 - distance
#                 docs.append({"content": doc, "similarity": round(similarity, 3)})
#         return docs


# # Load Excel dataset
# def load_excel_as_texts(filepath):
#     try:
#         df = pd.read_excel(filepath, engine="openpyxl")
#     except Exception as e:
#         raise ValueError(f"Could not read Excel file: {e}")

#     print(f"Dataset loaded — Rows: {df.shape[0]} | Columns: {df.columns.tolist()}")

#     column_labels = {
#         "Name":                "Drug Name",
#         "Contains":            "Active Ingredients",
#         "ProductIntroduction": "Introduction",
#         "ProductUses":         "Uses",
#         "ProductBenefits":     "Benefits",
#         "SideEffect":          "Side Effects",
#         "HowToUse":            "How To Use",
#         "HowWorks":            "How It Works",
#         "QuickTips":           "Quick Tips",
#         "SafetyAdvice":        "Safety Advice",
#         "Chemical_Class":      "Chemical Class",
#         "Habit_Forming":       "Habit Forming",
#         "Therapeutic_Class":   "Therapeutic Class",
#         "Action_Class":        "Action Class",
#     }

#     texts = []
#     for _, row in df.iterrows():
#         parts = []
#         for col, label in column_labels.items():
#             if col not in df.columns:
#                 continue
#             val = str(row[col]).strip()
#             if val and val.lower() not in ("nan", "none", ""):
#                 parts.append(f"{label}: {val}")
#         if parts:
#             texts.append("\n".join(parts))

#     print(f"Converted {len(texts)} rows into text documents")
#     return texts


# # RAG function
# def rag_answer(query, retriever, llm, top_k=5):
#     results = retriever.retrieve(query, top_k)
#     context = "\n\n".join([doc["content"] for doc in results]) if results else ""

#     if not context:
#         return "No relevant drug information found for your query. Please try rephrasing."

#     prompt = f"""You are a pharmaceutical information assistant.
#     Use the context below to answer the question accurately.
#     If the answer is not clearly in the context, say so honestly.
#     Always remind the user to consult a healthcare professional.

#     Context:
#     {context}

#     Question: {query}
#     Answer:"""

#     response = llm.invoke(prompt)
#     return response.content


# # Initialize everything at startup
# print("Starting Drug RAG Chatbot...")

# emb_manager = EmbeddingManager()
# vector_store = VectorStore()

# # Only ingest if ChromaDB is empty — skips on restarts
# if vector_store.count() == 0:
#     print("ChromaDB is empty. Running ingestion...")
#     texts = load_excel_as_texts("./data/MID.xlsx")
#     embeddings = emb_manager.generate_embeddings(texts)
#     vector_store.add_documents(texts, embeddings)
# else:
#     print("ChromaDB already populated. Skipping ingestion.")

# retriever = RAGRetriever(vector_store, emb_manager)

# llm = ChatGroq(
#     model_name="llama-3.1-8b-instant",
#     temperature=0.1,
#     max_tokens=1024,
#     api_key=os.environ["GROQ_API_KEY"]
# )

# print("Ready.")


# # Gradio UI
# def chat(message, history):
#     return rag_answer(message, retriever, llm)


# demo = gr.ChatInterface(
#     fn=chat,
#     # type="messages",
#     title="💊 Drug RAG Chatbot",
#     description=(
#         "Ask about drug side effects, interactions, and uses.\n\n"
#         "⚠️ For informational purposes only. Always consult a healthcare professional."
#     ),
#     examples=[
#         "What are the side effects of Metformin?",
#         "What drugs interact with Warfarin?",
#         "What is Aspirin used for?",
#         "Describe Amoxicillin.",
#     ],
# )

# if __name__ == "__main__":
#     demo.launch()
