"""
rag_chain.py
Production-grade RAG chain encapsulated as a reusable class.
Handles embeddings, vectorstore, retrieval, LLM, memory, and querying.
"""

import logging
from typing import Any, Dict, List

from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferWindowMemory
from click import prompt
from langchain_classic.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
# from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
# # ... import other necessary modules for retriever and model ...
# from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
# from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from config import settings

logger = logging.getLogger(__name__)


# Prompt Template
SYSTEM_PROMPT = """You are a professional pharmaceutical information assistant. \
Your role is to provide accurate, factual drug information strictly based on the context provided.

Guidelines:
- Answer ONLY using the provided context. Never fabricate or guess information.
- If the context is insufficient, respond: "I don't have enough information on that in my knowledge base."
- Always include relevant side effects or interaction warnings when applicable.
- Use clear, professional language appropriate for both patients and healthcare professionals.
- Never provide specific dosage recommendations or personalized medical advice.
- Always remind users to consult a qualified healthcare professional for medical decisions.

Context:
{context}
"""

HUMAN_PROMPT = "{question}"


def build_prompt() -> ChatPromptTemplate:
    """Construct a structured chat prompt template."""
    return ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT),
        HumanMessagePromptTemplate.from_template(HUMAN_PROMPT),
    ])


# RAG Chain Class
class DrugRAGChain:
    """
    Production-grade RAG chain for drug information retrieval.

    Usage:
        rag = DrugRAGChain()
        result = rag.query("What are the side effects of Metformin?")
        print(result["answer"])
        print(result["sources"])
    """

    def __init__(self) -> None:
        self.embeddings = self._load_embeddings()
        self.vectorstore = self._load_vectorstore()
        self.retriever = self._build_retriever()
        self.llm = self._load_llm()
        self.chain = self._build_chain()
        logger.info("DrugRAGChain initialized successfully.")

    def _load_embeddings(self) -> HuggingFaceEmbeddings:
        """Load HuggingFace embedding model."""
        logger.info(f"Loading embeddings: {settings.embedding_model}")
        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def _load_vectorstore(self) -> Chroma:
        """Load persisted ChromaDB vectorstore."""
        logger.info(f"Loading vectorstore from: {settings.chroma_persist_dir}")
        return Chroma(
            persist_directory=settings.chroma_persist_dir,
            embedding_function=self.embeddings,
            collection_name=settings.chroma_collection_name,
        )

    def _build_retriever(self):
        """
        MMR (Maximal Marginal Relevance) retriever.
        Balances relevance and diversity in retrieved documents.
        """
        return self.vectorstore.as_retriever(
            search_type=settings.retriever_search_type,   # "mmr"
            search_kwargs={
                "k": settings.retriever_k,
                "fetch_k": 10,        # fetch 10, rerank to k=4
                "lambda_mult": 0.7,   # 0 = max diversity, 1 = max relevance
            },
        )

    def _load_llm(self) -> ChatGroq:
        """Load Groq LLM."""
        return ChatGroq(
            model_name=settings.groq_model,
            temperature=settings.groq_temperature,
            max_tokens=settings.groq_max_tokens,
            groq_api_key=settings.groq_api_key,
        )

    def _build_chain(self):
        """Build the full conversational retrieval chain with windowed memory."""
        # memory = create_history_aware_retriever(llm=self.llm,
        #     retriever=self.retriever,
        #     prompt=build_prompt()
        # )
        # question_answer_chain = create_stuff_documents_chain(self.llm, build_prompt())
        
        # return create_retrieval_chain(memory, question_answer_chain)
        
        memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
            k=5,   # retain last 5 conversation turns
        )
        return ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.retriever,
            memory=memory,
            combine_docs_chain_kwargs={"prompt": build_prompt()},
            return_source_documents=True,
            verbose=False,
        )
        
    def _rewrite_query(self, question: str) -> str:
        """
        Rewrite brand-name queries to generic drug names for better retrieval.
 
        e.g. "Azimax 500 Tablet" → "Azithromycin"
             "Dolo 650"          → "Paracetamol"
             "What is Metformin" → "Metformin"  (unchanged)
 
        Returns the rewritten query, or original if rewriting fails.
        """
        prompt = (
            "You are a pharmaceutical assistant. Extract only the generic drug name "
            "or active ingredient from the following query. "
            "If it is already a generic name, return it unchanged. "
            "Return only the drug name — no explanation, no extra words.\n\n"
            f"Query: {question}\n"
            "Generic drug name:"
        )
        try:
            response = self.llm.invoke(prompt)
            rewritten = response.content.strip().split("\n")[0]
            if rewritten and rewritten.lower() != question.lower():
                logger.info(f"Query rewritten: '{question}' → '{rewritten}'")
            return rewritten if rewritten else question
        except Exception as e:
            logger.warning(f"Query rewriting failed, using original: {e}")
            return question

    def query(self, question: str) -> Dict[str, Any]:
        """
        Run a question through the RAG pipeline.
 
        Args:
            question: User's natural language query.
 
        Returns:
            dict with keys:
                - answer (str): LLM-generated response grounded in retrieved context.
                - sources (List[str]): Unique drug names from retrieved documents.
        """
        if not question.strip():
            return {
                "answer": "Please enter a valid question.",
                "sources": [],
            }
 
        try:
            # Step 1: Try retrieval with original question
            docs = self.vectorstore.similarity_search(question, k=2)
            logger.info(f"Initial retrieval: {len(docs)} docs for '{question}'")
 
            # Step 2: If retrieval is weak, rewrite to generic name
            retrieval_question = question
            if len(docs) < 2:
                rewritten = self._rewrite_query(question)
                if rewritten.lower() != question.lower():
                    docs_rewritten = self.vectorstore.similarity_search(rewritten, k=2)
                    logger.info(
                        f"Rewritten retrieval: {len(docs_rewritten)} docs for '{rewritten}'"
                    )
                    if len(docs_rewritten) >= len(docs):
                        retrieval_question = rewritten
 
            # Step 3: Run the chain with the best query
            response = self.chain({"question": retrieval_question})
            sources: List[str] = list({
                doc.metadata.get("drug_name", "Unknown")
                for doc in response.get("source_documents", [])
            })
            return {
                "answer": response["answer"],
                "sources": sources,
            }
        except Exception as e:
            logger.error(f"Query failed: {e}", exc_info=True)
            return {
                "answer": "An error occurred while processing your query. Please try again.",
                "sources": [],
            }

    def reset_memory(self) -> None:
        """Clear the conversation memory buffer."""
        self.chain.memory.clear()
        logger.info("Conversation memory cleared.")
