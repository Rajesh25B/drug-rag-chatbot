"""
ingest.py
Production-grade ingestion pipeline.
Run once to build the ChromaDB vectorstore from the drug dataset.

Usage:
    python ingest.py
"""

import logging
import sys
from pathlib import Path
from typing import List

import pandas as pd
from langchain_classic.schema import Document
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from config import settings

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# Step 1: Load Dataset
def load_dataset(path: str) -> pd.DataFrame:
    """Load and validate the drug dataset from CSV."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {file_path}\n"
            "Download a drug dataset from Kaggle and place it in the data/ folder."
        )

    df = pd.read_csv(file_path)
    logger.info(f"Dataset loaded | Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    logger.info(f"Columns detected: {df.columns.tolist()}")

    # Drop fully empty rows
    df.dropna(how="all", inplace=True)
    return df


# Step 2: Build Documents
def build_documents(df: pd.DataFrame) -> List[Document]:
    """
    Convert each dataset row into a LangChain Document with structured content.

    NOTE: Column names below reflect common DrugBank/Kaggle datasets.
    Adjust them to match your actual CSV column names after inspecting the data.
    """
    documents: List[Document] = []
    skipped = 0

    for idx, row in df.iterrows():
        # Extract fields (adjust column names to match your dataset)
        name = str(row.get("Name", "Unknown")).strip()
        description = str(row.get("ProductIntroduction", "")).strip()
        indication = str(row.get("Contains", "")).strip()
        side_effects = str(row.get("SideEffect", "")).strip()
        interactions = str(row.get("HowWorks", "")).strip()
        # categories = str(row.get("categories", "")).strip()
        mechanism = str(row.get("Action_Class", "")).strip()
        usage = str(row.get("HowToUse", "")).strip()

        # Skip rows with no meaningful content
        has_content = any(
            val and val.lower() not in ("nan", "none", "")
            for val in [description, indication, side_effects, interactions]
        )
        if not has_content:
            skipped += 1
            continue

        # Build structured text block
        parts = [f"Drug Name: {name}"]

        if description and description.lower() not in ("nan", "none"):
            parts.append(f"Description: {description}")
        if indication and indication.lower() not in ("nan", "none"):
            parts.append(f"Indication (Uses): {indication}")
        if mechanism and mechanism.lower() not in ("nan", "none"):
            parts.append(f"Mechanism of Action: {mechanism}")
        if side_effects and side_effects.lower() not in ("nan", "none"):
            parts.append(f"Side Effects: {side_effects}")
        if interactions and interactions.lower() not in ("nan", "none"):
            parts.append(f"Drug Interactions: {interactions}")
        # if categories and categories.lower() not in ("nan", "none"):
        #     parts.append(f"Categories: {categories}")
        if usage and usage.lower() not in ("nan", "none"):
            parts.append(f"Usage: {usage}")

        content = "\n".join(parts)

        # Metadata for source tracking
        metadata = {
            "drug_name": name,
            "source": "drugbank",
            "row_index": int(idx),
        }

        documents.append(Document(page_content=content, metadata=metadata))

    logger.info(f"Documents built: {len(documents)} | Skipped (empty): {skipped}")
    return documents


# Step 3: Chunk Documents
def chunk_documents(documents: List[Document]) -> List[Document]:
    """Split documents into overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_documents(documents)
    logger.info(
        f"Chunks created: {len(chunks)} "
        f"(chunk_size={settings.chunk_size}, overlap={settings.chunk_overlap})"
    )
    return chunks


# Step 4: Build Vectorstore
def build_vectorstore(chunks: List[Document]) -> Chroma:
    """Embed chunks and persist to ChromaDB."""
    logger.info(f"Loading embedding model: {settings.embedding_model}")
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    logger.info("Building ChromaDB vectorstore — this may take a few minutes...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=settings.chroma_persist_dir,
        collection_name=settings.chroma_collection_name,
    )
    vectorstore.persist()

    total_vectors = vectorstore._collection.count()
    logger.info(
        f"Vectorstore persisted at: {settings.chroma_persist_dir} | "
        f"Total vectors: {total_vectors}"
    )
    return vectorstore


# Main Pipeline
def run_ingestion() -> None:
    """Execute the full ingestion pipeline."""
    logger.info("=" * 60)
    logger.info("Drug RAG — Ingestion Pipeline Starting")
    logger.info("=" * 60)

    try:
        df = load_dataset(settings.data_path)
        documents = build_documents(df)
        chunks = chunk_documents(documents)
        build_vectorstore(chunks)
        logger.info("=" * 60)
        logger.info("✅ Ingestion complete. Run app.py to start the chatbot.")
        logger.info("=" * 60)
    except FileNotFoundError as e:
        logger.error(f"❌ {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ Ingestion failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    run_ingestion()
