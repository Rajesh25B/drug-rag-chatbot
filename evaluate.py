"""
evaluate.py
RAGAS evaluation for the Drug RAG pipeline.
Measures faithfulness, answer relevancy, context precision, and context recall.

Usage:
    python evaluate.py
"""

import logging
import sys

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from rag_chain import DrugRAGChain

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# Evaluation Test Set
# Ground truths should reflect what your dataset actually contains.
# Update these to match your DrugBank/Kaggle dataset domain.
EVAL_SET = [
    {
        "question": "What are the side effects of Metformin?",
        "ground_truth": (
            "Metformin side effects include nausea, vomiting, diarrhea, "
            "stomach upset, and rarely lactic acidosis."
        ),
    },
    {
        "question": "What drugs interact with Warfarin?",
        "ground_truth": (
            "Warfarin interacts with NSAIDs, antibiotics, antifungals, "
            "and other drugs that affect bleeding or clotting."
        ),
    },
    {
        "question": "What is Aspirin used for?",
        "ground_truth": (
            "Aspirin is used as a pain reliever, anti-inflammatory, "
            "fever reducer, and antiplatelet agent to prevent blood clots."
        ),
    },
    {
        "question": "What are the side effects of Amoxicillin?",
        "ground_truth": (
            "Amoxicillin side effects include nausea, diarrhea, skin rash, "
            "and allergic reactions including anaphylaxis in rare cases."
        ),
    },
    {
        "question": "What is the mechanism of action of Lisinopril?",
        "ground_truth": (
            "Lisinopril is an ACE inhibitor that blocks angiotensin-converting enzyme, "
            "reducing angiotensin II production and lowering blood pressure."
        ),
    },
]


# Evaluation Runner
def run_evaluation(output_path: str = "ragas_results.csv") -> None:
    """
    Run RAGAS evaluation on the RAG pipeline and save results.

    Args:
        output_path: Path to save evaluation results CSV.
    """
    logger.info("=" * 60)
    logger.info("Starting RAGAS Evaluation")
    logger.info("=" * 60)

    rag = DrugRAGChain()

    questions, answers, contexts, ground_truths = [], [], [], []

    for item in EVAL_SET:
        question = item["question"]
        ground_truth = item["ground_truth"]

        logger.info(f"Evaluating: {question}")

        # Get RAG answer
        result = rag.query(question)
        answer = result["answer"]

        # Get retrieved context chunks separately for evaluation
        retrieved_docs = rag.vectorstore.similarity_search(question, k=4)
        context_chunks = [doc.page_content for doc in retrieved_docs]

        questions.append(question)
        answers.append(answer)
        contexts.append(context_chunks)
        ground_truths.append(ground_truth)

        # Reset memory between evaluations to avoid contamination
        rag.reset_memory()

    # Build RAGAS dataset
    eval_dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    logger.info("Running RAGAS metrics...")
    results = evaluate(
        eval_dataset,
        metrics=[
            faithfulness,         # Is the answer grounded in the retrieved context?
            answer_relevancy,     # Does the answer actually address the question?
            context_precision,    # Are retrieved chunks relevant to the question?
            context_recall,       # Does the retrieved context cover the ground truth?
        ],
    )

    # Save and display results
    df = results.to_pandas()
    df.to_csv(output_path, index=False)
    logger.info(f"Results saved to: {output_path}")

    print("\n" + "=" * 60)
    print("RAGAS Evaluation Results")
    print("=" * 60)
    display_cols = [
        "question", "faithfulness",
        "answer_relevancy", "context_precision", "context_recall",
    ]
    print(df[display_cols].to_string(index=False))

    print("\n── Aggregate Scores ──")
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if metric in df.columns:
            print(f"  {metric:<25} {df[metric].mean():.4f}")

    print("=" * 60)


if __name__ == "__main__":
    run_evaluation()
