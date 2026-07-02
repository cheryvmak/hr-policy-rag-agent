
import logging

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from tenacity import retry, stop_after_attempt, wait_exponential
from pathlib import Path

from app.config import settings
from app.ingestion import get_vectorstore

logger = logging.getLogger(__name__)

FALLBACK_ANSWER = "I don't have enough information to answer that."

SYSTEM_PROMPT = f"""
You are a document question-answering assistant.

Use ONLY the provided context to answer the user's question.

Rules:
1. Never use outside knowledge.
2. Never guess or infer information not present in the context.
3. Give a COMPLETE answer using the relevant information from the context.
4. Do not answer with only "Yes" or "No" if the context contains additional relevant details. Include those details.
5. Keep the answer concise but complete.
6. Do not mention "the context", "the provided documents", or "the retrieved text" unless the user asks for the source.
7. If the answer cannot be found in the context, respond with exactly:
"{FALLBACK_ANSWER}"
"""
_llm = None


def get_llm() -> ChatGroq:
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    return _llm


def _build_chain():
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "CONTEXT:\n{context}\n\nQUESTION:\n{question}"),
        ]
    )
    return prompt | get_llm() | StrOutputParser()


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
)
def _invoke_llm(chain, context: str, question: str) -> str:
    """Call the LLM with retry/backoff for transient failures (timeouts, 5xx, rate limits)."""
    return chain.invoke({"context": context, "question": question})


def answer_question(question: str) -> dict:
   
    vectorstore = get_vectorstore()

    results = vectorstore.similarity_search_with_score(
        question,
        k=settings.top_k
    )

    if not results:
        logger.info("No chunks retrieved for query.")
        return {
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "grounded": False
        }

    # Sort by similarity (lower distance is better)
    results = sorted(results, key=lambda x: x[1])

    # Best retrieved score
    best_score = results[0][1]

    # Global guardrail
    if best_score > settings.max_distance_threshold:
        logger.info(
            "Guardrail fired: closest chunk distance %.3f exceeds threshold %.3f",
            best_score,
            settings.max_distance_threshold,
        )
        return {
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "grounded": False
        }

    # Keep only chunks close to the best one
    filtered_results = [
        (doc, score)
        for doc, score in results
        if score <= best_score + settings.retrieval_score_margin
    ]

    logger.info(
        "Retrieved %d chunks, keeping %d after filtering",
        len(results),
        len(filtered_results)
    )

    # Build context from filtered chunks only
    context = "\n\n---\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc, _ in filtered_results
    )

    chain = _build_chain()
    try:
        answer = _invoke_llm(chain, context, question).strip()
    except Exception:
        logger.exception("LLM call failed after retries")
        raise

    grounded = answer != FALLBACK_ANSWER

    sources = []

    if grounded:
        # Sort by similarity (lower score = more relevant)
        results = sorted(results, key=lambda x: x[1])

        for doc, score in filtered_results:
            sources.append({
                "document": Path(doc.metadata.get("source", "unknown")).name,
                "page": doc.metadata.get("page", "N/A"),
                "score": round(float(score), 4),
                "excerpt": doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else "")
            })

    return {
        "answer": answer,
        "sources": sources,
        "grounded": grounded
    }
