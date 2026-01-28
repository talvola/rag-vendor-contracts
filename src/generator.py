"""LLM generation using Anthropic Claude via LangChain."""

from typing import List, Optional
from langchain_core.documents import Document
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import config


def get_llm() -> ChatAnthropic:
    """Get the Anthropic Claude LLM."""
    return ChatAnthropic(
        model=config.LLM_MODEL,
        anthropic_api_key=config.ANTHROPIC_API_KEY,
        temperature=0
    )


def format_context(documents: List[Document]) -> str:
    """
    Format retrieved documents as context for the LLM.

    Args:
        documents: List of retrieved Document objects

    Returns:
        Formatted context string with source citations
    """
    context_parts = []

    for i, doc in enumerate(documents, 1):
        vendor = doc.metadata.get('vendor', 'Unknown')
        filename = doc.metadata.get('filename', 'Unknown')
        page = doc.metadata.get('page', 'N/A')

        context_parts.append(
            f"[Source {i}: {vendor} - {filename}, Page {page}]\n{doc.page_content}"
        )

    return "\n\n---\n\n".join(context_parts)


def create_rag_chain():
    """Create the RAG chain for question answering."""
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that answers questions about vendor contracts.
Use the provided context to answer the question accurately.
Always cite your sources by referencing the vendor name and document.
If the context doesn't contain enough information to answer, say so clearly.

Context:
{context}"""),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()
    return chain


def generate_answer(question: str, documents: List[Document]) -> str:
    """
    Generate an answer using retrieved documents as context.

    Args:
        question: The user's question
        documents: Retrieved context documents

    Returns:
        Generated answer with source citations
    """
    if not documents:
        return "I couldn't find any relevant information in the vendor contracts to answer your question."

    context = format_context(documents)
    chain = create_rag_chain()

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    return answer


def generate_with_sources(question: str, documents: List[Document]) -> dict:
    """
    Generate an answer and return sources separately.

    Args:
        question: The user's question
        documents: Retrieved context documents

    Returns:
        Dict with 'answer' and 'sources' keys
    """
    answer = generate_answer(question, documents)

    sources = []
    for doc in documents:
        sources.append({
            "vendor": doc.metadata.get('vendor'),
            "filename": doc.metadata.get('filename'),
            "page": doc.metadata.get('page'),
            "doc_id": doc.metadata.get('doc_id')
        })

    return {
        "answer": answer,
        "sources": sources
    }


if __name__ == "__main__":
    # Test generation
    from src.retriever import retrieve_documents

    test_question = "What are the payment terms in the contracts?"
    print(f"Question: {test_question}\n")

    # Retrieve documents
    docs = retrieve_documents(test_question)
    print(f"Retrieved {len(docs)} documents\n")

    # Generate answer
    result = generate_with_sources(test_question, docs)

    print(f"Answer:\n{result['answer']}\n")
    print(f"Sources:")
    for source in result['sources']:
        print(f"  - {source['vendor']}: {source['filename']} (Page {source['page']})")
