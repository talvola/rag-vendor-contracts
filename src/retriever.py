"""Document retrieval using MongoDB Atlas Vector Search."""

from typing import List, Tuple, Optional
from langchain_core.documents import Document

import config
from src.embedder import get_vector_store


class Retriever:
    """Retriever for semantic search over vendor contracts."""

    def __init__(self, top_k: int = None):
        """
        Initialize the retriever.

        Args:
            top_k: Number of documents to retrieve (default from config)
        """
        self.top_k = top_k or config.TOP_K
        self.vector_store = get_vector_store()

    def retrieve(self, query: str) -> List[Document]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: The search query

        Returns:
            List of relevant Document objects
        """
        results = self.vector_store.similarity_search(
            query,
            k=self.top_k
        )
        return results

    def retrieve_with_scores(self, query: str) -> List[Tuple[Document, float]]:
        """
        Retrieve relevant documents with relevance scores.

        Args:
            query: The search query

        Returns:
            List of (Document, score) tuples
        """
        results = self.vector_store.similarity_search_with_score(
            query,
            k=self.top_k
        )
        return results

    def retrieve_by_vendor(self, query: str, vendor: str) -> List[Document]:
        """
        Retrieve documents filtered by vendor (Metadata Filtered RAG).

        Args:
            query: The search query
            vendor: Vendor name to filter by

        Returns:
            List of relevant Document objects from the specified vendor
        """
        if config.VECTOR_STORE == "chroma":
            # ChromaDB uses 'filter' parameter with $eq operator
            results = self.vector_store.similarity_search(
                query,
                k=self.top_k,
                filter={"vendor": vendor}
            )
        else:
            # MongoDB Atlas uses pre_filter
            results = self.vector_store.similarity_search(
                query,
                k=self.top_k,
                pre_filter={"vendor": {"$eq": vendor}}
            )
        return results

    def retrieve_by_vendor_with_scores(self, query: str, vendor: str) -> List[Tuple[Document, float]]:
        """
        Retrieve documents filtered by vendor with relevance scores.

        Args:
            query: The search query
            vendor: Vendor name to filter by

        Returns:
            List of (Document, score) tuples from the specified vendor
        """
        if config.VECTOR_STORE == "chroma":
            results = self.vector_store.similarity_search_with_score(
                query,
                k=self.top_k,
                filter={"vendor": vendor}
            )
        else:
            results = self.vector_store.similarity_search_with_score(
                query,
                k=self.top_k,
                pre_filter={"vendor": {"$eq": vendor}}
            )
        return results


def retrieve_documents(query: str, top_k: int = None) -> List[Document]:
    """
    Convenience function to retrieve documents.

    Args:
        query: The search query
        top_k: Number of documents to retrieve

    Returns:
        List of relevant Document objects
    """
    retriever = Retriever(top_k=top_k)
    return retriever.retrieve(query)


def retrieve_with_scores(query: str, top_k: int = None) -> List[Tuple[Document, float]]:
    """
    Convenience function to retrieve documents with scores.

    Args:
        query: The search query
        top_k: Number of documents to retrieve

    Returns:
        List of (Document, score) tuples
    """
    retriever = Retriever(top_k=top_k)
    return retriever.retrieve_with_scores(query)


def retrieve_by_vendor(query: str, vendor: str, top_k: int = None) -> List[Document]:
    """
    Convenience function to retrieve documents filtered by vendor.

    Args:
        query: The search query
        vendor: Vendor name to filter by
        top_k: Number of documents to retrieve

    Returns:
        List of relevant Document objects from the specified vendor
    """
    retriever = Retriever(top_k=top_k)
    return retriever.retrieve_by_vendor(query, vendor)


def extract_vendor_from_query(query: str, known_vendors: List[str]) -> Tuple[str, str]:
    """
    Extract vendor name from query if mentioned.

    Uses fuzzy matching to handle variations like:
    - "Anthropic" matches "Anthropic_AWS"
    - "anthropic" matches "Anthropic_AWS" (case insensitive)
    - "GitHub" matches "GitHub"

    Args:
        query: The user's query
        known_vendors: List of known vendor names from the collection

    Returns:
        Tuple of (matched_vendor_name or None, match_type: 'exact'|'partial'|None)
    """
    query_lower = query.lower()

    # First try exact match (case insensitive)
    for vendor in known_vendors:
        if vendor.lower() in query_lower:
            return vendor, "exact"

    # Try partial match (vendor name contains query term or vice versa)
    # This handles cases like "Anthropic" matching "Anthropic_AWS"
    query_words = set(query_lower.split())
    for vendor in known_vendors:
        vendor_lower = vendor.lower()
        # Check if any significant word from the query matches vendor
        for word in query_words:
            if len(word) > 3 and word in vendor_lower:
                return vendor, "partial"
        # Check if vendor name (without suffixes) is in query
        vendor_base = vendor_lower.split('_')[0].split(' ')[0]
        if len(vendor_base) > 3 and vendor_base in query_lower:
            return vendor, "partial"

    return None, None


def get_all_vendors() -> List[dict]:
    """
    Get all unique vendors from the collection with document counts.

    Returns:
        List of dicts with vendor info: [{"vendor": name, "doc_count": n, "files": [...]}]
    """
    from src.embedder import get_chroma_store

    if config.VECTOR_STORE != "chroma":
        # For MongoDB, would need different approach
        raise NotImplementedError("get_all_vendors only implemented for ChromaDB")

    store = get_chroma_store()
    # Get all metadata from the collection
    results = store._collection.get(include=["metadatas"])

    # Aggregate by vendor
    vendor_data = {}
    for metadata in results["metadatas"]:
        vendor = metadata.get("vendor", "Unknown")
        filename = metadata.get("filename", "")

        if vendor not in vendor_data:
            vendor_data[vendor] = {"vendor": vendor, "chunk_count": 0, "files": set()}

        vendor_data[vendor]["chunk_count"] += 1
        if filename:
            vendor_data[vendor]["files"].add(filename)

    # Convert to list and sort
    vendors = []
    for v in vendor_data.values():
        vendors.append({
            "vendor": v["vendor"],
            "chunk_count": v["chunk_count"],
            "file_count": len(v["files"]),
            "files": sorted(v["files"])
        })

    return sorted(vendors, key=lambda x: x["vendor"])


if __name__ == "__main__":
    # Test retrieval
    test_query = "What are the payment terms?"
    print(f"Query: {test_query}\n")

    results = retrieve_with_scores(test_query)

    for doc, score in results:
        print(f"{'='*50}")
        print(f"Score: {score:.4f}")
        print(f"Vendor: {doc.metadata.get('vendor')}")
        print(f"File: {doc.metadata.get('filename')}")
        print(f"Content: {doc.page_content[:200]}...")
