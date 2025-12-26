"""Query API endpoint with LangChain + Ollama integration."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Literal
import logging

from core.config import settings
from core.retriever import hybrid_retriever, RetrievalResult
from core.store import vector_store

router = APIRouter(prefix="/query", tags=["query"])
logger = logging.getLogger(__name__)


# LangChain + Ollama imports (lazy loaded)
_llm = None
_qa_chain = None


def get_llm():
    """Get or create the Ollama LLM instance."""
    global _llm
    if _llm is None:
        from langchain_community.llms import Ollama
        _llm = Ollama(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            temperature=settings.ollama_temperature,
            num_ctx=settings.ollama_num_ctx,
        )
    return _llm


# Request/Response Models

class QueryRequest(BaseModel):
    """Query request."""
    question: str = Field(..., description="Question to ask", min_length=1)
    top_k: int = Field(5, description="Number of documents to retrieve", ge=1, le=20)
    retrieval_mode: Literal["hybrid", "vector", "bm25"] = Field(
        "hybrid",
        description="Retrieval mode: hybrid, vector-only, or bm25-only"
    )
    use_llm: bool = Field(True, description="Whether to generate an answer using LLM")
    filter: Optional[Dict[str, Any]] = Field(None, description="Metadata filter for retrieval")


class RetrievedDocument(BaseModel):
    """A retrieved document chunk."""
    doc_id: str
    content: str
    metadata: Dict[str, Any]
    vector_score: float
    bm25_score: float
    combined_score: float
    retrieval_sources: List[str]


class QueryResponse(BaseModel):
    """Query response with retrieved documents and optional LLM answer."""
    question: str
    answer: Optional[str] = None
    retrieved_documents: List[RetrievedDocument]
    retrieval_mode: str
    llm_used: bool
    llm_model: Optional[str] = None


class SearchRequest(BaseModel):
    """Simple search request (no LLM)."""
    query: str = Field(..., description="Search query")
    top_k: int = Field(10, description="Number of results", ge=1, le=50)
    retrieval_mode: Literal["hybrid", "vector", "bm25"] = Field("hybrid")


class SearchResponse(BaseModel):
    """Search response."""
    query: str
    results: List[RetrievedDocument]
    total_results: int


# Endpoints

@router.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest) -> QueryResponse:
    """
    Ask a question and get an answer based on your data lake.
    
    This endpoint:
    1. Retrieves relevant documents using hybrid search
    2. Optionally generates an answer using Ollama LLM
    """
    logger.info(f"Query: {request.question[:50]}...")
    
    # Retrieve relevant documents
    if request.retrieval_mode == "hybrid":
        results = hybrid_retriever.retrieve(
            query=request.question,
            top_k=request.top_k,
            vector_filter=request.filter,
        )
    elif request.retrieval_mode == "vector":
        results = hybrid_retriever.retrieve_vector_only(
            query=request.question,
            top_k=request.top_k,
            filter=request.filter,
        )
    else:  # bm25
        results = hybrid_retriever.retrieve_bm25_only(
            query=request.question,
            top_k=request.top_k,
        )
    
    # Convert to response format
    retrieved_docs = [
        RetrievedDocument(
            doc_id=r.doc_id,
            content=r.content,
            metadata=r.metadata,
            vector_score=r.vector_score,
            bm25_score=r.bm25_score,
            combined_score=r.combined_score,
            retrieval_sources=r.retrieval_sources,
        )
        for r in results
    ]
    
    answer = None
    llm_model = None
    
    # Generate answer using LLM if requested
    if request.use_llm and results:
        try:
            llm = get_llm()
            llm_model = settings.ollama_model
            
            # Build context from retrieved documents
            context_parts = []
            for i, doc in enumerate(results, 1):
                source = doc.metadata.get("source", "Unknown")
                context_parts.append(f"[Document {i}] (Source: {source})\n{doc.content}")
            
            context = "\n\n---\n\n".join(context_parts)
            
            # Build prompt
            prompt = f"""You are a helpful assistant that answers questions based on the provided context.
Use only the information from the context to answer the question.
If the context doesn't contain enough information to answer, say so clearly.

Context:
{context}

Question: {request.question}

Answer:"""
            
            answer = llm.invoke(prompt)
            
        except Exception as e:
            logger.error(f"LLM error: {e}")
            answer = f"[LLM Error: {str(e)}. Please ensure Ollama is running with model '{settings.ollama_model}']"
    
    return QueryResponse(
        question=request.question,
        answer=answer,
        retrieved_documents=retrieved_docs,
        retrieval_mode=request.retrieval_mode,
        llm_used=request.use_llm and results is not None,
        llm_model=llm_model,
    )


@router.post("/search", response_model=SearchResponse)
async def search_documents(request: SearchRequest) -> SearchResponse:
    """
    Search for documents without LLM answer generation.
    
    Faster than /ask when you just want to find relevant documents.
    """
    logger.info(f"Search: {request.query[:50]}...")
    
    # Retrieve documents
    if request.retrieval_mode == "hybrid":
        results = hybrid_retriever.retrieve(
            query=request.query,
            top_k=request.top_k,
        )
    elif request.retrieval_mode == "vector":
        results = hybrid_retriever.retrieve_vector_only(
            query=request.query,
            top_k=request.top_k,
        )
    else:
        results = hybrid_retriever.retrieve_bm25_only(
            query=request.query,
            top_k=request.top_k,
        )
    
    retrieved_docs = [
        RetrievedDocument(
            doc_id=r.doc_id,
            content=r.content,
            metadata=r.metadata,
            vector_score=r.vector_score,
            bm25_score=r.bm25_score,
            combined_score=r.combined_score,
            retrieval_sources=r.retrieval_sources,
        )
        for r in results
    ]
    
    return SearchResponse(
        query=request.query,
        results=retrieved_docs,
        total_results=len(retrieved_docs),
    )


@router.get("/document/{doc_id}")
async def get_document(doc_id: str):
    """
    Get a specific document by ID.
    """
    doc = vector_store.get_document(doc_id)
    
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
    
    return doc


@router.get("/similar/{doc_id}")
async def get_similar_documents(doc_id: str, top_k: int = 5):
    """
    Find documents similar to a given document.
    """
    # Get the document first
    doc = vector_store.get_document(doc_id)
    
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
    
    # Search for similar documents using the content
    results = hybrid_retriever.retrieve_vector_only(
        query=doc["content"],
        top_k=top_k + 1,  # +1 because the document itself will be returned
    )
    
    # Filter out the original document
    similar = [r for r in results if r.doc_id != doc_id][:top_k]
    
    return {
        "doc_id": doc_id,
        "similar_documents": [
            {
                "doc_id": r.doc_id,
                "content": r.content[:500] + "..." if len(r.content) > 500 else r.content,
                "metadata": r.metadata,
                "similarity_score": r.vector_score,
            }
            for r in similar
        ],
    }

