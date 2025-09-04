"""
RAG (Retrieval-Augmented Generation) module for document processing and question answering.
"""

__version__ = "1.0.0"

# Main RAG classes
from .core.rag_service import RAGService
from .core.rag_chain import RAGChain
from .core.multimodal_rag_chain import MultimodalRAGChain
from .processors.document_processor import DocumentProcessor
from .processors.multimodal_processor import MultimodalProcessor
from .config.settings import rag_settings

__all__ = [
    'RAGService',
    'RAGChain', 
    'MultimodalRAGChain',
    'DocumentProcessor',
    'MultimodalProcessor',
    'rag_settings'
]