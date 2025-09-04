from langchain_ollama import OllamaLLM
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma
from langchain_core.documents import Document
try:
    from ..processors.document_processor import SentenceTransformerEmbeddings
except ImportError:
    from processors.document_processor import SentenceTransformerEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import Dict, Any, List, Optional, Union
import asyncio
import logging
import os

logger = logging.getLogger(__name__)

class RAGService:
    """RAG (Retrieval-Augmented Generation) service for knowledge-based question answering."""
    
    def __init__(self, 
                 vector_store_dir: str = "vector_store",
                 multimodal_vector_store_dir: str = "multimodal_vector_store",
                 model_name: str = "gemma3:4b"):
        
        self.vector_store_dir = vector_store_dir
        self.multimodal_vector_store_dir = multimodal_vector_store_dir
        self.model_name = model_name
        
        # Initialize components with new embedding models
        try:
            from ..config.settings import rag_settings
        except ImportError:
            from config.settings import rag_settings
        self.text_embeddings = SentenceTransformerEmbeddings(
            model_name=rag_settings.rag.text_embedding_model,
            device=rag_settings.rag.embedding_device
        )
        
        # Import Jina embeddings for multimodal - conditional based on settings
        if rag_settings.rag.enable_multimodal:
            try:
                from ..processors.multimodal_processor import JinaEmbeddingsV4
            except ImportError:
                from processors.multimodal_processor import JinaEmbeddingsV4
            self.multimodal_embeddings = JinaEmbeddingsV4(
                model_name=rag_settings.rag.multimodal_embedding_model,
                device=rag_settings.rag.embedding_device
            )
        else:
            self.multimodal_embeddings = None
        
        self.llm = OllamaLLM(model=model_name, temperature=0.1)
        
        # Vector stores and retrievers
        self.text_vector_store = None
        self.multimodal_vector_store = None
        self.text_retriever = None
        self.multimodal_retriever = None
        
        self._is_loaded = False
    
    def load_vector_stores(self) -> None:
        """Load existing vector stores."""
        try:
            logger.info("Loading vector stores...")
            
            # Load text vector store if available
            if os.path.exists(self.vector_store_dir):
                logger.info(f"Loading text vector store from {self.vector_store_dir}")
                self.text_vector_store = Chroma(
                    persist_directory=self.vector_store_dir,
                    embedding_function=self.text_embeddings
                )
                self.text_retriever = self.text_vector_store.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 4}
                )
                logger.info("Text vector store loaded successfully")
            
            # Load multimodal vector store if available and enabled
            try:
                from ..config.settings import rag_settings
            except ImportError:
                from config.settings import rag_settings
                
            if rag_settings.rag.enable_multimodal and os.path.exists(self.multimodal_vector_store_dir):
                logger.info(f"Loading multimodal vector store from {self.multimodal_vector_store_dir}")
                self.multimodal_vector_store = Chroma(
                    persist_directory=self.multimodal_vector_store_dir,
                    embedding_function=self.multimodal_embeddings
                )
                self.multimodal_retriever = self.multimodal_vector_store.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 4}
                )
                logger.info("Multimodal vector store loaded successfully")
            else:
                logger.info("Multimodal functionality disabled or vector store not found")
            
            if not self.text_vector_store and not self.multimodal_vector_store:
                logger.warning("No vector stores found. RAG functionality will be limited.")
            
            self._is_loaded = True
            logger.info("RAG service loaded successfully!")
            
        except Exception as e:
            logger.error(f"Error loading vector stores: {str(e)}")
            raise
    
    @property
    def is_loaded(self) -> bool:
        """Check if the service is loaded."""
        return self._is_loaded
    
    def _combine_retrievers(self, question: str, k: int = 6) -> List[Document]:
        """Combine results from both text and multimodal retrievers."""
        all_docs = []
        
        try:
            # Get documents from multimodal store (prioritized for visual content)
            if self.multimodal_retriever:
                multimodal_docs = self.multimodal_retriever.invoke(question)
                # Take half of k from multimodal if we have text retriever too
                limit = k // 2 if self.text_retriever else k
                all_docs.extend(multimodal_docs[:limit])
            
            # Get documents from text store
            if self.text_retriever:
                text_docs = self.text_retriever.invoke(question)
                # Take remaining slots for text docs
                limit = k - len(all_docs)
                all_docs.extend(text_docs[:limit])
            
            return all_docs[:k]
            
        except Exception as e:
            logger.error(f"Error combining retrievers: {str(e)}")
            return []
    
    def query(self, question: str, context_docs: Optional[List[Document]] = None) -> Dict[str, Any]:
        """
        Query the RAG system for an answer.
        
        Args:
            question: Question to ask
            context_docs: Optional additional context documents
            
        Returns:
            Dictionary with answer, sources, and success status
        """
        if not self.is_loaded:
            return {
                "answer": "Layanan RAG tidak dimuat. Silakan muat vector stores terlebih dahulu.",
                "sources": [],
                "success": False
            }
        
        try:
            # Get relevant documents
            if context_docs:
                # Use provided context documents
                docs = context_docs[:6]  # Limit to reasonable number
            else:
                # Retrieve from vector stores
                docs = self._combine_retrievers(question)
            
            if not docs:
                return {
                    "answer": "Saya tidak memiliki cukup informasi untuk menjawab pertanyaan tersebut.",
                    "sources": [],
                    "success": True
                }
            
            # Create context from documents
            context = "\n\n".join([doc.page_content for doc in docs])
            
            # Create prompt template
            prompt_template = """Anda adalah asisten AI yang membantu menjawab pertanyaan menggunakan konteks yang disediakan.
            Konteks mungkin mencakup teks dari dokumen dan deskripsi konten visual seperti bagan dan diagram.
            
            Gunakan konteks berikut untuk menjawab pertanyaan. Jika Anda tidak mengetahui jawaban berdasarkan konteks,
            katakan saja bahwa Anda tidak tahu. Jangan membuat jawaban.
            
            PENTING: Jawab SELALU dalam bahasa Indonesia. Jangan gunakan bahasa Inggris.
            
            Konteks:
            {context}
            
            Pertanyaan: {question}
            
            Jawaban:"""
            
            # Generate response
            prompt = prompt_template.format(context=context, question=question)
            response = self.llm.invoke(prompt)
            
            # Prepare sources information
            sources = []
            for doc in docs:
                source_info = {
                    "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "source_file": doc.metadata.get("source_file", "Unknown"),
                    "page": doc.metadata.get("page", "Unknown"),
                    "source_type": doc.metadata.get("source_type", "text")
                }
                sources.append(source_info)
            
            return {
                "answer": response.strip(),
                "sources": sources,
                "success": True
            }
            
        except Exception as e:
            logger.error(f"Error during RAG query: {str(e)}")
            return {
                "answer": f"Maaf, saya mengalami kesalahan: {str(e)}",
                "sources": [],
                "success": False
            }
    
    async def query_async(self, question: str, context_docs: Optional[List[Document]] = None) -> Dict[str, Any]:
        """Async version of query method."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.query, question, context_docs)
    
    def query_with_conversation_history(self, 
                                      question: str, 
                                      conversation_history: List[Dict[str, str]] = None,
                                      context_docs: Optional[List[Document]] = None) -> Dict[str, Any]:
        """
        Query with conversation history for context-aware responses.
        
        Args:
            question: Current question
            conversation_history: List of {"role": "user/assistant", "content": "text"} 
            context_docs: Optional additional context documents
            
        Returns:
            Dictionary with answer, sources, and success status
        """
        try:
            # Get relevant documents
            if context_docs:
                docs = context_docs[:6]
            else:
                docs = self._combine_retrievers(question)
            
            # Create context from documents
            document_context = "\n\n".join([doc.page_content for doc in docs]) if docs else ""
            
            # Build conversation context
            conversation_context = ""
            if conversation_history:
                recent_history = conversation_history[-6:]  # Last 6 exchanges
                for exchange in recent_history:
                    role = exchange.get("role", "").title()
                    content = exchange.get("content", "")
                    conversation_context += f"{role}: {content}\n"
            
            # Enhanced prompt with conversation context
            prompt_template = """You are an AI assistant that helps answer questions using provided context and conversation history.
            
            Document Context:
            {document_context}
            
            Recent Conversation:
            {conversation_context}
            
            Current Question: {question}
            
            Answer the current question using the document context and considering the conversation history. 
            If you don't know the answer based on the context, just say that you don't know.
            
            Answer:"""
            
            prompt = prompt_template.format(
                document_context=document_context,
                conversation_context=conversation_context,
                question=question
            )
            
            response = self.llm.invoke(prompt)
            
            # Prepare sources
            sources = []
            for doc in docs:
                source_info = {
                    "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "source_file": doc.metadata.get("source_file", "Unknown"),
                    "page": doc.metadata.get("page", "Unknown"),
                    "source_type": doc.metadata.get("source_type", "text")
                }
                sources.append(source_info)
            
            return {
                "answer": response.strip(),
                "sources": sources,
                "success": True,
                "has_conversation_context": bool(conversation_history)
            }
            
        except Exception as e:
            logger.error(f"Error during conversation-aware query: {str(e)}")
            return {
                "answer": f"Sorry, I encountered an error: {str(e)}",
                "sources": [],
                "success": False
            }
    
    def get_service_info(self) -> Dict[str, Any]:
        """Get information about the RAG service."""
        try:
            from ..config.settings import rag_settings
        except ImportError:
            from config.settings import rag_settings
        info = {
            "is_loaded": self.is_loaded,
            "model_name": self.model_name,
            "text_embedding_model": rag_settings.rag.text_embedding_model,
            "multimodal_embedding_model": rag_settings.rag.multimodal_embedding_model,
            "embedding_device": rag_settings.rag.embedding_device,
            "text_vector_store_path": self.vector_store_dir,
            "multimodal_vector_store_path": self.multimodal_vector_store_dir,
            "has_text_store": self.text_vector_store is not None,
            "has_multimodal_store": self.multimodal_vector_store is not None
        }
        
        try:
            # Get document counts
            if self.text_vector_store:
                text_collection = self.text_vector_store._collection
                info["text_document_count"] = text_collection.count()
            
            if self.multimodal_vector_store:
                multimodal_collection = self.multimodal_vector_store._collection
                info["multimodal_document_count"] = multimodal_collection.count()
            
            info["total_documents"] = info.get("text_document_count", 0) + info.get("multimodal_document_count", 0)
            
        except Exception as e:
            logger.warning(f"Could not get document counts: {str(e)}")
            info["error"] = str(e)
        
        return info