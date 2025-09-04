from langchain_ollama import OllamaLLM
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma
from langchain_core.documents import Document
from typing import Dict, Any, List, Optional
import base64
from io import BytesIO
from PIL import Image

class MultimodalRAGChain:
    def __init__(self, vector_store: Chroma, text_vector_store: Optional[Chroma] = None, model_name: str = "gemma3:4b"):
        self.vector_store = vector_store
        self.text_vector_store = text_vector_store  # Optional separate text-only vector store
        self.llm = OllamaLLM(
            model=model_name,
            temperature=0.1,
        )
        self.retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        ) if vector_store else None
        
        # If we have both multimodal and text vector stores, create separate retrievers
        self.text_retriever = text_vector_store.as_retriever(
            search_type="similarity", 
            search_kwargs={"k": 2}
        ) if text_vector_store else None
        
        self.qa_chain = self._create_qa_chain()
    
    def _create_qa_chain(self) -> RetrievalQA:
        """Create QA chain with multimodal context awareness."""
        template = """You are an AI assistant that helps answer questions using available knowledge resources.
        You have access to both textual information and visual content (charts, diagrams, images with extracted text).
        
        Use the following pieces of context to answer the question at the end. The context may include:
        - Regular text from documents
        - Text extracted from images and charts using vision processing
        - Descriptions of visual content like diagrams and charts
        
        When referencing visual content, be specific about what type of visual element you're referring to (e.g., "According to the diagram..." or "The chart shows...").
        
        If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.

        Context:
        {context}

        Question: {question}

        Answer:"""
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        if self.retriever:
            qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.retriever,
                chain_type_kwargs={"prompt": prompt},
                return_source_documents=True
            )
        else:
            # Fallback if no retriever available
            qa_chain = None
            
        return qa_chain
    
    def _combine_retrievers(self, question: str, k: int = 6) -> List[Document]:
        """Combine results from both multimodal and text retrievers if available."""
        all_docs = []
        
        # Get multimodal documents
        if self.retriever:
            multimodal_docs = self.retriever.get_relevant_documents(question)
            all_docs.extend(multimodal_docs[:k//2] if self.text_retriever else multimodal_docs[:k])
        
        # Get text-only documents
        if self.text_retriever:
            text_docs = self.text_retriever.get_relevant_documents(question)
            all_docs.extend(text_docs[:k//2])
        
        return all_docs[:k]
    
    def ask_with_image_context(self, question: str, uploaded_image_doc: Optional[Document] = None) -> Dict[str, Any]:
        """Ask question with optional image context from user upload."""
        try:
            if not self.qa_chain:
                return {
                    "answer": "No retriever available. Please ensure documents are processed first.",
                    "sources": [],
                    "success": False
                }
            
            # If user uploaded an image, include it in the context
            if uploaded_image_doc:
                # Get regular retrieval results
                if self.text_retriever:
                    docs = self._combine_retrievers(question, k=5)  # Leave room for uploaded image
                else:
                    docs = self.retriever.get_relevant_documents(question)[:5]
                
                # Add the uploaded image document
                docs.append(uploaded_image_doc)
                
                # Create custom context
                context = "\n\n".join([doc.page_content for doc in docs])
                
                # Use LLM directly with custom context
                prompt_text = f"""You are an AI assistant that helps answer questions using available knowledge resources.
                You have access to both textual information and visual content (charts, diagrams, images with extracted text).
                
                The user has uploaded an image and asked a question. Use both the uploaded image content and the knowledge base to answer.
                
                Context from knowledge base:
                {context}
                
                Question: {question}
                
                Answer:"""
                
                response = self.llm(prompt_text)
                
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
                    "answer": response,
                    "sources": sources,
                    "success": True,
                    "has_uploaded_image": True
                }
            else:
                # Regular QA without uploaded image
                return self.ask(question)
                
        except Exception as e:
            return {
                "answer": f"Sorry, I encountered an error: {str(e)}",
                "sources": [],
                "success": False
            }
    
    def ask(self, question: str) -> Dict[str, Any]:
        """Standard ask method for text-only queries."""
        try:
            if not self.qa_chain:
                return {
                    "answer": "No retriever available. Please ensure documents are processed first.",
                    "sources": [],
                    "success": False
                }
            
            # Use combined retrieval if both retrievers are available
            if self.text_retriever:
                docs = self._combine_retrievers(question)
                context = "\n\n".join([doc.page_content for doc in docs])
                
                prompt_text = f"""You are an AI assistant that helps answer questions using available knowledge resources.
                You have access to both textual information and visual content (charts, diagrams, images with extracted text).
                
                Context:
                {context}
                
                Question: {question}
                
                Answer:"""
                
                response = self.llm(prompt_text)
                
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
                    "answer": response,
                    "sources": sources,
                    "success": True
                }
            else:
                # Use standard QA chain
                result = self.qa_chain({"query": question})
                
                sources = []
                for doc in result.get("source_documents", []):
                    source_info = {
                        "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                        "source_file": doc.metadata.get("source_file", "Unknown"),
                        "page": doc.metadata.get("page", "Unknown"),
                        "source_type": doc.metadata.get("source_type", "text")
                    }
                    sources.append(source_info)
                
                return {
                    "answer": result["result"],
                    "sources": sources,
                    "success": True
                }
        
        except Exception as e:
            return {
                "answer": f"Sorry, I encountered an error: {str(e)}",
                "sources": [],
                "success": False
            }
    
    def get_retriever_info(self) -> Dict[str, Any]:
        """Get information about the retrievers."""
        try:
            info = {}
            
            if self.vector_store:
                collection = self.vector_store._collection
                multimodal_count = collection.count()
                info["multimodal_chunks"] = multimodal_count
            
            if self.text_vector_store:
                text_collection = self.text_vector_store._collection
                text_count = text_collection.count()
                info["text_chunks"] = text_count
                info["total_chunks"] = info.get("multimodal_chunks", 0) + text_count
            else:
                info["total_chunks"] = info.get("multimodal_chunks", 0)
            
            info.update({
                "embedding_model": "all-MiniLM-L6-v2",
                "llm_model": self.llm.model,
                "retrieval_k": 4,
                "supports_multimodal": True,
                "supports_image_upload": True
            })
            
            return info
        except Exception as e:
            return {
                "error": f"Could not retrieve info: {str(e)}"
            }