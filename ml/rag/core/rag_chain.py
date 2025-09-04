from langchain_ollama import OllamaLLM
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma
from typing import Dict, Any

class RAGChain:
    def __init__(self, vector_store: Chroma, model_name: str = "gemma3:4b"):
        self.vector_store = vector_store
        self.llm = OllamaLLM(
            model=model_name,
            temperature=0.1,
        )
        self.retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        self.qa_chain = self._create_qa_chain()
    
    def _create_qa_chain(self) -> RetrievalQA:
        template = """You are an AI assistant that helps answer questions using available knowledge resources. 
        Use the following pieces of context to answer the question at the end. If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.

        Context:
        {context}

        Question: {question}

        Answer:"""
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True
        )
        
        return qa_chain
    
    def ask(self, question: str) -> Dict[str, Any]:
        try:
            result = self.qa_chain({"query": question})
            
            sources = []
            for doc in result.get("source_documents", []):
                source_info = {
                    "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "source_file": doc.metadata.get("source_file", "Unknown"),
                    "page": doc.metadata.get("page", "Unknown")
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
        try:
            collection = self.vector_store._collection
            count = collection.count()
            return {
                "total_chunks": count,
                "embedding_model": "all-MiniLM-L6-v2",
                "llm_model": self.llm.model,
                "retrieval_k": self.retriever.search_kwargs.get("k", 4)
            }
        except Exception as e:
            return {
                "error": f"Could not retrieve info: {str(e)}"
            }