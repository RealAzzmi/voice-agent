#!/usr/bin/env python3
"""
Script to build vector stores for RAG service.
"""

import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from ..processors.document_processor import DocumentProcessor
from ..processors.multimodal_processor import MultimodalProcessor
from ..config.settings import rag_settings

def build_text_vector_store():
    """Build vector store from text documents."""
    print("Building text vector store...")
    
    try:
        processor = DocumentProcessor(
            knowledge_dir=rag_settings.rag.knowledge_dir,
            vector_store_dir=rag_settings.rag.vector_store_dir
        )
        
        # Process documents and create vector store
        vector_store = processor.process_documents()
        
        if vector_store:
            print("[SUCCESS] Text vector store built successfully!")
            return True
        else:
            print("[FAILED] Failed to build text vector store")
            return False
            
    except Exception as e:
        print(f"[ERROR] Error building text vector store: {str(e)}")
        return False

def build_multimodal_vector_store():
    """Build vector store from multimodal documents."""
    print("Building multimodal vector store...")
    
    try:
        processor = MultimodalProcessor(
            knowledge_dir=rag_settings.rag.knowledge_dir,
            vector_store_dir=rag_settings.rag.multimodal_vector_store_dir,
            model_name=rag_settings.rag.model_name
        )
        
        # Process documents and create vector store
        vector_store = processor.process_documents()
        
        if vector_store:
            print("[SUCCESS] Multimodal vector store built successfully!")
            return True
        else:
            print("[FAILED] Failed to build multimodal vector store")
            return False
            
    except Exception as e:
        print(f"[ERROR] Error building multimodal vector store: {str(e)}")
        return False

def main():
    """Main function to build all vector stores."""
    print("Starting RAG vector store building process...")
    
    # Setup logging
    rag_settings.setup_logging()
    
    # Validate configuration
    if not rag_settings.validate():
        print("[ERROR] Configuration validation failed. Please check your settings.")
        sys.exit(1)
    
    # Build both vector stores
    text_success = build_text_vector_store()
    multimodal_success = build_multimodal_vector_store()
    
    print("\n" + "="*50)
    print("VECTOR STORE BUILD RESULTS:")
    print(f"Text Vector Store: {'[SUCCESS]' if text_success else '[FAILED]'}")
    print(f"Multimodal Vector Store: {'[SUCCESS]' if multimodal_success else '[FAILED]'}")
    
    if text_success or multimodal_success:
        print("\nAt least one vector store was built successfully!")
        print("You can now use the RAG service for question answering.")
    else:
        print("\nAll vector store builds failed. Please check the error messages above.")
        sys.exit(1)

if __name__ == "__main__":
    main()