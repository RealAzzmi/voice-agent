# RAG - Retrieval-Augmented Generation System

This module provides document processing and knowledge-based question answering capabilities with support for both text and multimodal content.

## Directory Structure

```
rag/
├── config/                 # Configuration and settings
├── core/                   # Main RAG services and chains
├── processors/             # Document processing pipeline
├── scripts/                # Utility scripts
├── knowledge/              # Source documents (PDFs, images)
├── vector_store/           # Text embeddings database
├── multimodal_vector_store/ # Multimodal embeddings database
└── .env                    # Environment variables
```

## Components

### Core Services (`core/`)
- **`rag_service.py`**: Main RAG service with async interface
- **`rag_chain.py`**: Standard LangChain RAG implementation
- **`multimodal_rag_chain.py`**: Enhanced multimodal support with image processing

### Document Processors (`processors/`)
- **`document_processor.py`**: Text document processing from PDFs
- **`multimodal_processor.py`**: Image and PDF processing with OCR using multimodal LLM

### Configuration (`config/`)
- **`settings.py`**: RAG-specific configuration management
- **`.env`**: Environment variables for RAG settings

## Quick Start

### Setup
1. **Configure environment:**
   ```bash
   cd rag
   cp .env.example .env
   # Edit .env with your settings
   ```

2. **Add documents:**
   ```bash
   # Add PDF files and images to knowledge/ directory
   cp your-documents.pdf knowledge/
   cp your-images.png knowledge/
   ```

3. **Build vector stores:**
   ```bash
   # Run as module from parent directory
   cd ../  # Go to ml/ directory
   python -m rag.scripts.build_vector_stores
   ```

### Usage
**Note: Run from the rag/ directory to load the correct .env file**
```bash
cd rag  # Important: must be in rag directory
python
```

```python
from core.rag_service import RAGService

# Initialize RAG service (loads rag/.env automatically)
rag = RAGService()
rag.load_vector_stores()

# Query the knowledge base
response = rag.query("What information do you have about...?")
print(response["answer"])
print(f"Sources: {len(response['sources'])}")
```

## Configuration

### Environment Variables (.env)
```bash
# LLM Model Settings
RAG_MODEL_NAME=gemma3:4b
RAG_TEMPERATURE=0.1

# Embedding Model Settings  
RAG_EMBEDDING_MODEL=all-MiniLM-L6-v2

# Vector Store Paths
RAG_VECTOR_STORE_DIR=vector_store
RAG_MULTIMODAL_VECTOR_STORE_DIR=multimodal_vector_store

# Knowledge Directory
RAG_KNOWLEDGE_DIR=knowledge

# Retrieval Settings
RAG_RETRIEVAL_K=4

# Logging Configuration
LOG_LEVEL=INFO
LOG_DIR=../logs
```

## Features

### Document Processing
- **PDF Processing**: Automatic text extraction from PDF documents
- **Image Processing**: OCR and content analysis using multimodal LLM
- **Automatic Chunking**: Intelligent text splitting for optimal retrieval
- **Metadata Preservation**: Source tracking and page references

### Vector Storage
- **Text Store**: Optimized for textual content retrieval
- **Multimodal Store**: Combined text and visual content embeddings
- **Chroma Integration**: Persistent vector database with similarity search
- **Embedding Models**: SentenceTransformer embeddings for semantic search

### Query Processing
- **Hybrid Retrieval**: Combines text and multimodal search results
- **Context Aware**: Maintains conversation history for follow-up questions
- **Source Attribution**: Provides references to original documents
- **Async Support**: Non-blocking query processing for real-time applications

## API Reference

### RAGService
```python
# Initialize with custom settings
rag = RAGService(
    vector_store_dir="custom_vector_store",
    multimodal_vector_store_dir="custom_multimodal_store",
    model_name="gemma3:12b",
    embedding_model="all-MiniLM-L6-v2"
)

# Load existing vector stores
rag.load_vector_stores()

# Query with simple text
response = rag.query("Your question here")

# Query with conversation history
response = rag.query_with_conversation_history(
    question="Follow-up question",
    conversation_history=[
        {"role": "user", "content": "Previous question"},
        {"role": "assistant", "content": "Previous answer"}
    ]
)

# Async query
response = await rag.query_async("Your question here")

# Get service information
info = rag.get_service_info()
```

### Document Processors
```python
# Text document processing
from rag.processors.document_processor import DocumentProcessor

processor = DocumentProcessor(
    knowledge_dir="knowledge",
    vector_store_dir="vector_store"
)
vector_store = processor.process_documents()

# Multimodal document processing
from rag.processors.multimodal_processor import MultimodalProcessor

processor = MultimodalProcessor(
    knowledge_dir="knowledge", 
    vector_store_dir="multimodal_vector_store",
    model_name="gemma3:4b"
)
vector_store = processor.process_documents()
```

## Scripts

### build_vector_stores.py
Comprehensive script to build both text and multimodal vector stores:
```bash
# Must be run as module from ml/ directory
cd ../  # Go to ml/ directory
python -m rag.scripts.build_vector_stores
```