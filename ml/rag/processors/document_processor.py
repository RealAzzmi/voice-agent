import os
from typing import List, Dict, Any, Optional
from unstructured.partition.auto import partition
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from langchain_chroma import Chroma
from langchain_core.documents import Document
import base64
from PIL import Image
from pdf2image import convert_from_path
import json

class SentenceTransformerEmbeddings:
    """Wrapper for SentenceTransformer to be compatible with LangChain."""
    
    def __init__(self, model_name: str, device: str = "xpu"):
        import torch
        
        # Check device availability and fallback
        if device == "xpu":
            if hasattr(torch, 'xpu') and torch.xpu.is_available():
                device = "xpu"
            else:
                print("Warning: XPU not available, falling back to CPU")
                device = "cpu"
        elif device == "cuda":
            if torch.cuda.is_available():
                device = "cuda"
            else:
                print("Warning: CUDA not available, falling back to CPU")
                device = "cpu"
        
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents."""
        return self.model.encode(texts).tolist()
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        return self.model.encode([text])[0].tolist()

class DocumentProcessor:
    def __init__(self, knowledge_dir: str = "knowledge", vector_store_dir: str = "vector_store"):
        self.knowledge_dir = knowledge_dir
        self.vector_store_dir = vector_store_dir
        self.embeddings = SentenceTransformerEmbeddings("LazarusNLP/all-indo-e5-small-v4", device='xpu')
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        # Create directory structure for extracted figures
        self.images_dir = os.path.join(self.knowledge_dir, "extracted_images")
        self.pages_dir = os.path.join(self.images_dir, "pages")
        self.figures_dir = os.path.join(self.images_dir, "figures")
        
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.pages_dir, exist_ok=True)
        os.makedirs(self.figures_dir, exist_ok=True)
    
    def extract_figures_from_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """Extract figure elements and their locations from PDF using unstructured."""
        try:
            # Use unstructured with figure extraction enabled
            elements = partition(
                filename=pdf_path,
                extract_image_block_types=["Image", "Table", "Picture"],
                extract_image_block_output_dir=self.figures_dir
            )
            
            figure_elements = []
            pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
            
            # Convert PDF to page images for cropping figures
            pdf_images = convert_from_path(pdf_path, dpi=200)
            
            figure_count = 0
            for element in elements:
                # Check if element is a figure/image/table with embedded image data
                if (hasattr(element, 'category') and 
                    element.category in ['Image', 'Picture', 'Table'] and
                    hasattr(element, 'metadata') and 
                    getattr(element.metadata, 'image_base64', None)):
                    
                    figure_count += 1
                    
                    # Decode base64 image
                    image_data = base64.b64decode(getattr(element.metadata, 'image_base64'))
                    
                    # Determine figure type for filename
                    figure_type = element.category.lower()
                    if figure_type == 'picture':
                        figure_type = 'image'
                    
                    # Save individual figure
                    figure_filename = f"{pdf_name}_{figure_type}_{figure_count}.png"
                    figure_path = os.path.join(self.figures_dir, figure_filename)
                    
                    # Save the extracted figure
                    with open(figure_path, 'wb') as f:
                        f.write(image_data)
                    
                    # Store figure metadata
                    figure_info = {
                        'path': figure_path,
                        'filename': figure_filename,
                        'source_pdf': pdf_name,
                        'page_number': getattr(element.metadata, 'page_number', 1),
                        'element_type': element.category,
                        'text_content': getattr(element, 'text', ''),
                        'coordinates': getattr(element.metadata, 'coordinates', {}),
                        'processing_method': 'unstructured_extraction'
                    }
                    
                    figure_elements.append(figure_info)
            
            # Save full pages as backup (existing functionality)
            for i, page_image in enumerate(pdf_images):
                page_path = os.path.join(self.pages_dir, f"{pdf_name}_page_{i+1}.png")
                page_image.save(page_path, 'PNG')
            
            print(f"Extracted {len(figure_elements)} figures from {pdf_name}")
            return figure_elements
            
        except Exception as e:
            print(f"Error extracting figures from PDF {pdf_path}: {str(e)}")
            # Fallback: extract full pages only
            try:
                pdf_images = convert_from_path(pdf_path, dpi=200)
                pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
                
                fallback_figures = []
                for i, page_image in enumerate(pdf_images):
                    page_path = os.path.join(self.pages_dir, f"{pdf_name}_page_{i+1}.png")
                    page_image.save(page_path, 'PNG')
                    
                    fallback_figures.append({
                        'path': page_path,
                        'filename': f"{pdf_name}_page_{i+1}.png",
                        'source_pdf': pdf_name,
                        'page_number': i + 1,
                        'element_type': 'FullPage',
                        'text_content': '',
                        'coordinates': {},
                        'processing_method': 'fallback_full_page'
                    })
                
                print(f"Fallback: extracted {len(fallback_figures)} full pages from {pdf_name}")
                return fallback_figures
                
            except Exception as fallback_error:
                print(f"Fallback extraction also failed: {str(fallback_error)}")
                return []

    def load_documents(self) -> List[Document]:
        """Load and process documents using unstructured for text and tables."""
        documents = []
        
        # Supported file extensions for text/table extraction
        supported_extensions = ['.pdf', '.docx', '.doc', '.txt', '.html', '.htm', '.rtf', '.odt']
        
        # Find all supported files
        files_to_process = []
        for file in os.listdir(self.knowledge_dir):
            if os.path.isfile(os.path.join(self.knowledge_dir, file)):
                file_ext = os.path.splitext(file.lower())[1]
                if file_ext in supported_extensions:
                    files_to_process.append(file)
        
        print(f"Found {len(files_to_process)} text documents to process...")
        
        for file in files_to_process:
            file_path = os.path.join(self.knowledge_dir, file)
            print(f"Processing {file}...")
            
            try:
                # Use unstructured to partition the document
                elements = partition(filename=file_path)
                
                # Filter for text and table elements
                text_elements = []
                for element in elements:
                    # Include text and table elements
                    if hasattr(element, 'category') and element.category in ['NarrativeText', 'Title', 'Table', 'Text', 'Header']:
                        text_elements.append(element)
                
                # Group elements by page if possible
                page_content = ""
                current_page = 1
                
                for element in text_elements:
                    # Add element text to page content
                    if hasattr(element, 'text') and element.text.strip():
                        page_content += element.text.strip() + "\n\n"
                    
                    # Check if we should create a new page document
                    # For now, we'll create one document per file, but we could split by page if metadata exists
                
                if page_content.strip():
                    doc = Document(
                        page_content=page_content.strip(),
                        metadata={
                            'source_file': file,
                            'source_type': 'text_document',
                            'processing_method': 'unstructured'
                        }
                    )
                    documents.append(doc)
                
            except Exception as e:
                print(f"Error processing {file}: {str(e)}")
                continue
        
        print(f"Loaded {len(documents)} text documents total")
        return documents
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        print("Splitting documents into chunks...")
        split_docs = self.text_splitter.split_documents(documents)
        print(f"Created {len(split_docs)} chunks")
        return split_docs
    
    def create_vector_store(self, documents: List[Document]) -> Chroma:
        print("Creating vector store...")
        vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.vector_store_dir
        )
        print("Vector store created and persisted")
        return vector_store
    
    def load_existing_vector_store(self) -> Chroma:
        print("Loading existing vector store...")
        vector_store = Chroma(
            persist_directory=self.vector_store_dir,
            embedding_function=self.embeddings
        )
        return vector_store
    
    def process_documents(self) -> Chroma:
        if os.path.exists(self.vector_store_dir):
            return self.load_existing_vector_store()
        
        documents = self.load_documents()
        split_docs = self.split_documents(documents)
        vector_store = self.create_vector_store(split_docs)
        return vector_store