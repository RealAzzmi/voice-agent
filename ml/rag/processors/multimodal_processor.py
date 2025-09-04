import os
import io
import base64
import requests
import json
import torch
from typing import List, Union, Dict, Any
from PIL import Image
from pdf2image import convert_from_path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from transformers import AutoModel, AutoProcessor, AutoTokenizer, AutoImageProcessor
from .document_processor import DocumentProcessor

class JinaEmbeddingsV4:
    """Custom embedding class for Jina Embeddings v4 multimodal embeddings."""
    
    def __init__(self, model_name: str = "jinaai/jina-embeddings-v4", device: str = "xpu"):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.processor = None
        self._load_model()
    
    def _convert_tensor_to_list(self, embeddings):
        """Universal tensor to list converter for any device (CPU, CUDA, XPU)"""
        # Handle single tensor
        if hasattr(embeddings, 'cpu'):
            return embeddings.cpu().tolist()
        elif hasattr(embeddings, 'tolist'):
            return embeddings.tolist()
        elif isinstance(embeddings, list):
            # Check if it's a list of tensors
            if embeddings and hasattr(embeddings[0], 'cpu'):
                return [tensor.cpu().tolist() for tensor in embeddings]
            elif embeddings and hasattr(embeddings[0], 'tolist'):
                return [tensor.tolist() for tensor in embeddings]
            else:
                return embeddings
        else:
            return list(embeddings)
    
    def _load_model(self):
        """Load the Jina Embeddings v4 model and processor."""
        try:
            # Check device availability and fallback
            if self.device == "xpu":
                if hasattr(torch, 'xpu') and torch.xpu.is_available():
                    device = "xpu"
                else:
                    print("Warning: XPU not available for Jina v4, falling back to CPU")
                    device = "cpu"
            elif self.device == "cuda":
                if torch.cuda.is_available():
                    device = "cuda"
                else:
                    print("Warning: CUDA not available for Jina v4, falling back to CPU")
                    device = "cpu"
            else:
                device = self.device
            
            self.device = device
            
            self.model = AutoModel.from_pretrained(
                self.model_name, 
                torch_dtype=torch.bfloat16,
                trust_remote_code=True
            ).to(self.device)
            
            # Load processor with explicit video processor config to avoid warning
            self.processor = AutoProcessor.from_pretrained(
                self.model_name, 
                trust_remote_code=True,
                use_fast=True  # Use fast processor to avoid deprecation warning
            )
            
            print(f"Jina Embeddings v4 model loaded on {self.device}")
        except Exception as e:
            print(f"Error loading Jina Embeddings v4 model: {str(e)}")
            raise
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed text documents using Jina Embeddings v4."""
        try:
            # Use the model's built-in encode_text method
            embeddings = self.model.encode_text(
                texts=texts,
                task="text-matching",
                prompt_name="passage"
            )
            # Use universal tensor converter
            return self._convert_tensor_to_list(embeddings)
        except Exception as e:
            print(f"Error embedding texts: {str(e)}")
            return [[0.0] * 2048 for _ in texts]  # Return zero vectors as fallback
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query text."""
        try:
            # Use the model's built-in encode_text method
            embeddings = self.model.encode_text(
                texts=[text],
                task="text-matching",
                prompt_name="query"
            )
            # Use universal tensor converter for the first embedding
            return self._convert_tensor_to_list(embeddings[0])
        except Exception as e:
            print(f"Error embedding query: {str(e)}")
            return [0.0] * 2048  # Return zero vector as fallback
    
    def embed_image(self, image_path: str) -> List[float]:
        """Embed an image using Jina Embeddings v4."""
        try:
            # Use the model's built-in encode_image method
            embeddings = self.model.encode_image(
                images=[image_path],
                task="retrieval"
            )
            # Use universal tensor converter for the first embedding
            return self._convert_tensor_to_list(embeddings[0])
        except Exception as e:
            print(f"Error embedding image {image_path}: {str(e)}")
            return [0.0] * 2048  # Return zero vector as fallback

class MultimodalProcessor:
    def __init__(self, knowledge_dir: str = "knowledge", vector_store_dir: str = "multimodal_vector_store", model_name: str = "gemma3:4b"):
        self.knowledge_dir = knowledge_dir
        self.vector_store_dir = vector_store_dir
        self.embeddings = JinaEmbeddingsV4(device="xpu")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        self.llm = OllamaLLM(
            model=model_name,
            temperature=0.1
        )
        # Initialize document processor for figure extraction
        self.document_processor = DocumentProcessor(knowledge_dir=knowledge_dir)
    
    def sanitize_metadata_for_chroma(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Convert complex metadata to Chroma-compatible format."""
        sanitized = {}
        for key, value in metadata.items():
            if value is None:
                sanitized[key] = None
            elif isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            elif isinstance(value, dict):
                # Convert dict to JSON string
                sanitized[key] = json.dumps(value)
            elif isinstance(value, list):
                # Convert list to JSON string
                sanitized[key] = json.dumps(value)
            else:
                # Convert other types to string
                sanitized[key] = str(value)
        return sanitized
        
    def encode_image_to_base64(self, image_path: str) -> str:
        """Convert image to base64 string for LLM processing."""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            print(f"Error encoding image {image_path}: {str(e)}")
            return ""
    
    def describe_image_with_llm(self, image_path: str, figure_info: Dict[str, Any] = None) -> str:
        """Use LLM vision capabilities to describe and extract text from image."""
        try:
            image_base64 = self.encode_image_to_base64(image_path)
            if not image_base64:
                return f"Could not process image: {os.path.basename(image_path)}"
            
            # Create context-aware prompt based on figure type
            if figure_info:
                element_type = figure_info.get('element_type', 'Image')
                page_num = figure_info.get('page_number', 'unknown')
                source_pdf = figure_info.get('source_pdf', 'unknown')
                
                if element_type == 'Table':
                    specific_prompt = f"""You are analyzing a TABLE extracted from page {page_num} of {source_pdf}. Focus on:

1. Table structure: headers, rows, columns
2. Data content: exact numbers, text, values
3. Table title or caption if visible
4. Relationships between data points
5. Any calculations or trends visible

Extract all table content accurately:"""
                elif element_type == 'Image' or element_type == 'Picture':
                    specific_prompt = f"""You are analyzing an IMAGE/FIGURE extracted from page {page_num} of {source_pdf}. Focus on:

1. Type of figure: chart, graph, diagram, photo, illustration
2. Any text, labels, or captions visible
3. Data visualization elements (axes, legends, scales)
4. Technical concepts or processes shown
5. Key visual information that would be searchable

Describe this specific figure comprehensively:"""
                else:
                    specific_prompt = f"""You are analyzing a {element_type} extracted from page {page_num} of {source_pdf}. Focus on:

1. Exact content type and purpose
2. All visible text and labels
3. Technical information or data
4. Structure and organization
5. Key details for knowledge retrieval

Provide detailed analysis:"""
            else:
                # Fallback to general prompt for standalone images
                specific_prompt = """You are analyzing an image for a knowledge base. Please provide a comprehensive description that includes:

1. What type of content this is (diagram, screenshot, chart, code, text document, etc.)
2. Any text visible in the image (transcribe it exactly)
3. Technical concepts, processes, or information shown
4. Any relationships, flows, or structures depicted
5. Key details that would be useful for understanding the content

Provide a detailed but concise description:"""
            
            payload = {
                "model": self.llm.model,
                "prompt": specific_prompt,
                "images": [image_base64],
                "stream": False
            }
            
            response = requests.post("http://localhost:11434/api/generate", 
                                   json=payload, 
                                   timeout=300)
            
            if response.status_code == 200:
                result = response.json()
                return result.get('response', '').strip()
            else:
                print(f"Ollama API error: {response.status_code}")
                return f"Figure: {os.path.basename(image_path)} - API error {response.status_code}"
            
        except Exception as e:
            print(f"Error describing image with LLM {image_path}: {str(e)}")
            return f"Figure: {os.path.basename(image_path)} - Error processing with vision model"
    
    def extract_images_from_pdf(self, pdf_path: str) -> List[str]:
        """Extract images from PDF pages."""
        try:
            # Convert PDF pages to images
            images = convert_from_path(pdf_path, dpi=200)
            image_paths = []
            
            pdf_name = os.path.splitext(os.path.basename(pdf_path))[0]
            images_dir = os.path.join(self.knowledge_dir, "extracted_images")
            os.makedirs(images_dir, exist_ok=True)
            
            for i, image in enumerate(images):
                image_path = os.path.join(images_dir, f"{pdf_name}_page_{i+1}.png")
                image.save(image_path, 'PNG')
                image_paths.append(image_path)
                
            return image_paths
        except Exception as e:
            print(f"Error extracting images from PDF {pdf_path}: {str(e)}")
            return []
    
    def process_figure_with_metadata(self, figure_info: Dict[str, Any]) -> Document:
        """Process a single figure with its metadata using LLM vision capabilities."""
        try:
            image_path = figure_info['path']
            
            # Use LLM vision to describe and extract content from figure with context
            content = self.describe_image_with_llm(image_path, figure_info)
            
            # Create enhanced metadata
            metadata = {
                'source_file': figure_info['filename'],
                'source_pdf': figure_info['source_pdf'],
                'source_type': 'extracted_figure',
                'element_type': figure_info['element_type'],
                'page_number': figure_info['page_number'],
                'file_path': image_path,
                'processing_method': figure_info['processing_method'],
                'coordinates': figure_info.get('coordinates', {}),
                'figure_text_content': figure_info.get('text_content', '')
            }
            
            # Sanitize metadata for Chroma compatibility
            metadata = self.sanitize_metadata_for_chroma(metadata)
            
            # Include any text content from unstructured if available
            if figure_info.get('text_content'):
                content = f"Figure Text: {figure_info['text_content']}\n\nVision Analysis: {content}"
            
            return Document(page_content=content, metadata=metadata)
        except Exception as e:
            print(f"Error processing figure {figure_info.get('filename', 'unknown')}: {str(e)}")
            return None

    def process_image_file(self, image_path: str) -> Document:
        """Process a single image file into a Document using LLM vision capabilities."""
        try:
            # Use LLM vision to describe and extract content from image
            content = self.describe_image_with_llm(image_path)
            
            # Create metadata
            metadata = {
                'source_file': os.path.basename(image_path),
                'source_type': 'image',
                'file_path': image_path,
                'processing_method': 'llm_vision'
            }
            
            # Sanitize metadata for Chroma compatibility
            metadata = self.sanitize_metadata_for_chroma(metadata)
            
            return Document(page_content=content, metadata=metadata)
        except Exception as e:
            print(f"Error processing image {image_path}: {str(e)}")
            return None
    
    def process_pdf_with_figures(self, pdf_path: str) -> List[Document]:
        """Process PDF and extract individual figures using unstructured."""
        documents = []
        
        try:
            # Use document processor to extract figures with metadata
            figure_infos = self.document_processor.extract_figures_from_pdf(pdf_path)
            
            print(f"Processing {len(figure_infos)} figures from {os.path.basename(pdf_path)}...")
            
            for figure_info in figure_infos:
                doc = self.process_figure_with_metadata(figure_info)
                if doc:
                    documents.append(doc)
            
        except Exception as e:
            print(f"Error processing PDF figures from {pdf_path}: {str(e)}")
        
        return documents
    
    def process_pdf_with_images(self, pdf_path: str) -> List[Document]:
        """Legacy method - now delegates to figure-based processing."""
        return self.process_pdf_with_figures(pdf_path)
    
    def load_multimodal_documents(self) -> List[Document]:
        """Load and process images and PDFs for multimodal vector store."""
        documents = []
        
        # First, process PDF files to extract images
        pdf_files = []
        for file in os.listdir(self.knowledge_dir):
            file_path = os.path.join(self.knowledge_dir, file)
            if os.path.isfile(file_path):
                _, ext = os.path.splitext(file.lower())
                if ext == '.pdf':
                    pdf_files.append(file)
        
        # Extract figures from PDFs using new per-figure processing
        for pdf_file in pdf_files:
            pdf_path = os.path.join(self.knowledge_dir, pdf_file)
            print(f"Processing PDF for figures: {pdf_file}")
            pdf_documents = self.process_pdf_with_figures(pdf_path)
            documents.extend(pdf_documents)
        
        # Process standalone image files
        image_extensions = ['.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.webp']
        
        # Get all image files
        image_files = []
        for file in os.listdir(self.knowledge_dir):
            file_path = os.path.join(self.knowledge_dir, file)
            if os.path.isfile(file_path):
                _, ext = os.path.splitext(file.lower())
                if ext in image_extensions:
                    image_files.append(file)
        
        # Check for additional extracted figures that might not have been processed yet
        figures_dir = os.path.join(self.knowledge_dir, "extracted_images", "figures")
        if os.path.exists(figures_dir):
            for file in os.listdir(figures_dir):
                file_path = os.path.join(figures_dir, file)
                if os.path.isfile(file_path):
                    _, ext = os.path.splitext(file.lower())
                    if ext in image_extensions:
                        image_files.append(os.path.join("extracted_images", "figures", file))
        
        # Also check for legacy extracted images (pages) for backwards compatibility
        pages_dir = os.path.join(self.knowledge_dir, "extracted_images", "pages")
        if os.path.exists(pages_dir):
            for file in os.listdir(pages_dir):
                file_path = os.path.join(pages_dir, file)
                if os.path.isfile(file_path):
                    _, ext = os.path.splitext(file.lower())
                    if ext in image_extensions:
                        image_files.append(os.path.join("extracted_images", "pages", file))
        
        print(f"Found {len(pdf_files)} PDF files and {len(image_files)} standalone image files to process...")
        
        for image_file in image_files:
            if image_file.startswith("extracted_images"):
                image_path = os.path.join(self.knowledge_dir, image_file)
            else:
                image_path = os.path.join(self.knowledge_dir, image_file)
            
            print(f"Processing standalone image: {image_file}")
            doc = self.process_image_file(image_path)
            if doc:
                # Update metadata to indicate this is a standalone image vs extracted figure
                doc.metadata['processing_method'] = 'standalone_image'
                # Re-sanitize metadata after update
                doc.metadata = self.sanitize_metadata_for_chroma(doc.metadata)
                documents.append(doc)
        
        print(f"Processed {len(documents)} total multimodal documents (PDF pages + standalone images)")
        return documents
    
    def process_uploaded_image(self, image_data, filename: str) -> Document:
        """Process an uploaded image from web interface."""
        try:
            # Handle different input types
            if hasattr(image_data, 'read'):
                # File-like object
                image = Image.open(image_data)
            elif isinstance(image_data, bytes):
                # Bytes data
                from io import BytesIO
                image = Image.open(BytesIO(image_data))
            else:
                # Assume it's already a PIL Image
                image = image_data
            
            # Save temporarily for processing
            temp_path = f"temp_{filename}"
            image.save(temp_path)
            
            # Process the image
            doc = self.process_image_file(temp_path)
            
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            if doc:
                doc.metadata.update({
                    'source_file': filename,
                    'source_type': 'uploaded_image'
                })
            
            return doc
        except Exception as e:
            print(f"Error processing uploaded image: {str(e)}")
            return None
    
    def create_multimodal_vector_store(self, documents: List[Document]) -> Chroma:
        """Create vector store from multimodal documents."""
        if not documents:
            print("No documents to process")
            return None
        
        print("Splitting documents into chunks...")
        split_docs = self.text_splitter.split_documents(documents)
        print(f"Created {len(split_docs)} chunks from multimodal content")
        
        print("Creating multimodal vector store...")
        vector_store = Chroma.from_documents(
            documents=split_docs,
            embedding=self.embeddings,
            persist_directory=self.vector_store_dir
        )
        print("Multimodal vector store created and persisted")
        return vector_store
    
    def load_existing_vector_store(self) -> Chroma:
        """Load existing multimodal vector store."""
        print("Loading existing multimodal vector store...")
        vector_store = Chroma(
            persist_directory=self.vector_store_dir,
            embedding_function=self.embeddings
        )
        return vector_store
    
    def process_documents(self) -> Chroma:
        """Main method to process all documents and return vector store."""
        if os.path.exists(self.vector_store_dir):
            return self.load_existing_vector_store()
        
        documents = self.load_multimodal_documents()
        if not documents:
            print("No multimodal documents found to process")
            return None
            
        vector_store = self.create_multimodal_vector_store(documents)
        return vector_store