#!/usr/bin/env python3
"""
Test script for the enhanced per-figure processing workflow.

Run this from the rag/ directory:
cd ml/rag && python test_figure_processing.py
"""

import os
from processors.document_processor import DocumentProcessor
from processors.multimodal_processor import MultimodalProcessor

def test_document_processor():
    """Test the document processor's figure extraction."""
    print("=== Testing Document Processor Figure Extraction ===")
    
    # Initialize document processor
    doc_processor = DocumentProcessor(knowledge_dir="knowledge")
    
    # Look for PDF files in knowledge directory
    knowledge_dir = "knowledge"
    if not os.path.exists(knowledge_dir):
        print(f"Knowledge directory '{knowledge_dir}' not found. Please create it and add some PDF files.")
        return
    
    pdf_files = [f for f in os.listdir(knowledge_dir) 
                if f.lower().endswith('.pdf') and os.path.isfile(os.path.join(knowledge_dir, f))]
    
    if not pdf_files:
        print(f"No PDF files found in '{knowledge_dir}'. Please add some PDF files to test.")
        return
    
    print(f"Found {len(pdf_files)} PDF files: {pdf_files}")
    
    # Test figure extraction on first PDF
    test_pdf = pdf_files[0]
    pdf_path = os.path.join(knowledge_dir, test_pdf)
    
    print(f"\nTesting figure extraction on: {test_pdf}")
    figures = doc_processor.extract_figures_from_pdf(pdf_path)
    
    print(f"Extracted {len(figures)} figures:")
    for i, fig in enumerate(figures):
        print(f"  {i+1}. {fig['filename']} (Type: {fig['element_type']}, Page: {fig['page_number']})")
        print(f"      Path: {fig['path']}")
        print(f"      Processing: {fig['processing_method']}")
        if fig.get('text_content'):
            print(f"      Text: {fig['text_content'][:100]}...")
        print()

def test_multimodal_processor():
    """Test the multimodal processor's enhanced figure processing."""
    print("=== Testing Multimodal Processor Figure Processing ===")
    
    # Initialize multimodal processor
    multi_processor = MultimodalProcessor(
        knowledge_dir="knowledge", 
        vector_store_dir="test_multimodal_vector_store"
    )
    
    # Test processing documents
    print("\nProcessing multimodal documents...")
    try:
        documents = multi_processor.load_multimodal_documents()
        
        print(f"\nProcessed {len(documents)} documents:")
        for i, doc in enumerate(documents):
            print(f"\n{i+1}. {doc.metadata.get('source_file', 'unknown')}")
            print(f"   Type: {doc.metadata.get('source_type', 'unknown')}")
            print(f"   Element Type: {doc.metadata.get('element_type', 'N/A')}")
            print(f"   Page: {doc.metadata.get('page_number', 'N/A')}")
            print(f"   Processing: {doc.metadata.get('processing_method', 'unknown')}")
            print(f"   Content preview: {doc.page_content[:200]}...")
            
    except Exception as e:
        print(f"Error during multimodal processing: {str(e)}")
        import traceback
        traceback.print_exc()

def check_directory_structure():
    """Check if the directory structure was created correctly."""
    print("=== Checking Directory Structure ===")
    
    knowledge_dir = "knowledge"
    if not os.path.exists(knowledge_dir):
        print(f"Knowledge directory '{knowledge_dir}' not found.")
        return
    
    expected_dirs = [
        os.path.join(knowledge_dir, "extracted_images"),
        os.path.join(knowledge_dir, "extracted_images", "figures"),
        os.path.join(knowledge_dir, "extracted_images", "pages")
    ]
    
    for dir_path in expected_dirs:
        if os.path.exists(dir_path):
            files = os.listdir(dir_path)
            print(f"✓ {dir_path} exists with {len(files)} files")
            if files:
                print(f"   Sample files: {files[:3]}")
        else:
            print(f"✗ {dir_path} does not exist")

if __name__ == "__main__":
    print("Enhanced Per-Figure Processing Test\n")
    
    # Check directory structure
    check_directory_structure()
    print()
    
    # Test document processor
    test_document_processor()
    print()
    
    # Test multimodal processor
    test_multimodal_processor()
    print()
    
    # Final directory check
    check_directory_structure()
    
    print("\n=== Test Complete ===")
    print("Check the 'knowledge/extracted_images/figures/' directory for individual extracted figures.")
    print("Check the 'knowledge/extracted_images/pages/' directory for full page backups.")