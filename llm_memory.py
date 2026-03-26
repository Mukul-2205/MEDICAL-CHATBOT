"""
MedBotAI - Medical Document Processing and Vector Store Creation
Run this file first to process medical documents
"""

import os
import logging
from typing import List
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
DATA_PATH = "data/"
VECTORSTORE_PATH = "vectorstore/db_faiss"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

def load_medical_documents(data_path: str) -> List:
    """Load medical documents from directory"""
    logger.info(f"Loading medical documents from {data_path}")
    
    documents = []
    
    # Load PDF files
    try:
        pdf_loader = DirectoryLoader(
            data_path,
            glob='*.pdf',
            loader_cls=PyPDFLoader,
            show_progress=True,
            use_multithreading=True
        )
        pdf_docs = pdf_loader.load()
        documents.extend(pdf_docs)
        logger.info(f"Loaded {len(pdf_docs)} PDF files")
    except Exception as e:
        logger.error(f"Error loading PDFs: {e}")
    
    # Load text files
    try:
        txt_loader = DirectoryLoader(
            data_path,
            glob='*.txt',
            loader_cls=TextLoader,
            show_progress=True,
            use_multithreading=True,
            loader_kwargs={'encoding': 'utf-8'}
        )
        txt_docs = txt_loader.load()
        documents.extend(txt_docs)
        logger.info(f"Loaded {len(txt_docs)} text files")
    except Exception as e:
        logger.error(f"Error loading text files: {e}")
    
    return documents

def create_chunks(documents: List) -> List:
    """Create text chunks from documents"""
    logger.info(f"Creating chunks with size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True
    )
    
    chunks = text_splitter.split_documents(documents)
    
    # Add metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata['chunk_index'] = i
        chunk.metadata['chunk_size'] = len(chunk.page_content)
    
    logger.info(f"Created {len(chunks)} chunks")
    return chunks

def get_embedding_model():
    """Get embedding model"""
    logger.info("Initializing embedding model")
    
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    return embedding_model

def create_vectorstore(chunks: List, embedding_model, save_path: str):
    """Create and save FAISS vector store"""
    logger.info("Creating FAISS vector store")
    
    try:
        vectorstore = FAISS.from_documents(chunks, embedding_model)
        
        # Create directory if needed
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Save vector store
        vectorstore.save_local(save_path)
        logger.info(f"Vector store saved to {save_path}")
        
        # Test the vector store
        test_query = "fever symptoms"
        test_results = vectorstore.similarity_search(test_query, k=3)
        logger.info(f"Test query '{test_query}' returned {len(test_results)} results")
        
        return vectorstore
        
    except Exception as e:
        logger.error(f"Error creating vector store: {e}")
        raise

def main():
    """Main execution"""
    logger.info("=" * 50)
    logger.info("MedBotAI Medical Document Processing")
    logger.info("=" * 50)
    
    # Check data directory
    if not os.path.exists(DATA_PATH):
        logger.warning(f"Data directory '{DATA_PATH}' does not exist")
        os.makedirs(DATA_PATH)
        logger.info(f"Created {DATA_PATH}. Please add medical PDF/TXT files.")
        return
    
    # Load documents
    documents = load_medical_documents(DATA_PATH)
    
    if not documents:
        logger.warning(f"No medical documents found in {DATA_PATH}")
        logger.info("Please add medical textbooks, research papers, or health information files.")
        return
    
    logger.info(f"Total documents loaded: {len(documents)}")
    
    # Create chunks
    text_chunks = create_chunks(documents)
    
    # Get embeddings
    embedding_model = get_embedding_model()
    
    # Create and save vector store
    vectorstore = create_vectorstore(text_chunks, embedding_model, VECTORSTORE_PATH)
    
    logger.info("=" * 50)
    logger.info("✅ Medical document processing completed!")
    logger.info(f"Vector store saved to: {VECTORSTORE_PATH}")
    logger.info("Run: streamlit run chatinterface.py")
    logger.info("=" * 50)

if __name__ == "__main__":
    main()