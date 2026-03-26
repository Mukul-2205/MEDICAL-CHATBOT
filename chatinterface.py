"""
MedBotAI - Medical Assistant Chatbot
Simplified working version for PDF processing
"""

import os
import streamlit as st
from typing import List, Dict, Any
import re
from datetime import datetime
import tempfile

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.documents import Document

from dotenv import load_dotenv
load_dotenv()

# Try to import PDF libraries with fallbacks
try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False
    print("PyMuPDF not installed. Install with: pip install pymupdf")

try:
    import PyPDF2
    PYPDF2_AVAILABLE = True
except ImportError:
    PYPDF2_AVAILABLE = False
    print("PyPDF2 not installed. Install with: pip install PyPDF2")

# ========== CUSTOM CSS ==========
def apply_custom_css():
    """Apply custom CSS styling to the Streamlit app"""
    st.markdown("""
        <style>
        .main {
            padding: 0rem 1rem;
            background: transparent;
        }
        
        .stChatMessage {
            padding: 1rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            animation: fadeIn 0.5s ease-in;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .main-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 10px;
            margin-bottom: 2rem;
            color: white;
            text-align: center;
        }
        
        .main-header h1 {
            margin: 0;
            font-size: 2.5rem;
        }
        
        .main-header p {
            margin: 0.5rem 0 0;
            opacity: 0.9;
        }
        
        .css-1d391kg {
            background-color: #f8f9fa;
        }
        
        .stButton > button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 0.5rem 1rem;
            border-radius: 5px;
            transition: all 0.3s ease;
        }
        
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 8px rgba(0,0,0,0.2);
        }
        
        .stChatInput {
            position: sticky;
            bottom: 0;
            background-color: black;
            padding: 1rem;
            z-index: 100;
        }
        </style>
    """, unsafe_allow_html=True)

# ========== SIMPLE PDF PROCESSOR ==========
class SimplePDFProcessor:
    """Simple PDF processor that definitely works"""
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF using multiple methods"""
        
        # Method 1: Try PyMuPDF (best)
        if PYMUPDF_AVAILABLE:
            try:
                doc = fitz.open(pdf_path)
                text = ""
                for page_num in range(len(doc)):
                    page = doc[page_num]
                    text += f"\n--- Page {page_num + 1} ---\n"
                    text += page.get_text()
                doc.close()
                if text.strip():
                    return text
            except Exception as e:
                st.warning(f"PyMuPDF extraction failed: {str(e)}")
        
        # Method 2: Try PyPDF2
        if PYPDF2_AVAILABLE:
            try:
                with open(pdf_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    text = ""
                    for page_num, page in enumerate(pdf_reader.pages):
                        text += f"\n--- Page {page_num + 1} ---\n"
                        text += page.extract_text()
                    if text.strip():
                        return text
            except Exception as e:
                st.warning(f"PyPDF2 extraction failed: {str(e)}")
        
        return ""
    
    def process_uploaded_file(self, uploaded_file):
        """Process uploaded file"""
        try:
            # Create temporary file
            temp_dir = tempfile.mkdtemp()
            file_path = os.path.join(temp_dir, uploaded_file.name)
            
            # Save uploaded file
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            documents = []
            
            if uploaded_file.name.endswith('.pdf'):
                # Extract text from PDF
                text = self.extract_text_from_pdf(file_path)
                
                if text:
                    # Create document
                    doc = Document(
                        page_content=text,
                        metadata={
                            'source': uploaded_file.name,
                            'upload_date': datetime.now().isoformat(),
                            'type': 'medical_document'
                        }
                    )
                    documents.append(doc)
                    st.success(f"✅ Extracted text from PDF: {len(text)} characters")
                else:
                    st.error("Could not extract text from PDF")
                    return []
                    
            elif uploaded_file.name.endswith('.txt'):
                # Handle text file
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                doc = Document(
                    page_content=text,
                    metadata={
                        'source': uploaded_file.name,
                        'upload_date': datetime.now().isoformat(),
                        'type': 'medical_document'
                    }
                )
                documents.append(doc)
                st.success(f"✅ Loaded text file: {len(text)} characters")
            
            # Split into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50,
                separators=["\n\n", "\n", ". ", " ", ""]
            )
            chunks = text_splitter.split_documents(documents)
            
            # Clean up
            try:
                os.remove(file_path)
                os.rmdir(temp_dir)
            except:
                pass
            
            return chunks
            
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            import traceback
            st.error(traceback.format_exc())
            return []

# ========== MEDICAL ASSISTANT CLASS ==========
class MedicalAssistant:
    """Medical Assistant Chatbot"""
    
    def __init__(self):
        self.db_path = "vectorstore/db_faiss"
        self.embedding_model = None
        self.vectorstore = None
        self.uploaded_vectorstore = None
        self.llm = None
        self.rag_chain = None
        self.has_uploaded_docs = False
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
    def initialize_embeddings(self):
        """Initialize the embedding model"""
        try:
            self.embedding_model = HuggingFaceEmbeddings(
                model_name='sentence-transformers/all-MiniLM-L6-v2',
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            return True
        except Exception as e:
            st.error(f"Error initializing embeddings: {str(e)}")
            return False
    
    def load_vectorstore(self):
        """Load main FAISS vector store"""
        try:
            if not self.embedding_model:
                self.initialize_embeddings()
                
            if os.path.exists(self.db_path):
                self.vectorstore = FAISS.load_local(
                    self.db_path, 
                    self.embedding_model, 
                    allow_dangerous_deserialization=True
                )
                return True
            else:
                st.warning("Medical knowledge base not found.")
                return False
        except Exception as e:
            st.error(f"Error loading vector store: {str(e)}")
            return False
    
    def add_uploaded_documents(self, chunks: List):
        """Add uploaded medical documents to vector store"""
        try:
            if not self.embedding_model:
                self.initialize_embeddings()
            
            if not chunks:
                return False
            
            self.uploaded_vectorstore = FAISS.from_documents(chunks, self.embedding_model)
            self.has_uploaded_docs = True
            return True
        except Exception as e:
            st.error(f"Error adding documents: {str(e)}")
            return False
    
    def initialize_llm(self):
        """Initialize Groq LLM"""
        GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
        if not GROQ_API_KEY:
            st.error("GROQ_API_KEY not found")
            return False
        
        try:
            self.llm = ChatGroq(
                model="llama-3.1-8b-instant",
                temperature=0.3,
                max_tokens=2048,
                api_key=GROQ_API_KEY,
            )
            return True
        except Exception as e:
            st.error(f"Error initializing LLM: {str(e)}")
            return False
    
    def create_medical_prompt(self):
        """Create medical assistant prompt template"""
        return ChatPromptTemplate.from_template("""
You are MedBotAI, a knowledgeable and cautious medical assistant.

**IMPORTANT MEDICAL DISCLAIMER:** You are an AI assistant and not a replacement for professional medical advice. 
Always recommend consulting qualified healthcare professionals.

---------------------
MEDICAL CONTEXT:
{context}
---------------------

PATIENT QUERY:
{input}

INSTRUCTIONS:
- Use ONLY the medical information provided in the context
- If the answer is not in the context, say: "I don't have enough information to answer this. Please consult a healthcare professional."
- Be accurate and avoid assumptions
- Keep responses clear and concise

ANSWER:
""")
    
    def setup_rag_chain(self):
        """Setup the RAG chain"""
        if not self.llm:
            return False
        
        try:
            prompt = self.create_medical_prompt()
            combine_docs_chain = create_stuff_documents_chain(self.llm, prompt)
            
            if self.has_uploaded_docs and self.uploaded_vectorstore:
                retriever = self.uploaded_vectorstore.as_retriever(search_kwargs={'k': 8})
            elif self.vectorstore:
                retriever = self.vectorstore.as_retriever(search_kwargs={'k': 5})
            else:
                return False
            
            self.rag_chain = create_retrieval_chain(retriever, combine_docs_chain)
            return True
        except Exception as e:
            st.error(f"Error setting up RAG chain: {str(e)}")
            return False
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """Process user query"""
        try:
            if not self.rag_chain:
                return {
                    "answer": "⚠️ Medical knowledge base not loaded.",
                    "context": [],
                    "sources": []
                }
            
            response = self.rag_chain.invoke({'input': query})
            answer = response.get('answer', 'No answer generated')
            context = response.get('context', [])
            
            return {
                "answer": answer,
                "context": context[:3],
                "sources": [doc.metadata for doc in context[:3]] if context else []
            }
        except Exception as e:
            return {
                "answer": f"⚠️ Error: {str(e)}",
                "context": [],
                "sources": []
            }
    
    def clear_memory(self):
        """Clear conversation memory"""
        self.memory.clear()
    
    def clear_uploaded_docs(self):
        """Clear uploaded documents"""
        self.uploaded_vectorstore = None
        self.has_uploaded_docs = False

# ========== UTILITY FUNCTIONS ==========
def extract_symptoms(text: str) -> List[str]:
    """Extract potential symptoms from user query"""
    common_symptoms = [
        'fever', 'cough', 'headache', 'nausea', 'vomiting', 'fatigue',
        'pain', 'dizziness', 'rash', 'swelling', 'shortness of breath'
    ]
    found_symptoms = [s for s in common_symptoms if s in text.lower()]
    return found_symptoms

def display_sidebar():
    """Display sidebar content"""
    with st.sidebar:
        st.markdown("## 🏥 MedBotAI")
        st.markdown("---")
        
        st.markdown("### 📊 Quick Actions")
        
        query_templates = [
            "What are the symptoms of common cold?",
            "How to reduce fever at home?",
            "When should I seek emergency care?",
            "What are the side effects of antibiotics?",
            "How to manage headache naturally?",
            "What causes shortness of breath?"
        ]
        
        for template in query_templates:
            if st.button(template, key=template[:30], use_container_width=True):
                st.session_state.quick_query = template
                st.rerun()
        
        st.markdown("---")
        
        # Document upload section
        st.markdown("### 📄 Upload Medical Documents")
        st.info("Upload your medical reports (PDF or TXT)")
        
        uploaded_files = st.file_uploader(
            "Choose files",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key="file_uploader"
        )
        
        if uploaded_files:
            processor = SimplePDFProcessor()
            all_chunks = []
            
            with st.spinner("Processing documents..."):
                for file in uploaded_files:
                    chunks = processor.process_uploaded_file(file)
                    if chunks:
                        all_chunks.extend(chunks)
                        st.success(f"✅ Processed: {file.name}")
                    else:
                        st.error(f"❌ Failed to process: {file.name}")
                
                if all_chunks and 'assistant' in st.session_state:
                    if st.session_state.assistant.add_uploaded_documents(all_chunks):
                        st.success(f"✨ Added {len(all_chunks)} sections!")
                        st.session_state.uploaded_docs_count = len(uploaded_files)
                        st.session_state.assistant.setup_rag_chain()
        
        # Clear button
        if 'uploaded_docs_count' in st.session_state and st.session_state.uploaded_docs_count > 0:
            if st.button("🗑️ Clear Documents", use_container_width=True, key="clear_docs"):
                if 'assistant' in st.session_state:
                    st.session_state.assistant.clear_uploaded_docs()
                st.session_state.uploaded_docs_count = 0
                st.session_state.assistant.setup_rag_chain()
                st.success("Cleared!")
                st.rerun()
        
        st.markdown("---")
        
        # Settings
        if st.button("🗑️ Clear Conversation", use_container_width=True, key="clear_conv"):
            if 'assistant' in st.session_state:
                st.session_state.assistant.clear_memory()
            st.session_state.messages = []
            st.success("Conversation cleared!")
            st.rerun()
        
        st.markdown("---")
        
        st.info(
            "⚠️ **Medical Disclaimer**: For informational purposes only. "
            "Consult healthcare professionals for medical advice."
        )
        
        st.markdown("---")
        st.caption("Version 2.0 | Powered by Groq AI")

# ========== MAIN APPLICATION ==========
def main():
    """Main application entry point"""
    st.set_page_config(
        page_title="MedBotAI - Medical Assistant",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    apply_custom_css()
    display_sidebar()
    
    # Main header
    st.markdown("""
    <div class="main-header">
        <h1>🏥 MedBotAI Medical Assistant</h1>
        <p>Your AI-powered medical information assistant</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'assistant' not in st.session_state:
        with st.spinner("Initializing MedBotAI..."):
            st.session_state.assistant = MedicalAssistant()
            
            if st.session_state.assistant.initialize_embeddings():
                st.session_state.assistant.load_vectorstore()
                if st.session_state.assistant.initialize_llm():
                    if st.session_state.assistant.setup_rag_chain():
                        st.success("✅ MedBotAI is ready!")
                    else:
                        st.warning("⚠️ Knowledge base not loaded.")
                else:
                    st.error("Failed to initialize LLM")
    
    if 'uploaded_docs_count' not in st.session_state:
        st.session_state.uploaded_docs_count = 0
    
    if 'messages' not in st.session_state:
        st.session_state.messages = []
        
        welcome_msg = """Hello! I'm MedBotAI, your medical assistant. 🏥

I can help you with:
- 📋 Medical information and conditions
- 💊 Treatment options and medications
- 🩺 Symptom explanations
- 📄 Medical document analysis

**⚠️ Important:** I'm an AI assistant for informational purposes only.

**📄 To analyze your medical documents, upload them in the sidebar!**

How can I assist you today?"""
        st.session_state.messages.append({'role': 'assistant', 'content': welcome_msg})
    
    # Display uploaded docs status
    if st.session_state.uploaded_docs_count > 0:
        st.success(f"📄 **{st.session_state.uploaded_docs_count} document(s) uploaded**")
    
    # Chat container
    chat_container = st.container()
    
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message['role']):
                st.markdown(message['content'])
    
    # Handle quick query
    if 'quick_query' in st.session_state and st.session_state.quick_query:
        prompt = st.session_state.quick_query
        del st.session_state.quick_query
        if prompt:
            st.session_state.messages.append({'role': 'user', 'content': prompt})
            
            with st.chat_message('assistant'):
                with st.spinner("Analyzing..."):
                    response = st.session_state.assistant.process_query(prompt)
                    st.markdown(response["answer"])
                    st.session_state.messages.append({
                        'role': 'assistant', 
                        'content': response["answer"]
                    })
            st.rerun()
    
    # Chat input
    prompt = st.chat_input("Describe your medical question or symptoms...", key="chat_input_main")
    
    if prompt:
        st.session_state.messages.append({'role': 'user', 'content': prompt})
        
        with st.chat_message('assistant'):
            with st.spinner("Analyzing..."):
                response = st.session_state.assistant.process_query(prompt)
                st.markdown(response["answer"])
                st.session_state.messages.append({
                    'role': 'assistant', 
                    'content': response["answer"]
                })
        
        st.rerun()

if __name__ == "__main__":
    main()