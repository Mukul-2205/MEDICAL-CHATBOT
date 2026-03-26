"""
MedBotAI - Standalone Medical RAG Test Script
"""

import os
import sys
from typing import Dict, Any

from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents.stuff import create_stuff_documents_chain

from dotenv import load_dotenv
load_dotenv()

DB_FAISS_PATH = "vectorstore/db_faiss"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL_NAME = "llama-3.1-8b-instant"

def initialize_components():
    """Initialize all components"""
    print("🔧 Initializing MedBotAI...")
    
    print("  - Loading vector store...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    if not os.path.exists(DB_FAISS_PATH):
        print(f"❌ Vector store not found at {DB_FAISS_PATH}")
        print("Please run llm_memory.py first.")
        sys.exit(1)
    
    vectorstore = FAISS.load_local(
        DB_FAISS_PATH, 
        embedding_model, 
        allow_dangerous_deserialization=True
    )
    print("  ✅ Vector store loaded")
    
    print("  - Initializing LLM...")
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
    if not GROQ_API_KEY:
        print("❌ GROQ_API_KEY not found")
        sys.exit(1)
    
    llm = ChatGroq(
        model=GROQ_MODEL_NAME,
        temperature=0.3,
        max_tokens=2048,
        api_key=GROQ_API_KEY,
    )
    print("  ✅ LLM initialized")
    
    return vectorstore, llm

def create_rag_chain(vectorstore, llm):
    """Create RAG chain"""
    print("  - Creating RAG chain...")
    
    prompt = ChatPromptTemplate.from_template("""
You are MedBotAI, a medical assistant.

**IMPORTANT:** I am an AI assistant for informational purposes only.

---------------------
MEDICAL CONTEXT:
{context}
---------------------

PATIENT QUERY:
{input}

INSTRUCTIONS:
- Use ONLY the provided medical context
- If not in context, say: "I don't have enough information. Please consult a healthcare professional."
- Include medical disclaimers
- Be clear and structured

ANSWER:
""")
    
    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(
        vectorstore.as_retriever(search_kwargs={'k': 5}), 
        combine_docs_chain
    )
    
    print("  ✅ RAG chain created")
    return rag_chain

def main():
    """Main execution"""
    print("\n" + "="*60)
    print("🏥 MedBotAI - Medical Assistant Test Console")
    print("="*60 + "\n")
    print("⚠️  DISCLAIMER: For informational purposes only.")
    print("    Always consult healthcare professionals.\n")
    
    vectorstore, llm = initialize_components()
    rag_chain = create_rag_chain(vectorstore, llm)
    
    print("\n✅ Ready! Type 'exit' to quit.\n")
    print("-"*60)
    
    while True:
        try:
            query = input("\n💬 Your medical question: ").strip()
            
            if query.lower() in ['exit', 'quit', 'bye']:
                print("\n👋 Stay healthy!")
                break
            
            if not query:
                continue
            
            print("\n🏥 Analyzing...")
            response = rag_chain.invoke({'input': query})
            
            print("\n" + "="*60)
            print("📝 ANSWER:")
            print("="*60)
            print(response.get("answer", "No answer"))
            print("\n" + "-"*60)
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")

if __name__ == "__main__":
    main()