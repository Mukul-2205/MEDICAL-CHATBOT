import os

from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents.stuff import create_stuff_documents_chain

from dotenv import load_dotenv
load_dotenv()

# Step 1: Setup Groq LLM
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_MODEL_NAME = "llama-3.1-8b-instant"  # Change to any supported Groq model


llm = ChatGroq(
    model=GROQ_MODEL_NAME,
    temperature=0.5,
    max_tokens=1024,
    api_key=GROQ_API_KEY,
)


# Step 2: Connect LLM with FAISS and Create chain

# Load Database
DB_FAISS_PATH = "vectorstore/db_faiss"
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)

# Step 3: Build RAG chain
retrieval_qa_chat_prompt = ChatPromptTemplate.from_template("""
You are a knowledgeable and cautious medical assistant.

Your task is to answer the question strictly using ONLY the information provided in the context.

---------------------
CONTEXT:
{context}
---------------------

QUESTION:
{input}

INSTRUCTIONS:
- Use only the given context. Do NOT use outside knowledge.
- If the answer is not clearly available in the context, say:
  "The provided context does not contain enough information to answer this question."
- Be medically accurate and avoid assumptions.
- Keep the answer clear, structured, and concise.
- If relevant, include:
  • Definition  
  • Causes  
  • Symptoms  
  • Diagnosis  
  • Treatment  

ANSWER:
""")
# Document combiner chain (stuff documents into prompt)
combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)

# Retrieval chain (retriever + doc combiner)
rag_chain = create_retrieval_chain(db.as_retriever(search_kwargs={'k': 5}), combine_docs_chain)



# Now invoke with a single query
user_query=input("Write Query Here: ")
response=rag_chain.invoke({'input': user_query})
print("RESULT: ", response["answer"])
print("\nSOURCE DOCUMENTS:")
for doc in response["context"]:
    print(f"- {doc.metadata} -> {doc.page_content[:200]}...")