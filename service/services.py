import os
from typing import Dict, Any
from langchain.vectorstores import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableParallel
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv


load_dotenv()  # Load environment variables from .env file


async def add_document(pdf_document):
    """Add a PDF document to the system, create embeddings for it, and store the embeddings in a vector database."""
    try:
        # Step 1: Save the uploaded PDF document
        file_path = os.path.join("data", pdf_document.filename)
        os.makedirs("data", exist_ok=True)
        
        with open(file_path, "wb") as f:
            contents = await pdf_document.read()
            f.write(contents)

        
        documents = TextLoader(file_path).load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        texts = text_splitter.split_documents(documents)
        
        for idx, text in enumerate(texts):
            text.metadata["id"] = idx

        embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

        vector_store = Chroma(
            collection_name="rag_and_all",
            embedding_function=embeddings,
            persist_directory="./chroma_langchain_db",
        )

        vector_store.add_documents(documents=documents, ids=[text.metadata["id"] for text in texts])

    except Exception as e:
                return {"error": str(e)}

async def query_documents(query: str):
    """Query the vector database with the provided query and return relevant documents."""
    
    try:
        vector_store = Chroma(
            collection_name="rag_and_all",
            embedding_function=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"),
            persist_directory="./chroma_langchain_db",
        )

        docs = vector_store.similarity_search(query, k=4)

        return {"results": [doc.page_content for doc in docs]}

    except Exception as e:
        return {
            "error": str(e),
            "context": None,
            "response": None
        }
    

async def generate_final_response(query: str, context: Dict[str, Any]):
    """Generate a final response using the LLM based on the query and context. Make a simple chat template and pass the query and context to it."""
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

        message = f"Answer user query based on the following context.\n\nUser-provided keywords: {query}\n\nText and / or tables:\n{context['texts']}"

        return llm.invoke(message=message)
    except Exception as e:
        return {"error": str(e)}
