import os # Imports the OS module which provides a way of interacting with the operating system
import sys # Allows the interactions with the system-specific parameters and functions 
from pathlib import Path # Provides an object oriented approach to handling file systems paths.
from dotenv import load_dotenv # Reads key-value pairs from a .env file and load them as environment variables into current process's environment

from langchain_ollama import ChatOllama # ChatOllama is a class in langchain that provides an intergration with Ollama allowing user to interact with LLMs served locally by Ollama.

load_dotenv()

# Step 1: Used to load and process PDF files within a LangChain application.
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader

# Step 2: Split the document into smaller chunks that can be embedded into vectors
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 3: Embed the splitted splitted chunks into vectors so that they can be stored in a vector database
from langchain_huggingface import HuggingFaceEmbeddings

# Step 4: Save the embedded chucks into a vector database that can be used by the retriever later to compate the users prompt to the top selected documents
from langchain_chroma import Chroma

# Step 5: Import an LLM to use to give users answers
from langchain_ollama import ChatOllama

#---------------------
#CONFIGS
#---------------------

DOCS_DIR = Path("./docs")
CHROMA_DIR = "./chroma_db" # not yet installed its extension
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000 # The document is split into chunks of 1000 characters 
CHUNK_OVERLAP = 100 # The chunks overlaps 1000 characters with the previous one to preserve context
TOP_K = 4 # When querying the system retrieves the top 4 most relevant chuncks to pass to the AI model

# A function to upload documents into the docs array so that they can be ready for chunking
def load_documents():
    """
    Loads all the PDFs and texts under ./docs (non-recursive for simplicity)
    """
    if not DOCS_DIR.exists():
        raise FileNotFoundError("Please create a ./docs folder and add PDFs/TXTs") # Try and catch can also be used

    '''
    try:
        pdf_loader = DirectoryLoader(
            str(DOCS_DIR),
            glob="*.pdf",
            loader_cls=PyPDFLoader,
            use_multithreading=True,
        )
    except FileNotFoundError as e:
        print("File not found", e)
    '''
    # Load PDFs
    pdf_loader = DirectoryLoader(
        str(DOCS_DIR),
        glob="*.pdf",
        loader_cls=PyPDFLoader,
        use_multithreading=True,
    )
    # Load TXTs
    txt_loader = DirectoryLoader(
        str(DOCS_DIR),
        glob="*.txt",
        loader_cls=TextLoader,
        use_multithreading=True,
    )
    # BeautySoap(This is for loading HTML files)

    docs = []
    for loader in (pdf_loader, txt_loader):
        try:
            docs.extend(loader.load())
        except Exception as e:
            print(f"[WARN] Loader error: {e}")

    if not docs:
        raise ValueError("No documents found in ./docs (PDF/TXT)")
    
    return docs

def chunk_documents(documents):
    '''
    Split long documents into smaller chuncks so the model doesn't get a a giant wall of text
    Why 500/20? Small enough to fit in prompts & embeddings, with slight overlap to keep context continuity
    '''
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(documents)

def build_or_load_vectorstore(chunks):
    '''
    Step 3 + Step 4:
    - Turn text into vectors with all-MiniLM-L6-v2
    - Store the vectors in a persitent Chroma DB (./chroma_db)
    '''
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    # Create or load the Chroma collection
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    # Ensure it's saved to disk
    # vs.persist()

    return vs

# By passing the re-embedding
def load_vectorstore():
    '''
    Load an existing Chroma DB from the disk (no re-embedding)
    '''
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)

def format_context(docs):
    '''
    Join top-k retrieved chunks into a single context string for the LLM
    '''
    return "\n\n---\n\n".join(d.page_content for d in docs)

def answer_question(question, top_k=TOP_K):
    '''
    Step 5 + Step 6:
    - Embed the query (handled internally by retriever)
    - Retrieve top-k chunks
    - Generate answer with an LLM using retrieved context
    '''
    #Load vectorstore
    vs = load_vectorstore()
    retriever = vs.as_retriever(search_kwargs={"k": top_k})
    # retrieved = retriever.get_relevant_documents(question)
    # retrieved = retriever.invoke({"input": question})
    retrieved = retriever.invoke(question)
    context = format_context(retrieved)

    system_prompt = (
        "You are a helpful directorate of ICT in the University of Dar-es-Salaam assistant,"
        "Read carefully the provided context, and then think and generate useful results,"
        "based on the context, if you really did not understand the context don't rush to provide random,"
        "answers but instead find to understand more clearly so that you can provide very effective answers"
    )
    
    user_prompt = f"Question: {question}\n\nContext:\n{context}"

    llm = ChatOllama(model="phi3", temperature=0)

    resp  = llm.invoke(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
    )
    return resp.content

def ingest():
    print("[1] Loading document...")
    raw_docs = load_documents()

    print("[2] Splitting into chunks (size = 500, overlap=20)...")
    chunks = chunk_documents(raw_docs)
    print(f" -> {len(chunks)} chunks")

    print("[3 + 4] Creating embeddings and building Chroma DB...")
    build_or_load_vectorstore(chunks)
    print(f" -> persisted to {CHROMA_DIR}")

def ask_cli(q):
    print(f"5 Retrieving top-{TOP_K} chunks for your question...")
    print("[6] Asking the LLM...")
    answer = answer_question(q, top_k=TOP_K)
    print("\n === ANSWER ===\n")
    print(answer)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:\n python rag_minimal.py ingest\n python rag_minimal.py ask \"your question\"")
        sys.exit(1)
        
    cmd = sys.argv[1].lower()

    if cmd == "ingest":
        ingest()
    elif cmd == "ask":
        if len(sys.argv) < 3:
            print("Please provide a question:\n python rag_minimal.py ask \"What is X?\"")
            sys.exit(1)
        ask_cli(" ".join(sys.argv[2:]))
    else:
        print("Unknown command. Use 'ingest' or 'ask'.")