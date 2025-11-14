

import os
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains import RetrievalQA


def build_vectorstore(speech_path: str, persist_dir: str = "chroma_db"):
    # 1. Load text file
    loader = TextLoader(speech_path, encoding="utf-8")
    docs = loader.load()
    print(f"[+] Loaded {len(docs)} document(s) from {speech_path}")

    # 2. Split text into chunks
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=500,
        chunk_overlap=50
    )
    docs_split = splitter.split_documents(docs)
    print(f"[+] Split into {len(docs_split)} chunks")

    # 3. Create embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    print("[+] Created embedding model:", embeddings)

    # 4. Create/restore Chroma vectorstore
    db = Chroma.from_documents(documents=docs_split, embedding=embeddings, persist_directory=persist_dir)
    db.persist()
    print(f"[+] Persisted Chroma DB at {persist_dir}")

    return db

def load_llm():
    # Create Ollama LLM wrapper
    # Assumes you have run `ollama pull mistral` and Ollama daemon is running locally.
    llm = Ollama(model="mistral", temperature=0)
    return llm

def interactive_qa(db, llm):
    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 3})
    # Create a RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=False)

    print("\nAmbedkarGPT (based only on speech.txt). Ask anything about the text. Type 'exit' to quit.\n")
    while True:
        question = input("Q: ").strip()
        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue
        resp = qa_chain.run(question)
        print("\nA:", resp, "\n")

def main():
    speech_txt = "speech.txt"
    if not os.path.exists(speech_txt):
        print(f"[!] Could not find {speech_txt}. Please create it in the same folder.")
        return

    # Directory to persist Chroma DB
    chroma_dir = "chroma_db"

    # If chroma DB exists, reuse; else build
    if os.path.exists(chroma_dir) and os.listdir(chroma_dir):
        print("[+] Found existing Chroma DB, loading...")
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        db = Chroma(persist_directory=chroma_dir, embedding_function=embeddings)
    else:
        db = build_vectorstore(speech_txt, persist_dir=chroma_dir)

    # Load LLM
    llm = load_llm()

    # Interactive loop
    interactive_qa(db, llm)

if __name__ == "__main__":
    main()
