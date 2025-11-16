from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
import os


def build_vector_db():
    print("📥 Loading speech.txt ...")
    loader = TextLoader(
        r"C:\Users\Balaji31\OneDrive\Documents\Surendraa documents\AssignQ&A\speech.txt"
    )
    documents = loader.load()

    print("✂️ Splitting text ...")
    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    print("CHUNKS CREATED:", len(chunks))

    print("🧠 Creating embeddings ...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("📦 Saving to ChromaDB ...")
    vectordb = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        persist_directory="db"
    )
    vectordb.persist()

    print("✅ Vector DB created!")
    return vectordb


def load_vector_db():
    print("📂 Loading existing ChromaDB ...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return Chroma(
        persist_directory="db",
        embedding_function=embeddings
    )


def start_qa(vectordb):
    print("🤖 Loading Mistral (Ollama) ...")
    llm = Ollama(model="phi3")


    # retriever
    retriever = vectordb.as_retriever(search_kwargs={"k": 2})

    print("\n💬 AmbedkarGPT Ready! Type 'exit' to quit.\n")

    while True:
        question = input("You: ")

        if question.lower().strip() == "exit":
            break

        # FIXED: use .invoke() instead of get_relevant_documents()
        docs = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in docs])

        prompt = f"""
Use ONLY the context below to answer the question.

Context:
{context}

Question:
{question}

Answer:
"""

        response = llm.invoke(prompt)

        print("\n🟦 Answer:")
        print(response)

        print("\n📌 Context Used:\n")
        for i, doc in enumerate(docs):
            print(f"[{i+1}] {doc.page_content[:300]}...\n")

        print("\n" + "-" * 50 + "\n")


if __name__ == "__main__":
    if not os.path.exists("db"):
        vectordb = build_vector_db()
    else:
        vectordb = load_vector_db()

    start_qa(vectordb)
