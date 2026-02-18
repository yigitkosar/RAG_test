from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from qdrant_client import QdrantClient, models

# ── Config ────────────────────────────────────────────────────────────────────
TEXT_PATH         = "astranova_expanded.txt"
QDRANT_URL        = "http://localhost:6333"
COLLECTION_NAME   = "astranova_rules_llm"
EMBEDDING_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_API_KEY      = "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"
GROQ_MODEL        = "llama-3.1-8b-instant"
CHUNK_SIZE        = 700
CHUNK_OVERLAP     = 100
SIMILARITY_CUTOFF = 0.35

QUERIES = [
    "What is the exact official start time for shifts?",
    "Tell me about the Blue Hour on Tuesdays.",
    "What is the dress code for software developers?",
    "How many days in advance must leave requests be submitted?",
    "Are pets allowed in the office?",
    "Can I bring my parrot to the office?",
    "What happens if I submit leave 44 days in advance?",
    "Do contractors need to wear the wristband?",
    "What color wristband do developers wear?",
    "What time does the Blue Hour begin and end?",
    "What is the Friday perk?",
    # Halüsinasyon testi:
    "What is the monthly salary for junior engineers?",
]

PROMPT = PromptTemplate.from_template("""You are a helpful assistant for Astranova Technology employees.
Answer the question using ONLY the information in the context below.
Be concise and direct. If the answer is not clearly stated in the context,
say "This information is not available in the document."

Context:
{context}

Question: {question}

Answer:""")

# ── Pipeline ──────────────────────────────────────────────────────────────────
def main():
    # 1. Metin
    print("[1/5] Metin yükleniyor...")
    try:
        loader = TextLoader(TEXT_PATH, encoding="utf-8")
        data = loader.load()
    except FileNotFoundError:
        print(f"[HATA] Dosya bulunamadı: {TEXT_PATH}")
        return

    # 2. Chunking
    print("[2/5] Chunking yapılıyor...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    docs = splitter.split_documents(data)
    print(f"      → {len(docs)} chunk oluşturuldu.")

    # 3. Embeddings
    print("[3/5] Embedding modeli yükleniyor...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # 4. Qdrant
    print("[4/5] Qdrant vektör deposu oluşturuluyor...")
    try:
        client = QdrantClient(url=QDRANT_URL)
        if client.collection_exists(COLLECTION_NAME):
            client.delete_collection(COLLECTION_NAME)
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE),
        )
        vectorstore = QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding=embeddings,
        )
        vectorstore.add_documents(docs)
    except Exception as e:
        print(f"[HATA] Qdrant bağlantısı başarısız: {e}")
        return

    # 5. Groq LLM
    print(f"[5/5] Groq LLM bağlanıyor ({GROQ_MODEL})...")
    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model=GROQ_MODEL,
        temperature=0,
    )
    rag_chain = PROMPT | llm | StrOutputParser()

    # ── Sorgular ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  ASTRANOVA RAG v2 — Retriever + GROQ/{GROQ_MODEL}")
    print("=" * 60)

    for query in QUERIES:
        print(f"\n{'─' * 60}")
        print(f"[SORU]  : {query}")

        results = vectorstore.similarity_search_with_score(query, k=2)

        if not results:
            print("[CEVAP] : Bu bilgi belgede yer almıyor.")
            continue

        top_doc, top_score = results[0]
        print(f"[SKOR]  : {top_score:.3f}  (eşik: {SIMILARITY_CUTOFF})")

        if top_score < SIMILARITY_CUTOFF:
            print("[CEVAP] : Bu bilgi belgede yer almıyor.")
            continue

        # Filter chunks above the cutoff and combine their content
        filtered_docs = [doc for doc, score in results if score >= SIMILARITY_CUTOFF]
        combined_context = "\n\n---\n\n".join(doc.page_content for doc in filtered_docs)
        print(f"[CHUNK] : {len(filtered_docs)}/{len(results)} chunk eşiği geçti.")

        answer = rag_chain.invoke({
            "context": combined_context,
            "question": query,
        })
        print(f"[CEVAP] : {answer.strip()}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()