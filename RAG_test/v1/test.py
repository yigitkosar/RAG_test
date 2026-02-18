from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models
from transformers import pipeline

# ── Config ────────────────────────────────────────────────────────────────────
PDF_PATH          = "ASTRANOVA TECHNOLOGY.pdf"
QDRANT_URL        = "http://localhost:6333"
COLLECTION_NAME   = "astranova_rules"
EMBEDDING_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
GENERATOR_MODEL   = "deepset/roberta-base-squad2"  # QA için özel eğitilmiş, hafif model
CHUNK_SIZE        = 500
CHUNK_OVERLAP     = 50
SIMILARITY_CUTOFF = 0.30  # bu skorun altı → "belgede yok"

QUERIES = [
    "What is the exact official start time for shifts?",
    "Tell me about the Blue Hour on Tuesdays.",
    "What is the dress code for software developers?",
    "How many days in advance must leave requests be submitted?",
    "Are pets allowed in the office?",
    # Halüsinasyon testi — belgede olmayan bilgi:
    "What is the monthly salary for junior engineers?",
]

# ── Pipeline ──────────────────────────────────────────────────────────────────
def main():
    # 1. PDF
    print("[1/5] PDF yükleniyor...")
    try:
        loader = PyPDFLoader(PDF_PATH)
        data = loader.load()
    except FileNotFoundError:
        print(f"[HATA] PDF bulunamadı: {PDF_PATH}")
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

    # 5. Generator — question-answering pipeline (context + question → answer)
    print("[5/5] Generator model yükleniyor (roberta-base-squad2)...")
    qa = pipeline("question-answering", model=GENERATOR_MODEL)

    # ── Sorgular ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ASTRANOVA RAG SİSTEMİ — Retriever + Score Filter + Generator")
    print("=" * 60)

    for query in QUERIES:
        print(f"\n{'─' * 60}")
        print(f"[SORU]   : {query}")

        # Benzerlik skoru ile 1 chunk çek
        results = vectorstore.similarity_search_with_score(query, k=1)

        if not results:
            print("[CEVAP]  : Bu bilgi belgede yer almıyor.")
            continue

        top_doc, score = results[0]
        print(f"[SKOR]   : {score:.3f}  (eşik: {SIMILARITY_CUTOFF})")

        if score < SIMILARITY_CUTOFF:
            print("[CEVAP]  : Bu bilgi belgede yer almıyor.")
            continue

        # Skoru geçtiyse modele gönder
        result = qa(question=query, context=top_doc.page_content)
        print(f"[CEVAP]  : {result['answer']}")
        print(f"[GÜVENİ] : {result['score']:.3f}")

    print("\n" + "=" * 60)
    print("NOT: [SKOR] = Qdrant cosine similarity (chunk alakası)")
    print("     [GÜVENİ] = Modelin kendi cevabından ne kadar emin olduğu")
    print("=" * 60)


if __name__ == "__main__":
    main()