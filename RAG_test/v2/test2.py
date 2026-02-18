from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import PromptTemplate
from qdrant_client import QdrantClient, models
from transformers import pipeline

# ── Config ────────────────────────────────────────────────────────────────────
TEXT_PATH         = "astranova_expanded.txt"   # PDF yerine zenginleştirilmiş metin
QDRANT_URL        = "http://localhost:6333"
COLLECTION_NAME   = "astranova_rules"
EMBEDDING_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
GENERATOR_MODEL   = "deepset/roberta-base-squad2"
CHUNK_SIZE        = 500    # küçülttük: her chunk tek bir konuya odaklansın
CHUNK_OVERLAP     = 50
SIMILARITY_CUTOFF = 0.45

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
    "When exactly does the Blue Hour start and end?",
    "What is the Friday perk?",
    # Halüsinasyon testi:
    "What is the monthly salary for junior engineers?",
]

# ── Pipeline ──────────────────────────────────────────────────────────────────
def main():
    # 1. Metni Yükle
    print("[1/5] Metin dosyası yükleniyor...")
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

    # 5. Generator
    print("[5/5] Generator model yükleniyor...")
    qa = pipeline("question-answering", model=GENERATOR_MODEL)

    # ── Sorgular ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ASTRANOVA RAG SİSTEMİ — Retriever + Score Filter + Generator")
    print("=" * 60)

    for query in QUERIES:
        print(f"\n{'─' * 60}")
        print(f"[SORU]   : {query}")

        results = vectorstore.similarity_search_with_score(query, k=1)

        if not results:
            print("[CEVAP]  : Bu bilgi belgede yer almıyor.")
            continue

        top_doc, score = results[0]
        print(f"[SKOR]   : {score:.3f}  (eşik: {SIMILARITY_CUTOFF})")

        if score < SIMILARITY_CUTOFF:
            print("[CEVAP]  : Bu bilgi belgede yer almıyor.")
            continue

        result = qa(question=query, context=top_doc.page_content)
        print(f"[CEVAP]  : {result['answer']}")
        print(f"[GÜVENİ] : {result['score']:.3f}")

    print("\n" + "=" * 60)
    print("NOT: [SKOR] = Qdrant cosine similarity (chunk alakası)")
    print("     [GÜVENİ] = Modelin kendi cevabından ne kadar emin olduğu")
    print("=" * 60)


if __name__ == "__main__":
    main()