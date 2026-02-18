from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from qdrant_client import QdrantClient, models
from collections import defaultdict
import json

# ── Config ────────────────────────────────────────────────────────────────────
TEXT_PATH         = "astranova_expanded.txt"
QDRANT_URL        = "http://localhost:6333"
COLLECTION_NAME   = "astranova_rules_llm"
EMBEDDING_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_API_KEY      = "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"
GROQ_MODEL        = "llama-3.1-8b-instant"
CHUNK_SIZE        = 500
CHUNK_OVERLAP     = 50
SIMILARITY_CUTOFF = 0.28
K_RETRIEVE        = 4

PROMPT = PromptTemplate.from_template("""You are a helpful assistant for Astranova Technology employees.
Answer the question using ONLY the information in the context below.
Be concise and direct. If the answer is not clearly stated in the context,
say "This information is not available in the document."

Conversation history:
{history}

Context:
{context}

Question: {question}

Answer:""")

# Metrik Sınıfı
class RAGMetrics:
    """RAG sistem kalite metriklerini hesaplar"""
    
    def __init__(self):
        self.queries = []
        self.scores = []
        self.chunks_used = []
        self.hit_count = 0
        self.total_queries = 0
    
    def record_query(self, query: str, top_score: float, chunks_retrieved: int, 
                     chunks_used: int, success: bool):
        """Bir sorgu sonucunu kaydeder"""
        self.queries.append(query)
        self.scores.append(top_score)
        self.chunks_used.append(chunks_used)
        self.total_queries += 1
        if success:
            self.hit_count += 1
    
    def calculate_hit_rate(self) -> float:
        """Hit Rate@k: Kaç sorguda en az bir relevant chunk bulundu"""
        if self.total_queries == 0:
            return 0.0
        return self.hit_count / self.total_queries
    
    def calculate_mrr(self) -> float:
        """Mean Reciprocal Rank: İlk relevant sonucun ortalama pozisyonu"""
        if not self.scores:
            return 0.0
        # İlk chunk her zaman rank 1, score > cutoff ise relevant
        reciprocal_ranks = [1.0 if score >= SIMILARITY_CUTOFF else 0.0 
                           for score in self.scores]
        return sum(reciprocal_ranks) / len(reciprocal_ranks)
    
    def calculate_precision_at_k(self) -> float:
        """Precision@k: Retrieved chunk'lardan kaç tanesi relevant"""
        if self.total_queries == 0:
            return 0.0
        total_relevant = sum(self.chunks_used)
        total_retrieved = self.total_queries * K_RETRIEVE
        return total_relevant / total_retrieved if total_retrieved > 0 else 0.0
    
    def calculate_avg_score(self) -> float:
        """Ortalama similarity score"""
        if not self.scores:
            return 0.0
        return sum(self.scores) / len(self.scores)
    
    def get_summary(self) -> dict:
        """Tüm metrikleri döndür"""
        return {
            "total_queries": self.total_queries,
            "hit_rate": round(self.calculate_hit_rate(), 3),
            "mrr": round(self.calculate_mrr(), 3),
            "precision_at_k": round(self.calculate_precision_at_k(), 3),
            "avg_similarity_score": round(self.calculate_avg_score(), 3),
            "successful_queries": self.hit_count,
            "failed_queries": self.total_queries - self.hit_count
        }
    
    def print_summary(self):
        """Metrikleri console'a yazdır"""
        summary = self.get_summary()
        print("\n" + "=" * 60)
        print("  📊 RAG SYSTEM METRICS SUMMARY")
        print("=" * 60)
        print(f"  Total Queries         : {summary['total_queries']}")
        print(f"  Successful            : {summary['successful_queries']}")
        print(f"  Failed                : {summary['failed_queries']}")
        print(f"  ──────────────────────────────────────")
        print(f"  Hit Rate@{K_RETRIEVE}            : {summary['hit_rate']:.1%}")
        print(f"  MRR (Reciprocal Rank) : {summary['mrr']:.3f}")
        print(f"  Precision@{K_RETRIEVE}           : {summary['precision_at_k']:.1%}")
        print(f"  Avg Similarity Score  : {summary['avg_similarity_score']:.3f}")
        print("=" * 60 + "\n")

# Pipeline 
def main():
    import sys
    
    # Evaluation Mode Check
    if len(sys.argv) > 1 and sys.argv[1] == "--eval":
        print("\n🧪 EVALUATION MODE BAŞLATILIYOR...\n")
        
        # Sistemi initialize et ama interactive mode'a geçme
        evaluation_mode = True
    else:
        evaluation_mode = False
    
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

    # Evaluation Mode Execution 
    if evaluation_mode:
        from evaluation_r import run_evaluation, create_query_function
        
        # Query function oluştur
        query_func = create_query_function(
            vectorstore, 
            rag_chain,
            similarity_cutoff=SIMILARITY_CUTOFF,
            k=K_RETRIEVE
        )
        
        # Test suite'i çalıştır
        report = run_evaluation(query_func)
        
        # JSON rapor kaydet
        import json
        with open("evaluation_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print("\n📄 Detaylı rapor 'evaluation_report.json' dosyasına kaydedildi.")
        return  # Interactive mode'a geçme, programı bitir

    # Metrik takibi ve konuşma geçmişi 
    metrics = RAGMetrics()
    chat_history = []
    GREETINGS = {"hello", "hi", "hey", "merhaba", "selam", "hi there"}

    # Interactive Loop 
    print("\n" + "=" * 60)
    print(f"  ASTRANOVA RAG — Interactive Mode | GROQ/{GROQ_MODEL}")
    print(f"  Chunk: {CHUNK_SIZE} | Overlap: {CHUNK_OVERLAP} | k={K_RETRIEVE} | Cutoff: {SIMILARITY_CUTOFF}")
    print("  ──────────────────────────────────────")
    print("  Commands:")
    print("  - Type your question and press Enter")
    print("  - 'metrics' to see performance stats")
    print("  - 'exit' or 'quit' to stop")
    print("=" * 60 + "\n")

    while True:
        try:
            query = input("🔎 Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n[Çıkış yapılıyor...]")
            metrics.print_summary()
            break

        if not query:
            print("  ⚠️  Please enter a question.\n")
            continue

        if query.lower() in ("exit", "quit", "q"):
            print("\n[Çıkış yapılıyor...]")
            metrics.print_summary()
            break
        
        if query.lower() == "metrics":
            metrics.print_summary()
            continue

        # Greeting kontrolü
        if query.lower() in GREETINGS:
            print("\n  💬 Answer : Hello! Ask me anything about Astranova company policies.\n")
            continue

        # Retrieval
        results = vectorstore.similarity_search_with_score(query, k=K_RETRIEVE)

        if not results:
            print("  ❌ No results found in the document.\n")
            metrics.record_query(query, 0.0, 0, 0, False)
            continue

        top_doc, top_score = results[0]

        if top_score < SIMILARITY_CUTOFF:
            print(f"  ❌ No relevant information found. (score: {top_score:.3f})\n")
            metrics.record_query(query, top_score, K_RETRIEVE, 0, False)
            continue

        # Chunk filtreleme ve birleştirme
        filtered_docs = [doc for doc, score in results if score >= SIMILARITY_CUTOFF]
        combined_context = "\n\n---\n\n".join(doc.page_content for doc in filtered_docs)

        # Konuşma geçmişini hazırla
        history_text = "\n\n".join(chat_history[-5:]) if chat_history else "None"

        # LLM sorgusu
        answer = rag_chain.invoke({
            "context": combined_context,
            "question": query,
            "history": history_text,
        })

        # Geçmişe ekle
        chat_history.append(f"Q: {query}\nA: {answer.strip()}")

        # Metrikleri kaydet
        metrics.record_query(query, top_score, K_RETRIEVE, len(filtered_docs), True)

        # Cevabı göster
        print(f"\n  💬 Answer : {answer.strip()}")
        print(f"  📊 Score  : {top_score:.3f} | Chunks: {len(filtered_docs)}/{K_RETRIEVE} | Hit: ✅")
        print()


if __name__ == "__main__":
    main()