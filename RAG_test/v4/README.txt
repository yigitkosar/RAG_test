============================================================
           ASTRANOVA RAG SYSTEM (v2.0) - README
============================================================

PROJE TANIMI:
Bu sistem, test için yaratılmış astranova şiket kuralları 
dökümanı üzerinden akıllı soru-cevap işlemleri gerçekleştiren, 
Retrieval-Augmented Generation (RAG) mimarisiyle geliştirilmiş 
bir yapay zeka asistanıdır.

------------------------------------------------------------
1. ÖNE ÇIKAN ÖZELLİKLER
------------------------------------------------------------
* Groq LLM Entegrasyonu: Llama-3.1-8b-instant modeli ile yüksek 
  hızlı yanıt üretimi.
* Gelişmiş Metrik Takibi: Hit Rate@k, MRR (Mean Reciprocal Rank) 
  ve Precision@k gibi akademik metriklerle anlık performans ölçümü.
* Halüsinasyon Koruması: SIMILARITY_CUTOFF (0.28) mekanizması ile 
  dökümanda olmayan bilgiler için uydurma cevapların engellenmesi.
* İnteraktif CLI: Kullanıcı dostu terminal arayüzü ve 5 mesajlık 
  konuşma geçmişi (history) desteği.
* Evaluation Mode: Sistem performansını otomatik test etmek için 
  özel "--eval" parametresi.

------------------------------------------------------------
2. KURULUM VE GEREKSİNİMLER
------------------------------------------------------------
- Docker: Qdrant veritabanını çalıştırmak için gereklidir.
- Python: 3.10 veya üzeri sürüm.

Gerekli Kütüphaneler:
pip install langchain-community langchain-huggingface \
            langchain-qdrant langchain-groq qdrant-client \
            sentence-transformers

Vektör Veritabanını Başlatma:
docker run -p 6333:6333 qdrant/qdrant

------------------------------------------------------------
3. KULLANIM TALİMATLARI
------------------------------------------------------------

A. İnteraktif Mod (Normal Sohbet):
Terminale şu komutu yazın:
> python test4/.py

Kullanılabilir Komutlar:
- [Soru]: Herhangi bir soru yazıp Enter'a basın.
- 'metrics': O ana kadarki başarı istatistiklerini raporlar.
- 'exit' / 'quit' / 'q': Programı güvenli bir şekilde kapatır.

B. Değerlendirme Modu (Otomatik Test):
Sistemi test setleri ile analiz etmek için:
> python test4.py --eval

------------------------------------------------------------
4. TEKNİK PARAMETRELER
------------------------------------------------------------
- CHUNK_SIZE: 500 (Metin parçalama boyutu)
- CHUNK_OVERLAP: 50 (Parçalar arası bağlam koruma)
- K_RETRIEVE: 4 (Getirilecek maksimum döküman parçası)
- SIMILARITY_CUTOFF: 0.28 (Anlamsal benzerlik alt sınırı)
- EMBEDDING: sentence-transformers/all-MiniLM-L6-v2

------------------------------------------------------------
5. DOSYA YAPISI
------------------------------------------------------------
- test4.py               : Ana uygulama ve RAG mantığı.
- astranova_expanded.txt : Bilgi kaynağı (Dataset).
- evaluation_report.json : Sistem performans raporu çıktısı.
- evaluation_s		 : Test caseler sorular ve beklenen cevaplar.
- evaluation_r		 : Test caseleri dener ve rapor oluşturur
------------------------------------------------------------
NOT: Sistem, selamlamaları (hi, merhaba vb.) otomatik algılar. 
Gerçek sorular için döküman bağlamını (context) kullanarak 
"ONLY information in context" kuralına göre cevap üretir.
============================================================