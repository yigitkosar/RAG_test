"""
RAG System Evaluation Runner
Bu script test suite'i çalıştırır ve detaylı performans raporu üretir.
"""

import sys
from evaluation_s import EVALUATION_DATASET, evaluate_answer, get_difficulty_stats, get_category_stats

def run_evaluation(rag_query_function):
    """
    RAG sistemini test suite ile değerlendirir
    
    Args:
        rag_query_function: RAG sisteminizin query fonksiyonu
                           Imza: query(question: str) -> tuple(answer: str, score: float, chunks_used: int)
    
    Returns:
        dict: Detaylı değerlendirme raporu
    """
    
    results = []
    
    print("\n" + "=" * 70)
    print("  🧪 EVALUATION MODE - Running Test Suite")
    print("=" * 70)
    print(f"  Total test cases: {len(EVALUATION_DATASET)}")
    print("=" * 70 + "\n")
    
    for i, test_case in enumerate(EVALUATION_DATASET, 1):
        question = test_case["question"]
        expected = test_case["expected_answer"]
        category = test_case["category"]
        difficulty = test_case["difficulty"]
        
        print(f"[{i}/{len(EVALUATION_DATASET)}] Testing: {question[:60]}...")
        
        # RAG sistemine sor
        try:
            answer, score, chunks_used = rag_query_function(question)
        except Exception as e:
            print(f"  ❌ ERROR: {str(e)}")
            results.append({
                "question": question,
                "expected": expected,
                "generated": "ERROR",
                "category": category,
                "difficulty": difficulty,
                "retrieval_score": 0.0,
                "chunks_used": 0,
                "eval_score": 0.0,
                "passed": False
            })
            continue
        
        # Cevabı değerlendir
        eval_result = evaluate_answer(answer, expected)
        eval_score = eval_result["score"]
        passed = eval_score > 0.5  # 50%+ similarity = pass
        
        # Sonuçları kaydet
        results.append({
            "question": question,
            "expected": expected,
            "generated": answer,
            "category": category,
            "difficulty": difficulty,
            "retrieval_score": score,
            "chunks_used": chunks_used,
            "eval_score": eval_score,
            "semantic_similarity": eval_result.get("semantic_similarity", 0.0),
            "keyword_overlap": eval_result.get("keyword_overlap", 0.0),
            "eval_method": eval_result.get("method", "unknown"),
            "passed": passed
        })
        
        # Detaylı rapor (HER TEST İÇİN)
        status = "✅ PASS" if passed else "❌ FAIL"
        method = eval_result.get("method", "unknown")
        print(f"  {status} | Eval: {eval_score:.2f} ({method}) | Retrieval: {score:.2f} | Chunks: {chunks_used}")
        
        # Her test için expected ve generated göster
        print(f"  Expected: {expected}")
        print(f"  Got:      {answer}")
        
        # Semantic bilgileri göster
        if "semantic_similarity" in eval_result:
            print(f"  Semantic: {eval_result['semantic_similarity']:.2f} | Keywords: {eval_result.get('keyword_overlap', 0):.2f}")
        
        # Düşük skorlar için uyarı (threshold: 0.60)
        if passed and eval_score < 0.55:
            print(f"  ⚠️  WARNING: Low score ({eval_score:.2f}) - may be missing information")
        
        print()
    
    # ── Özet İstatistikler ──────────────────────────────────────────────────
    
    total_tests = len(results)
    passed_tests = sum(1 for r in results if r["passed"])
    pass_rate = passed_tests / total_tests if total_tests > 0 else 0.0
    
    avg_eval_score = sum(r["eval_score"] for r in results) / total_tests if total_tests > 0 else 0.0
    avg_retrieval_score = sum(r["retrieval_score"] for r in results) / total_tests if total_tests > 0 else 0.0
    
    difficulty_stats = get_difficulty_stats(results)
    category_stats = get_category_stats(results)
    
    # ── Rapor Yazdır ────────────────────────────────────────────────────────
    
    print("\n" + "=" * 70)
    print("  📊 EVALUATION SUMMARY")
    print("=" * 70)
    print(f"  Total Tests           : {total_tests}")
    print(f"  Passed                : {passed_tests}")
    print(f"  Failed                : {total_tests - passed_tests}")
    print(f"  ──────────────────────────────────────")
    print(f"  Pass Rate             : {pass_rate:.1%}")
    print(f"  Avg Evaluation Score  : {avg_eval_score:.3f}")
    print(f"  Avg Retrieval Score   : {avg_retrieval_score:.3f}")
    print("=" * 70)
    
    print("\n" + "=" * 70)
    print("  📋 ALL TESTS SUMMARY")
    print("=" * 70)
    print(f"  {'#':<3} {'Status':<6} {'Eval':<6} {'Retr':<6} {'Category':<20} {'Question':<30}")
    print("  " + "-" * 68)
    for i, r in enumerate(results, 1):
        status = "✅" if r["passed"] else "❌"
        category = r["category"][:18]
        question = r["question"][:28]
        eval_score = r["eval_score"]
        retr_score = r["retrieval_score"]
        
        # Color code based on score
        if r["passed"]:
            if eval_score >= 0.85:
                marker = " "  # Excellent
            elif eval_score >= 0.70:
                marker = " "  # Good
            else:
                marker = "⚠"  # Warning - low pass
        else:
            marker = " "
        
        print(f"  {i:<3} {status:<6} {eval_score:.2f}   {retr_score:.2f}   {category:<20} {question:<30} {marker}")
    print("=" * 70)
    
    print("\n" + "=" * 70)
    print("  📈 PERFORMANCE BY DIFFICULTY")
    print("=" * 70)
    for level in ["easy", "medium", "hard"]:
        if level in difficulty_stats:
            stats = difficulty_stats[level]
            print(f"  {level.upper():8} | Count: {stats['count']:2} | Pass: {stats['pass_rate']:.1%} | Avg: {stats['avg_score']:.3f}")
    print("=" * 70)
    
    print("\n" + "=" * 70)
    print("  🎯 PERFORMANCE BY CATEGORY")
    print("=" * 70)
    for cat, stats in sorted(category_stats.items()):
        print(f"  {cat:20} | Count: {stats['count']:2} | Pass: {stats['pass_rate']:.1%} | Avg: {stats['avg_score']:.3f}")
    print("=" * 70)
    
    # Failed tests listesini oluştur (JSON raporu için)
    failed_tests = [r for r in results if not r["passed"]]
    
    return {
        "total_tests": total_tests,
        "passed_tests": passed_tests,
        "pass_rate": pass_rate,
        "avg_eval_score": avg_eval_score,
        "avg_retrieval_score": avg_retrieval_score,
        "difficulty_stats": difficulty_stats,
        "category_stats": category_stats,
        "failed_tests": failed_tests,
        "all_results": results
    }


# ── INTEGRATION EXAMPLE ─────────────────────────────────────────────────────

def create_query_function(vectorstore, rag_chain, similarity_cutoff=0.28, k=3):
    """
    RAG sistemi için query wrapper oluşturur
    
    Ana scriptte şöyle kullanılır:
    
    query_func = create_query_function(vectorstore, rag_chain)
    report = run_evaluation(query_func)
    """
    
    def query(question: str):
        results = vectorstore.similarity_search_with_score(question, k=k)
        
        if not results:
            return "This information is not available in the document.", 0.0, 0
        
        top_doc, top_score = results[0]
        
        if top_score < similarity_cutoff:
            return "This information is not available in the document.", top_score, 0
        
        filtered_docs = [doc for doc, score in results if score >= similarity_cutoff]
        combined_context = "\n\n---\n\n".join(doc.page_content for doc in filtered_docs)
        
        answer = rag_chain.invoke({
            "context": combined_context,
            "question": question,
            "history": "None"
        })
        
        return answer.strip(), top_score, len(filtered_docs)
    
    return query


if __name__ == "__main__":
    print("⚠️  Bu bir kütüphane modülüdür. test4.py dosyasına import edin.")
    print("\nKullanım örneği:")
    print("""
    from evaluation_r import run_evaluation, create_query_function
    
    # vectorstore ve rag_chain initialize ettikten sonra:
    query_func = create_query_function(vectorstore, rag_chain)
    report = run_evaluation(query_func)
    
    # YA DA komut satırından:
    python test4.py --eval
    """)