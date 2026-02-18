"""
Astranova RAG System - Evaluation Test Suite
Bu dosya RAG sisteminin kalitesini ölçmek için test soruları ve beklenen cevaplar içerir.
"""

from sentence_transformers import SentenceTransformer, util
import re

# Semantic similarity için embedding model (lazy load)
_similarity_model = None

def get_similarity_model():
    """Singleton pattern ile model yükleme"""
    global _similarity_model
    if _similarity_model is None:
        print("  [Evaluation] Loading semantic similarity model (one-time setup)...")
        import os
        # Suppress transformers warnings and loading bars
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        import warnings
        warnings.filterwarnings('ignore')
        
        _similarity_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        print("  [Evaluation] Model loaded successfully ✓")
    return _similarity_model

# Test soruları ve ground truth cevaplar
EVALUATION_DATASET = [
    {
        "question": "What is the exact official start time for shifts?",
        "expected_answer": "08:22 AM",
        "category": "working_hours",
        "difficulty": "easy"
    },
    {
        "question": "Tell me about the Blue Hour on Tuesdays.",
        "expected_answer": "14:00 to 15:00, verbal communication suspended, use chat/email/notes",
        "category": "blue_hour",
        "difficulty": "medium"
    },
    {
        "question": "What is the dress code for software developers?",
        "expected_answer": "Business casual + Orange Wristband required",
        "category": "dress_code",
        "difficulty": "easy"
    },
    {
        "question": "How many days in advance must leave requests be submitted?",
        "expected_answer": "Exactly 43 days",
        "category": "leave_policy",
        "difficulty": "easy"
    },
    {
        "question": "Are pets allowed in the office?",
        "expected_answer": "Cats and dogs prohibited. Iguanas and reptiles allowed. Birds/rodents need approval.",
        "category": "pet_policy",
        "difficulty": "medium"
    },
    {
        "question": "Can I bring my parrot to the office?",
        "expected_answer": "Birds require case-by-case approval from Office Manager",
        "category": "pet_policy",
        "difficulty": "hard"
    },
    {
        "question": "What happens if I submit leave 44 days in advance?",
        "expected_answer": "Request will be declined (must be exactly 43 days)",
        "category": "leave_policy",
        "difficulty": "medium"
    },
    {
        "question": "Do contractors need to wear the wristband?",
        "expected_answer": "Yes, contractors and interns in development roles must wear it from day one",
        "category": "dress_code",
        "difficulty": "easy"
    },
    {
        "question": "What color wristband do developers wear?",
        "expected_answer": "Orange",
        "category": "dress_code",
        "difficulty": "easy"
    },
    {
        "question": "When exactly does the Blue Hour start and end?",
        "expected_answer": "14:00 to 15:00",
        "category": "blue_hour",
        "difficulty": "medium"
    },
    {
        "question": "What is the Friday perk?",
        "expected_answer": "Wear purple socks on Friday to get one free latte before 11:00 AM",
        "category": "perks",
        "difficulty": "medium"
    },
    {
        "question": "What is the monthly salary for junior engineers?",
        "expected_answer": "NOT_IN_DOCUMENT",
        "category": "hallucination_test",
        "difficulty": "easy"
    },
    {
        "question": "Who should I contact for questions?",
        "expected_answer": "People Ops via Siri-Us portal or #people-ops Slack channel",
        "category": "contact",
        "difficulty": "easy"
    },
    {
        "question": "Can I bring my iguana to work?",
        "expected_answer": "Yes, iguanas and similar reptiles are permitted",
        "category": "pet_policy",
        "difficulty": "medium"
    },
    {
        "question": "What happens during Blue Hour?",
        "expected_answer": "Verbal communication suspended, use chat/email/written notes, work continues in silence",
        "category": "blue_hour",
        "difficulty": "medium"
    },
]

def evaluate_answer(generated: str, expected: str) -> dict:
    """
    Semantic similarity ile cevapları değerlendir
    """
    generated = generated.strip()
    expected = expected.strip()
    
    # Special case: Hallucination test
    if expected.lower() == "not_in_document":
        not_available_phrases = [
            "not available",
            "not in the document",
            "belgede yer almıyor",
            "information is not available",
            "cannot find"
        ]
        is_correct = any(phrase in generated.lower() for phrase in not_available_phrases)
        return {
            "exact_match": is_correct,
            "semantic_similarity": 1.0 if is_correct else 0.0,
            "score": 1.0 if is_correct else 0.0,
            "method": "hallucination_check"
        }
    
    # Clean up punctuation for comparison
    def clean_text(text):
        # Remove extra punctuation and normalize
        text = re.sub(r'\.+$', '', text)  # Remove trailing dots
        text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
        return text.strip()
    
    generated_clean = clean_text(generated)
    expected_clean = clean_text(expected)
    
    # Exact match check (after cleaning)
    exact_match = generated_clean.lower() == expected_clean.lower()
    if exact_match:
        return {
            "exact_match": True,
            "semantic_similarity": 1.0,
            "score": 1.0,
            "method": "exact_match"
        }
    
    # Semantic similarity using embeddings
    model = get_similarity_model()
    
    # Generate embeddings
    emb1 = model.encode(generated_clean, convert_to_tensor=True)
    emb2 = model.encode(expected_clean, convert_to_tensor=True)
    
    # Compute cosine similarity
    similarity = util.cos_sim(emb1, emb2).item()
    
    # Also check if expected answer is contained in generated (for detailed answers)
    containment_score = 0.0
    expected_lower = expected_clean.lower()
    generated_lower = generated_clean.lower()
    
    # Check if all key words from expected are in generated
    expected_words = set(expected_lower.split())
    generated_words = set(generated_lower.split())
    
    # Expanded stop words list
    stop_words = {
        'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
        'in', 'on', 'at', 'to', 'for', 'of', 'and', 'or', 'but',
        'this', 'that', 'these', 'those', 'it', 'its',
        'must', 'should', 'can', 'will', 'shall',
        'via', 'from', 'with', 'by', 'as'
    }
    expected_keywords = expected_words - stop_words
    generated_keywords = generated_words - stop_words
    
    if expected_keywords:
        keyword_overlap = len(expected_keywords & generated_keywords) / len(expected_keywords)
        containment_score = keyword_overlap
    
    # Final score: weighted combination
    # Semantic similarity is primary (0.85), keyword overlap ensures key facts are present (0.15)
    # This better handles detailed answers where the generated text is longer than expected
    final_score = 0.85 * similarity + 0.15 * containment_score
    
    return {
        "exact_match": exact_match,
        "semantic_similarity": round(similarity, 3),
        "keyword_overlap": round(containment_score, 3),
        "score": round(final_score, 3),
        "method": "semantic_similarity"
    }

def get_difficulty_stats(results: list) -> dict:
    """Zorluk seviyelerine göre başarı oranı"""
    by_difficulty = {"easy": [], "medium": [], "hard": []}
    
    for r in results:
        diff = r.get("difficulty", "medium")
        score = r.get("eval_score", 0.0)
        by_difficulty[diff].append(score)
    
    return {
        level: {
            "count": len(scores),
            "avg_score": sum(scores) / len(scores) if scores else 0.0,
            "pass_rate": sum(1 for s in scores if s > 0.5) / len(scores) if scores else 0.0
        }
        for level, scores in by_difficulty.items() if scores
    }

def get_category_stats(results: list) -> dict:
    """Kategorilere göre başarı oranı"""
    by_category = {}
    
    for r in results:
        cat = r.get("category", "unknown")
        score = r.get("eval_score", 0.0)
        if cat not in by_category:
            by_category[cat] = []
        by_category[cat].append(score)
    
    return {
        cat: {
            "count": len(scores),
            "avg_score": sum(scores) / len(scores) if scores else 0.0,
            "pass_rate": sum(1 for s in scores if s > 0.5) / len(scores) if scores else 0.0
        }
        for cat, scores in by_category.items()
    }