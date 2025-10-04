import os
import hashlib
import pandas as pd
import numpy as np
from collections import defaultdict
from itertools import combinations
import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# Configuration
# -------------------------------
SRC_ROOT = r"E:/Study/Thesis/test problem"  # Updated source root location
OUTPUT_DIR = "./clone_output"
K_GRAM = 8        # k-gram size for line-based hashing
MIN_TOKENS = 8    # minimum number of tokens for a valid clone
SIMILARITY_THRESHOLD = 0.0  # Lower threshold for similarity (set it very low for dissimilar codes)
PLAGIARISM_THRESHOLD = 0.80  # Similarity threshold for plagiarism (80% or higher)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------------
# Step 1. Tokenizer & Normalizer
# -------------------------------
def tokenize_code(code: str):
    """
    Tokenize and normalize code:
    - keywords remain
    - identifiers -> ID
    - numbers -> NUM
    - strings -> STR
    """
    token_specification = [
        ('STRING',   r'\".*?\"|\'.*?\''),
        ('NUMBER',   r'\b\d+\b'),
        ('IDENT',    r'\b[A-Za-z_]\w*\b'),
        ('SKIP',     r'[ \t\n]+'),
        ('OP',       r'==|!=|<=|>=|[+\-*/%<>=;:,.()\[\]{}]'),
        ('MISMATCH', r'.'),
    ]
    tok_regex = '|'.join(f'(?P<{name}>{pattern})' for name, pattern in token_specification)
    tokens = []
    for mo in re.finditer(tok_regex, code):
        kind = mo.lastgroup
        if kind == 'STRING':
            tokens.append("STR")
        elif kind == 'NUMBER':
            tokens.append("NUM")
        elif kind == 'IDENT':
            tokens.append("ID")
        elif kind == 'OP':
            tokens.append(mo.group())
        elif kind == 'SKIP':
            continue
        elif kind == 'MISMATCH':
            continue
    return tokens

def read_and_tokenize_file(file_path):
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            code = f.read()
        return tokenize_code(code)
    except Exception as e:
        print(f"[!] Error reading {file_path}: {e}")
        return []

# -------------------------------
# Step 2. Fingerprinting with k-grams (line-based hashing)
# -------------------------------
def kgram_hashes(tokens, k=K_GRAM):
    """Generate SHA-1 hashes for k-grams of tokens"""
    hashes = []
    for i in range(len(tokens) - k + 1):
        gram = " ".join(tokens[i:i+k])
        h = hashlib.sha1(gram.encode("utf-8")).hexdigest()
        hashes.append((h, i))
    return hashes

# -------------------------------
# Step 3. Clone Detection
# -------------------------------
def detect_clones(files_tokens):
    """
    Detect clone pairs across files.
    Returns list of tuples: (file1, file2, overlap_tokens)
    """
    # Build index of hashes -> file & position
    index = defaultdict(list)
    for fname, tokens in files_tokens.items():
        for h, pos in kgram_hashes(tokens):
            index[h].append((fname, pos))

    # Count overlaps
    overlaps = defaultdict(int)
    for h, occurrences in index.items():
        if len(occurrences) > 1:
            for (f1, _), (f2, _) in combinations(occurrences, 2):
                if f1 != f2:
                    key = tuple(sorted([f1, f2]))
                    overlaps[key] += 1

    # Filter by minimum tokens and include all pairs (even with 0 overlap for semantic analysis)
    all_file_pairs = list(combinations(files_tokens.keys(), 2))
    pairs = []
    
    for f1, f2 in all_file_pairs:
        key = tuple(sorted([f1, f2]))
        count = overlaps.get(key, 0)
        # Include pairs with overlap >= MIN_TOKENS or all pairs for semantic analysis
        pairs.append((f1, f2, count))
    
    return pairs

# -------------------------------
# Step 4. Compute Semantic Similarity using Sentence-BERT
# -------------------------------
def compute_semantic_similarity(file1, file2, model):
    """
    Use Sentence-BERT to compute semantic similarity between two files.
    """
    embedding1 = embed_code(file1, model)
    embedding2 = embed_code(file2, model)
    
    if embedding1 is not None and embedding2 is not None:
        similarity = cosine_similarity([embedding1], [embedding2])[0][0]
        return similarity
    return 0.0

def embed_code(file_path, model):
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            code = f.read()
        embedding = model.encode(code)
        return embedding
    except Exception as e:
        print(f"[!] Error reading {file_path}: {e}")
        return None

# -------------------------------
# Step 5. Metrics
# -------------------------------
def compute_metrics(pairs, files_tokens, model):
    """
    Compute LOC-based and File coverage metrics.
    Ensure coverage does not exceed 100%.
    """
    file_lens = {fname: len(tokens) for fname, tokens in files_tokens.items()}
    coverage_loc = {}
    coverage_file_percent = {}
    similarity_scores = {}

    # initialize
    for f in files_tokens:
        coverage_loc[f] = 0
        coverage_file_percent[f] = 0.0

    for f1, f2, count in pairs:
        # Compute semantic similarity as well
        semantic_similarity = compute_semantic_similarity(f1, f2, model)
        pair_key = tuple(sorted([f1, f2]))
        similarity_scores[pair_key] = semantic_similarity
        
        # Print similarity for each pair
        print(f"[SIMILARITY] {os.path.basename(f1)} <-> {os.path.basename(f2)}: {semantic_similarity:.2%} (Tokens: {count})")
        
        coverage_loc[f1] += count
        coverage_loc[f2] += count

    # Calculate coverage percentages
    for f in files_tokens:
        if file_lens[f] > 0:
            coverage_file_percent[f] = min(100.0, (coverage_loc[f] / file_lens[f]) * 100)

    avg_loc_cov = 0.0
    if sum(file_lens.values()) > 0:
        avg_loc_cov = min(100.0, (sum(coverage_loc.values()) / sum(file_lens.values())) * 100)
    
    avg_file_cov = sum(coverage_file_percent.values()) / len(files_tokens) if files_tokens else 0.0

    return coverage_loc, coverage_file_percent, avg_loc_cov, avg_file_cov, similarity_scores

# -------------------------------
# Main Execution
# -------------------------------
def main():
    print("[*] Scanning source root:", SRC_ROOT)

    # 1. Collect and tokenize all Python files
    files_tokens = {}
    for root, _, files in os.walk(SRC_ROOT):
        for file in files:
            if file.lower().endswith(".py"):   # Python only, case-insensitive
                path = os.path.join(root, file)
                files_tokens[path] = read_and_tokenize_file(path)

    if not files_tokens:
        print("[!] No Python files found in", SRC_ROOT)
        return

    print(f"[*] Tokenized {len(files_tokens)} files.")

    # 2. Detect clone pairs
    pairs = detect_clones(files_tokens)
    print(f"[*] Found {len(pairs)} file pair(s) to analyze.")

    # 3. Load Sentence-BERT model
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # 4. Compute metrics (coverage)
    cov_loc, cov_file, avg_loc_cov, avg_file_cov, similarity_scores = compute_metrics(pairs, files_tokens, model)

    # Add similarity scores to clone pairs DataFrame
    pairs_with_similarity = []
    for f1, f2, count in pairs:
        pair_key = tuple(sorted([f1, f2]))
        similarity = similarity_scores.get(pair_key, 0.0)
        pairs_with_similarity.append({
            "File1": os.path.basename(f1),
            "File2": os.path.basename(f2),
            "OverlapTokens": count,
            "SemanticSimilarity": f"{similarity:.2%}",
            "SimilarityScore": similarity
        })
    
    df_pairs = pd.DataFrame(pairs_with_similarity)
    df_pairs.to_csv(os.path.join(OUTPUT_DIR, "clone_pairs.csv"), index=False)
    print(f"[OK] Saved clone pairs -> {OUTPUT_DIR}/clone_pairs.csv")

    df_cov = pd.DataFrame([
        {"File": os.path.basename(f), "Tokens": len(files_tokens[f]), "CoveredTokens": cov_loc[f], "Coverage%": f"{cov_file[f]:.2f}%"}
        for f in files_tokens
    ])
    df_cov.to_csv(os.path.join(OUTPUT_DIR, "coverage_by_file.csv"), index=False)
    print(f"[OK] Saved coverage by file -> {OUTPUT_DIR}/coverage_by_file.csv")

    print(f"\n[SUMMARY]")
    print(f"Coverage % LOC: {avg_loc_cov:.2f}%, Coverage % FILE: {avg_file_cov:.2f}%")
    
    # Check for high similarity pairs
    high_similarity_pairs = [pair for pair in pairs_with_similarity if pair['SimilarityScore'] >= PLAGIARISM_THRESHOLD]
    
    if high_similarity_pairs:
        print(f"[!!!] HIGH SIMILARITY DETECTED ({len(high_similarity_pairs)} pair(s) >= {PLAGIARISM_THRESHOLD:.0%})")
        for pair in high_similarity_pairs:
            print(f"      {pair['File1']} <-> {pair['File2']}: {pair['SemanticSimilarity']}")
        print("[!!!] POTENTIAL PLAGIARISM CASE!")
    else:
        max_similarity = max([pair['SimilarityScore'] for pair in pairs_with_similarity], default=0.0)
        print(f"[INFO] Maximum similarity found: {max_similarity:.2%} (below {PLAGIARISM_THRESHOLD:.0%} threshold)")
        print("[INFO] No significant plagiarism detected.")

if __name__ == "__main__":
    main()
