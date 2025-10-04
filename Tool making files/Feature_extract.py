import os
import ast
import keyword
import tokenize
import io
import pandas as pd
import re

SOURCE_DIR = "downloaded_users"   # input folder with cleaned files
OUTPUT_CSV = "developer_stylometry.csv"
MAX_FILES = 10              # 10 rows per owner

# Safe file extensions for source code
SAFE_EXTENSIONS = {".py", ".java", ".cpp", ".c", ".js", ".ts", ".php", ".rb", ".cs"}

# Suspicious filename patterns to skip
SUSPICIOUS_PATTERNS = ["cve", "exploit", "dump", "payload", "malware", "shellcode"]

# Common programming keywords across many languages
COMMON_KEYWORDS = {
    "if","else","for","while","switch","case","break","continue","return","try","catch","finally",
    "throw","throws","new","delete","class","struct","interface","extends","implements",
    "public","private","protected","static","final","const","void","int","float","double","char",
    "bool","true","false","null","def","lambda","import","from","package","include","using","var","let","function"
}

def extract_features(code, is_python=False):
    features = {}
    try:
        lines = code.splitlines()
        total_lines = len(lines) if lines else 1

        # Basic line metrics
        features["avg_line_length"] = sum(len(l) for l in lines) / total_lines
        features["comment_ratio"] = sum(1 for l in lines if l.strip().startswith(("#","//","/*","--"))) / total_lines
        features["blank_line_ratio"] = sum(1 for l in lines if not l.strip()) / total_lines

        # Indentation
        indents = [len(l) - len(l.lstrip(" ")) for l in lines if l.strip()]
        features["avg_indent_spaces"] = sum(indents)/len(indents) if indents else 0
        features["max_indent_spaces"] = max(indents) if indents else 0

        # Defaults
        features.update({
            "avg_func_length": 0,
            "num_functions": 0,
            "num_classes": 0,
            "string_literal_count": 0,
            "unique_identifiers": 0,
            "import_count": 0,
            "keywords_count": 0,
            "avg_tokens_per_line": 0
        })

        if is_python:
            try:
                tree = ast.parse(code)
                func_lengths = []
                num_funcs, num_classes, string_literals = 0, 0, 0
                identifiers = set()

                for node in ast.walk(tree):
                    if isinstance(node, ast.FunctionDef):
                        num_funcs += 1
                        if hasattr(node, "body"):
                            func_lengths.append(len(node.body))
                        identifiers.add(node.name)
                    elif isinstance(node, ast.ClassDef):
                        num_classes += 1
                        identifiers.add(node.name)
                    elif isinstance(node, ast.Name):
                        identifiers.add(node.id)
                    elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                        string_literals += 1

                features["avg_func_length"] = sum(func_lengths)/len(func_lengths) if func_lengths else 0
                features["num_functions"] = num_funcs
                features["num_classes"] = num_classes
                features["string_literal_count"] = string_literals
                features["unique_identifiers"] = len(identifiers)
                features["import_count"] = sum(1 for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)))
                features["keywords_count"] = sum(code.count(kw) for kw in keyword.kwlist)

                # Tokens per line
                try:
                    tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
                    features["avg_tokens_per_line"] = len(tokens) / total_lines
                except Exception:
                    features["avg_tokens_per_line"] = 0
            except Exception:
                pass
        else:
            func_pattern = r"\b(def|function|func|void|int|float|double|public|private|static)\s+[A-Za-z_]\w*"
            class_pattern = r"\b(class|struct|interface)\s+[A-Za-z_]\w*"
            import_pattern = r"\b(import|#include|using|require|package)\b"

            func_starts = [i for i, l in enumerate(lines) if re.search(func_pattern, l)]
            features["num_functions"] = len(func_starts)

            func_lengths = []
            for idx, start in enumerate(func_starts):
                end = func_starts[idx+1] if idx+1 < len(func_starts) else len(lines)
                body = lines[start+1:end]
                body_clean = [b for b in body if b.strip() and not b.strip().startswith(("//","#","/*","--"))]
                func_lengths.append(len(body_clean))
            features["avg_func_length"] = sum(func_lengths)/len(func_lengths) if func_lengths else 0

            features["num_classes"] = len([l for l in lines if re.search(class_pattern, l)])
            features["string_literal_count"] = len(re.findall(r"(\".*?\"|\'.*?\')", code))
            features["import_count"] = len(re.findall(import_pattern, code))

            tokens = re.findall(r"\b[A-Za-z_]+\b", code)
            features["keywords_count"] = sum(1 for t in tokens if t in COMMON_KEYWORDS)
            features["unique_identifiers"] = len(set(tokens))

        operators = "+-*/%=<>!&|^~"
        features["operator_count"] = sum(code.count(op) for op in operators)
        features["digit_ratio"] = sum(c.isdigit() for c in code) / len(code) if len(code) > 0 else 0

    except Exception as e:
        print("Feature extraction error:", e)
        features = {k: 0 for k in [
            "avg_line_length","comment_ratio","blank_line_ratio",
            "avg_indent_spaces","max_indent_spaces","avg_func_length",
            "num_functions","num_classes","import_count","keywords_count",
            "avg_tokens_per_line","digit_ratio","string_literal_count",
            "operator_count","unique_identifiers"
        ]}
    return features


# ==== MAIN ====
rows = []

for owner in os.listdir(SOURCE_DIR):
    owner_path = os.path.join(SOURCE_DIR, owner)
    if not os.path.isdir(owner_path):
        continue

    count = 0
    for file in os.listdir(owner_path):
        if count >= MAX_FILES:
            break

        file_path = os.path.join(owner_path, file)

        # --- Skip suspicious or unsafe files ---
        ext = os.path.splitext(file)[1].lower()
        if ext not in SAFE_EXTENSIONS:
            continue
        if any(pat in file.lower() for pat in SUSPICIOUS_PATTERNS):
            print(f" Skipping suspicious file: {file_path}")
            continue

        if not os.path.isfile(file_path):
            continue

        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                code = f.read()

            is_python = file.endswith(".py")
            feats = extract_features(code, is_python=is_python)
            feats["owner"] = owner
            feats["filename"] = file
            rows.append(feats)
            count += 1
        except Exception as e:
            print(f" Error reading {file_path}: {e}")
            continue

# Save dataset
df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)

print(f"\n Saved stylometry dataset with {len(df)} rows into {OUTPUT_CSV}")
