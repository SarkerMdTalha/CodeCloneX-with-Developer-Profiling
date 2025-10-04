# streamlit_clone_tool.py
# Streamlit app for code clone detection + stylometric feature extraction + developer identification
# Requirements: streamlit, scikit-learn, pandas, matplotlib, numpy

import streamlit as st
import pandas as pd
import numpy as np
import re
import ast
import keyword
import tokenize
import io
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import Birch
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import hashlib

# ---------------------- Utilities ----------------------

def normalize_code(code: str) -> str:
    return code.replace('\r\n', '\n').strip()

def kgrams(code: str, k: int = 5) -> set:
    grams = set()
    if len(code) < k:
        grams.add(code)
        return grams
    for i in range(len(code) - k + 1):
        grams.add(code[i:i+k])
    return grams

def jaccard_sim(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 1.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union != 0 else 0.0

def sha1_fingerprint(code: str) -> str:
    return hashlib.sha1(code.encode('utf-8')).hexdigest()

# ---------------------- Feature Extraction (Integrated Logic) ----------------------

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


def extract_stylometric_features_exact(code: str, feature_columns: list, is_python: bool = True) -> pd.Series:
    """
    Extract features using the integrated logic from Feature_extract.py
    """
    code = normalize_code(code)
    features = extract_features(code, is_python=is_python)
    
    # Ensure all required columns are present
    for col in feature_columns:
        if col not in features:
            features[col] = 0
    
    return pd.Series({col: features[col] for col in feature_columns})


def classify_writing_style(row):
    """
    Classify developer writing style based on features
    """
    # Verbose: long lines, many comments, detailed
    verbose_score = (
        row.get('avg_line_length', 0) / 100 +
        row.get('comment_ratio', 0) * 2 +
        row.get('avg_func_length', 0) / 20 +
        row.get('string_literal_count', 0) / 10
    )
    
    # Concise: short lines, minimal comments, compact functions
    concise_score = (
        (100 - row.get('avg_line_length', 50)) / 100 +
        (1 - row.get('comment_ratio', 0)) +
        (20 - min(row.get('avg_func_length', 20), 20)) / 20 +
        row.get('blank_line_ratio', 0) * 0.5
    )
    
    # Balanced: moderate metrics
    avg_line = row.get('avg_line_length', 50)
    balanced_score = 1 - abs(avg_line - 50) / 50
    
    scores = {
        'Verbose': verbose_score,
        'Concise': concise_score,
        'Balanced': balanced_score
    }
    
    return max(scores, key=scores.get)


def get_style_characteristics(row):
    """
    Get detailed characteristics of a developer's coding style
    """
    characteristics = []
    
    # Comment behavior
    comment_ratio = row.get('comment_ratio', 0)
    if comment_ratio > 0.2:
        characteristics.append("💬 Frequent Commenter")
    elif comment_ratio < 0.05:
        characteristics.append("🤐 Minimal Commenter")
    
    # Function complexity
    avg_func_length = row.get('avg_func_length', 0)
    if avg_func_length > 15:
        characteristics.append("🔧 Complex Functions")
    elif avg_func_length < 5:
        characteristics.append("⚡ Micro Functions")
    
    # Code density
    blank_ratio = row.get('blank_line_ratio', 0)
    if blank_ratio > 0.2:
        characteristics.append("🌬️ Spacious Code")
    elif blank_ratio < 0.05:
        characteristics.append("📦 Dense Code")
    
    # Indentation style
    avg_indent = row.get('avg_indent_spaces', 0)
    max_indent = row.get('max_indent_spaces', 0)
    if max_indent > 20:
        characteristics.append("🔄 Loop Heavy / Deep Nesting")
    elif max_indent < 8:
        characteristics.append("📏 Flat Structure")
    
    # Class usage
    num_classes = row.get('num_classes', 0)
    if num_classes > 2:
        characteristics.append("🏛️ OOP Enthusiast")
    elif num_classes == 0:
        characteristics.append("📝 Procedural Style")
    
    # Import behavior
    import_count = row.get('import_count', 0)
    if import_count > 10:
        characteristics.append("📚 Library Heavy")
    elif import_count < 3:
        characteristics.append("🔨 Self-Contained")
    
    # Identifier naming
    avg_id_length = row.get('avg_identifier_length', 0)
    if avg_id_length > 10:
        characteristics.append("📖 Descriptive Names")
    elif avg_id_length < 5:
        characteristics.append("⚡ Short Names")
    
    # Operator usage
    operator_count = row.get('operator_count', 0)
    if operator_count > 50:
        characteristics.append("➗ Math Intensive")
    
    # String literals
    string_count = row.get('string_literal_count', 0)
    if string_count > 10:
        characteristics.append("📄 Text Heavy")
    
    return characteristics if characteristics else ["✨ Standard Style"]

# ---------------------- Main App ----------------------

st.set_page_config(layout="wide", page_title="Code Clone + Stylometry Identifier")

# Custom CSS for better styling
st.markdown("""
<style>
    .developer-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        margin: 10px 0;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .dev-name {
        font-size: 24px;
        font-weight: bold;
        margin-bottom: 10px;
    }
    .dev-stats {
        display: flex;
        gap: 20px;
        margin-top: 15px;
        flex-wrap: wrap;
    }
    .stat-box {
        background: rgba(255,255,255,0.2);
        padding: 10px 15px;
        border-radius: 8px;
        backdrop-filter: blur(10px);
    }
    .stat-label {
        font-size: 12px;
        opacity: 0.9;
    }
    .stat-value {
        font-size: 18px;
        font-weight: bold;
    }
    .style-badge {
        display: inline-block;
        padding: 5px 15px;
        border-radius: 20px;
        background: rgba(255,255,255,0.3);
        font-weight: 600;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🔍 Code Clone Detector → Stylometry → Developer Identifier")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📝 Code A")
    code_a = st.text_area("Paste code A here", height=300)
    is_python_a = st.checkbox("Code A is Python", value=True, key="python_a")
    
with col2:
    st.subheader("📝 Code B")
    code_b = st.text_area("Paste code B here", height=300)
    is_python_b = st.checkbox("Code B is Python", value=True, key="python_b")

st.sidebar.header("⚙️ Settings")
kgram_k = st.sidebar.number_input("k-gram k", min_value=1, max_value=12, value=5)
similarity_threshold = st.sidebar.slider("Jaccard similarity threshold (to treat as clone)", 0.0, 1.0, 0.2)

# ---------------------- Dataset Loading ----------------------
st.sidebar.header("📊 Datasets")

stylometry_file = st.sidebar.file_uploader("Upload developer_stylometry.csv (with 'owner' column)", type="csv")
merged_file = st.sidebar.file_uploader("Upload merged_dataset.csv (with 'login' column)", type="csv")

if stylometry_file is not None:
    df = pd.read_csv(stylometry_file)
    # Rename 'owner' column to 'login' for consistency
    if 'owner' in df.columns:
        df = df.rename(columns={'owner': 'login'})
    st.session_state['styl_df'] = df
    st.sidebar.success("✅ developer_stylometry.csv loaded")

if merged_file is not None:
    st.session_state['merged_df'] = pd.read_csv(merged_file)
    st.sidebar.success("✅ merged_dataset.csv loaded")

# ---------------------- Run Detection ----------------------
if st.button("🚀 Run Detection", type="primary"):
    if 'styl_df' not in st.session_state or 'merged_df' not in st.session_state:
        st.error("⚠️ Please load developer_stylometry.csv and merged_dataset.csv before running.")
    else:
        styl_df = st.session_state['styl_df']
        merged_df = st.session_state['merged_df']

        if not code_a or not code_b:
            st.error("⚠️ Please paste both code snippets before running detection.")
        else:
            a = normalize_code(code_a)
            b = normalize_code(code_b)

            # Clone Detection Section
            st.header("🔬 Clone Detection Results")
            
            grams_a = kgrams(a, k=kgram_k)
            grams_b = kgrams(b, k=kgram_k)
            sim = jaccard_sim(grams_a, grams_b)
            
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Jaccard Similarity", f"{sim:.4f}")
            with col_b:
                st.metric("k-gram size", kgram_k)
            with col_c:
                st.metric("Threshold", similarity_threshold)

            sha_a = sha1_fingerprint(a)
            sha_b = sha1_fingerprint(b)
            
            with st.expander("🔐 View SHA-1 Fingerprints"):
                st.code(f"Code A: {sha_a}\nCode B: {sha_b}")

            is_clone = sim >= similarity_threshold
            if is_clone:
                st.success(f"✅ Similarity >= {similarity_threshold}. **Clone detected!**")
            else:
                st.info(f"ℹ️ Similarity below threshold ({similarity_threshold}). **Not a clone.**")

            # Feature Extraction
            feature_columns = [c for c in styl_df.columns if c not in ['login', 'filename', 'owner']]
            feats_a = extract_stylometric_features_exact(a, feature_columns, is_python=is_python_a)
            feats_b = extract_stylometric_features_exact(b, feature_columns, is_python=is_python_b)

            with st.expander("📊 View Extracted Features"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Code A Features:**")
                    st.json(feats_a.to_dict())
                with col2:
                    st.write("**Code B Features:**")
                    st.json(feats_b.to_dict())

            query = (feats_a + feats_b) / 2 if is_clone else None

            # Ensure numeric conversion
            styl_numeric = styl_df[feature_columns].apply(pd.to_numeric, errors='coerce').fillna(0)
            scaler = StandardScaler()
            X = scaler.fit_transform(styl_numeric.values)

            def nearest_dev(query):
                q_scaled = scaler.transform([query.values])
                nn = NearestNeighbors(n_neighbors=3)
                nn.fit(X)
                dists, idxs = nn.kneighbors(q_scaled)
                idxs = idxs[0]; dists = dists[0]
                candidates = styl_df.iloc[idxs].copy()
                candidates['dist'] = dists
                return candidates

            # Developer Identification
            st.header("👨‍💻 Developer Identification")
            
            if query is not None:
                candidates = nearest_dev(query)
                st.subheader("🎯 Most Likely Developer(s)")
            else:
                st.subheader("🎯 Developer Candidates")
                candidates_a = nearest_dev(feats_a)
                candidates_b = nearest_dev(feats_b)
                candidates = pd.concat([candidates_a, candidates_b]).drop_duplicates(subset=['login'])

            # Display developer profiles with avatars
            for idx, (i, row) in enumerate(candidates.iterrows()):
                login = row['login']
                distance = row['dist']
                
                # Get additional details from merged_dataset
                details = merged_df[merged_df['login'] == login]
                
                if not details.empty:
                    detail = details.iloc[0]
                    avatar_url = detail.get('avatar_url', f'https://github.com/{login}.png')
                    name = detail.get('name', login)
                    bio = detail.get('bio', 'No bio available')
                    location = detail.get('location', 'Unknown')
                    public_repos = detail.get('public_repos', 0)
                    followers = detail.get('followers', 0)
                else:
                    avatar_url = f'https://github.com/{login}.png'
                    name = login
                    bio = 'No bio available'
                    location = 'Unknown'
                    public_repos = 0
                    followers = 0
                
                # Determine writing style
                writing_style = classify_writing_style(row)
                style_chars = get_style_characteristics(row)
                
                # Create developer card
                col1, col2 = st.columns([1, 4])
                
                with col1:
                    st.image(avatar_url, width=100)
                
                with col2:
                    st.markdown(f"""
                    <div class="developer-card">
                        <div class="dev-name">🏆 #{idx+1} {name} (@{login})</div>
                        <div style="opacity: 0.9; margin-bottom: 10px;">{bio if bio and bio != 'No bio available' else 'GitHub Developer'}</div>
                        <span class="style-badge">✍️ Writing Style: {writing_style}</span>
                        <div style="margin-top: 10px; display: flex; flex-wrap: wrap; gap: 8px;">
                            {''.join([f'<span class="style-badge" style="background: rgba(255,255,255,0.2); font-size: 11px;">{char}</span>' for char in style_chars])}
                        </div>
                        <div class="dev-stats">
                            <div class="stat-box">
                                <div class="stat-label">Match Score</div>
                                <div class="stat-value">{100 - min(distance * 10, 100):.1f}%</div>
                            </div>
                            <div class="stat-box">
                                <div class="stat-label">📍 Location</div>
                                <div class="stat-value">{location}</div>
                            </div>
                            <div class="stat-box">
                                <div class="stat-label">📚 Repos</div>
                                <div class="stat-value">{public_repos}</div>
                            </div>
                            <div class="stat-box">
                                <div class="stat-label">👥 Followers</div>
                                <div class="stat-value">{followers}</div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")

            # Writing Style Clustering
            st.header("📝 Writing Style Analysis")
            
            # Add writing style classification to dataframe
            styl_df_copy = styl_df.copy()
            styl_df_copy['writing_style'] = styl_df_copy.apply(classify_writing_style, axis=1)
            
            # Add characteristics column for display
            styl_df_copy['characteristics'] = styl_df_copy.apply(
                lambda row: ', '.join(get_style_characteristics(row)), axis=1
            )
            
            # Count styles
            style_counts = styl_df_copy['writing_style'].value_counts()
            
            col1, col2 = st.columns([2, 3])
            
            with col1:
                st.subheader("Writing Style Distribution")
                for style, count in style_counts.items():
                    percentage = (count / len(styl_df_copy)) * 100
                    st.metric(f"{style} Writers", f"{count} ({percentage:.1f}%)")
            
            with col2:
                # Pie chart of writing styles
                fig, ax = plt.subplots(figsize=(8, 6))
                colors = ['#667eea', '#764ba2', '#f093fb']
                ax.pie(style_counts.values, labels=style_counts.index, autopct='%1.1f%%', 
                       colors=colors, startangle=90)
                ax.set_title('Developer Writing Style Distribution', fontsize=14, fontweight='bold')
                st.pyplot(fig)

            # BIRCH Clustering for behavioral patterns
            st.header("🧬 Behavioral Clustering Analysis")
            
            birch = Birch(n_clusters=3)
            labels = birch.fit_predict(styl_numeric.values)
            styl_with_labels = styl_df.copy()
            styl_with_labels['birch_cluster'] = labels
            styl_with_labels['writing_style'] = styl_with_labels.apply(classify_writing_style, axis=1)
            
            with st.expander("📋 View Cluster Details (Sample)"):
                st.dataframe(styl_with_labels.head(20))

            # Find high-confidence matches (>95%)
            high_confidence_devs = candidates[candidates['dist'] < 0.5].copy()  # dist < 0.5 ≈ >95% match
            high_confidence_logins = set(high_confidence_devs['login'].values) if not high_confidence_devs.empty else set()
            
            if high_confidence_logins:
                st.success(f"🎯 Found {len(high_confidence_logins)} developer(s) with >95% match score!")
                
                # Get their cluster assignments
                for login in high_confidence_logins:
                    dev_idx = styl_df[styl_df['login'] == login].index
                    if len(dev_idx) > 0:
                        dev_cluster = labels[dev_idx[0]]
                        dev_style = styl_with_labels.loc[dev_idx[0], 'writing_style']
                        dev_chars = get_style_characteristics(styl_with_labels.loc[dev_idx[0]])
                        chars_text = ', '.join(dev_chars)
                        st.info(f"📍 **{login}** belongs to Cluster **{dev_cluster}** | **{dev_style}** writer | {chars_text}")

            # PCA visualization
            # st.subheader("🎨 PCA Visualization with Matched Developers")
            
            # try:
            #     pca = PCA(n_components=2)
            #     Xp = pca.fit_transform(styl_numeric.values)
                
            #     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
                
            #     # Plot 1: Colored by BIRCH clusters with matched developers highlighted
            #     scatter1 = ax1.scatter(Xp[:,0], Xp[:,1], c=labels, cmap='viridis', alpha=0.4, s=50)
            #     ax1.set_xlabel('Principal Component 1', fontsize=12)
            #     ax1.set_ylabel('Principal Component 2', fontsize=12)
            #     ax1.set_title('Behavioral Clusters with Matched Developers', fontsize=14, fontweight='bold')
            #     plt.colorbar(scatter1, ax=ax1, label='Cluster')
                
            #     # Highlight matched developers
            #     if high_confidence_logins:
            #         for login in high_confidence_logins:
            #             dev_idx = styl_df[styl_df['login'] == login].index
            #             if len(dev_idx) > 0:
            #                 idx = dev_idx[0]
            #                 ax1.scatter(Xp[idx, 0], Xp[idx, 1], c='red', s=300, marker='*', 
            #                            edgecolors='white', linewidths=2, zorder=5, label=f'{login}')
            #         ax1.legend(loc='best', fontsize=10)
                
            #     # Plot 2: Colored by writing style with matched developers highlighted
            #     style_map = {'Verbose': 0, 'Concise': 1, 'Balanced': 2}
            #     style_colors = [style_map[s] for s in styl_with_labels['writing_style']]
            #     scatter2 = ax2.scatter(Xp[:,0], Xp[:,1], c=style_colors, cmap='Set1', alpha=0.4, s=50)
            #     ax2.set_xlabel('Principal Component 1', fontsize=12)
            #     ax2.set_ylabel('Principal Component 2', fontsize=12)
            #     ax2.set_title('Writing Styles with Matched Developers', fontsize=14, fontweight='bold')
            #     cbar = plt.colorbar(scatter2, ax=ax2, ticks=[0, 1, 2])
            #     cbar.set_ticklabels(['Verbose', 'Concise', 'Balanced'])
                
            #     # Highlight matched developers with their writing style
            #     if high_confidence_logins:
            #         for login in high_confidence_logins:
            #             dev_idx = styl_df[styl_df['login'] == login].index
            #             if len(dev_idx) > 0:
            #                 idx = dev_idx[0]
            #                 dev_style = styl_with_labels.loc[idx, 'writing_style']
            #                 marker_map = {'Verbose': 's', 'Concise': '^', 'Balanced': 'o'}
            #                 marker = marker_map.get(dev_style, 'o')
            #                 ax2.scatter(Xp[idx, 0], Xp[idx, 1], c='red', s=300, marker='*',
            #                            edgecolors='white', linewidths=2, zorder=5, 
            #                            label=f'{login} ({dev_style})')
            #         ax2.legend(loc='best', fontsize=10)
                
            #     plt.tight_layout()
            #     st.pyplot(fig)
                
            #     st.info(f"📊 PCA explains {pca.explained_variance_ratio_[0]*100:.1f}% + {pca.explained_variance_ratio_[1]*100:.1f}% = {sum(pca.explained_variance_ratio_)*100:.1f}% of variance")
                
                # Show cluster summary for matched developers
                if high_confidence_logins:
                    st.subheader("📋 Matched Developer Cluster Summary")
                    summary_data = []
                    for login in high_confidence_logins:
                        dev_idx = styl_df[styl_df['login'] == login].index
                        if len(dev_idx) > 0:
                            idx = dev_idx[0]
                            cluster = labels[idx]
                            style = styl_with_labels.loc[idx, 'writing_style']
                            dev_chars = get_style_characteristics(styl_with_labels.loc[idx])
                            
                            # Count other developers in same cluster
                            cluster_size = np.sum(labels == cluster)
                            same_style_in_cluster = np.sum((labels == cluster) & 
                                                           (styl_with_labels['writing_style'] == style))
                            
                            summary_data.append({
                                'Developer': login,
                                'Cluster': cluster,
                                'Writing Style': style,
                                'Characteristics': ', '.join(dev_chars),
                                'Cluster Size': cluster_size,
                                'Same Style in Cluster': same_style_in_cluster
                            })
                    
                    summary_df = pd.DataFrame(summary_data)
                    st.dataframe(summary_df, use_container_width=True)
                
            # except Exception as e:
            #     st.warning(f"⚠️ PCA visualization failed: {e}")

            st.balloons()