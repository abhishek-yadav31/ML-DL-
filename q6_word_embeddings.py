"""
Assignment 2 - Q6: Word Embedding Generation Using Neural Networks
------------------------------------------------------------------
Prepares a structured multi-topic document corpus, preprocesses text
(tokenization + stopword removal), builds a vocabulary, designs and trains
a two-layer Skip-gram Word2Vec neural network from scratch in NumPy,
extracts word embeddings, computes cosine similarity for similar-word lookup,
and visualizes embeddings in 2D using PCA and t-SNE.
"""

import os
from pathlib import Path
import re
import tempfile
from collections import Counter
import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


BASE_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BASE_DIR / "data" / "q6_corpus.txt"
OUTPUT_DIR = BASE_DIR / "outputs"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "during", "for",
    "from", "has", "have", "in", "into", "is", "it", "its", "of", "on", "or",
    "that", "the", "their", "them", "they", "this", "to", "using", "via",
    "very", "while", "with",
}


def create_corpus_if_missing(corpus_path: Path) -> None:
    """Create a multi-domain document corpus covering four semantic topics."""
    if corpus_path.exists():
        return

    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    documents = [
        # Domain 1: Machine Learning & Neural Networks
        "Neural networks learn useful feature representations from training datasets.",
        "Deep learning models optimize weights using gradient descent during training.",
        "Gradient descent minimizes the loss function across neural network layers.",
        "A well trained model achieves high prediction accuracy on unseen datasets.",
        "Machine learning algorithms discover patterns and weights inside data.",
        "Neural network training adjusts layer weights to reduce prediction loss.",
        "Supervised learning models compute loss and gradient updates on every epoch.",
        "Accurate machine learning algorithms require clean training datasets.",
        "Hidden layers in neural networks extract dense vector representations.",
        # Domain 2: Fruits & Food
        "Fresh apples and sweet bananas make a delicious morning fruit salad.",
        "Ripe mangoes and juicy oranges provide natural vitamins and sweet flavor.",
        "Sweet fruit juice uses fresh oranges, apples, and ripe mangoes.",
        "Bananas and apples are healthy fruits packed with fiber and vitamins.",
        "Fresh mango juice tastes sweet and refreshing on warm days.",
        "A colorful fruit salad mixes sliced banana, orange, apple, and mango.",
        "Sweet ripe oranges and fresh apples are popular healthy snacks.",
        "Natural vitamin rich fruits include sweet mango, orange, and banana.",
        "Fresh fruit juice blends sweet orange and ripe apple together.",
        # Domain 3: Animals & Wildlife
        "Wild lions and fierce tigers hunt prey across the dense forest.",
        "Friendly dogs and playful cats love to run in the green park.",
        "The wild tiger stalks through the quiet forest before the hunt.",
        "Domestic cats and loyal dogs are popular household pets.",
        "Powerful lions roam the wild plains and hunt in packs.",
        "Fast dogs chase balls and run beside playful cats outdoors.",
        "Forest wildlife includes wild tigers, strong lions, and agile deer.",
        "A loyal dog and a gentle cat sleep peacefully at home.",
        "Wild predators such as lions and tigers hunt in natural habitats.",
        # Domain 4: Programming & Software Engineering
        "Developers write clean python code to build reliable software programs.",
        "A python script defines reusable functions and clear variables.",
        "Software engineers debug code and test every function before release.",
        "Clean python programs use modular functions and descriptive variables.",
        "Good developers write maintainable software code and clear documentation.",
        "Debugging a python script helps fix errors in complex functions.",
        "Software developers test program logic and optimize python scripts.",
        "Writing clean code requires well structured functions and typed variables.",
        "Modern software engineering relies on python scripts and automated tests.",
    ]
    corpus_path.write_text("\n".join(documents) + "\n", encoding="utf-8")


def preprocess_corpus(documents: list[str]) -> tuple[list[list[str]], int]:
    """Tokenize documents, lowercase, strip punctuation, and remove stopwords."""
    raw_token_count = 0
    tokenized_docs: list[list[str]] = []

    for doc in documents:
        raw_tokens = re.findall(r"[a-zA-Z]+", doc.lower())
        raw_token_count += len(raw_tokens)
        filtered = [tok for tok in raw_tokens if tok not in STOPWORDS and len(tok) > 1]
        if filtered:
            tokenized_docs.append(filtered)

    return tokenized_docs, raw_token_count


def build_vocabulary(
    tokenized_docs: list[list[str]], min_count: int = 2
) -> tuple[dict[str, int], dict[int, str], Counter, list[list[int]]]:
    """Build vocabulary mappings (word2idx, idx2word) and encoded corpus."""
    counts = Counter(tok for doc in tokenized_docs for tok in doc)
    vocab_words = sorted([w for w, c in counts.items() if c >= min_count])
    word2idx = {w: idx for idx, w in enumerate(vocab_words)}
    idx2word = {idx: w for w, idx in word2idx.items()}

    encoded_docs: list[list[int]] = []
    for doc in tokenized_docs:
        encoded = [word2idx[w] for w in doc if w in word2idx]
        if len(encoded) >= 2:
            encoded_docs.append(encoded)

    return word2idx, idx2word, counts, encoded_docs


def generate_skipgram_pairs(encoded_docs: list[list[int]], window_size: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Generate (center_word_idx, context_word_idx) training pairs for Skip-gram."""
    centers: list[int] = []
    contexts: list[int] = []
    for doc in encoded_docs:
        n = len(doc)
        for i, center_id in enumerate(doc):
            left = max(0, i - window_size)
            right = min(n, i + window_size + 1)
            for j in range(left, right):
                if i != j:
                    centers.append(center_id)
                    contexts.append(doc[j])
    return np.array(centers, dtype=np.int64), np.array(contexts, dtype=np.int64)


class SkipGramWord2Vec:
    """
    Two-layer neural network implementing Word2Vec Skip-gram:
      - Input layer  : Center word index (equivalent to one-hot vector of size V)
      - Hidden layer : Embedding matrix W1 of shape (V, embedding_dim)
      - Output layer : Context projection matrix W2 of shape (embedding_dim, V) + Softmax
    """

    def __init__(self, vocab_size: int, embedding_dim: int = 24, seed: int = 42) -> None:
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        rng = np.random.default_rng(seed)
        # Small Xavier-like initialization
        scale = 1.0 / np.sqrt(embedding_dim)
        self.W1 = rng.normal(0.0, scale, size=(vocab_size, embedding_dim))
        self.W2 = rng.normal(0.0, scale, size=(embedding_dim, vocab_size))

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def fit(
        self,
        centers: np.ndarray,
        contexts: np.ndarray,
        epochs: int = 400,
        lr: float = 0.08,
        batch_size: int = 64,
        seed: int = 42,
    ) -> list[float]:
        """Train Skip-gram model via mini-batch gradient descent with linear LR decay."""
        rng = np.random.default_rng(seed)
        n_pairs = len(centers)
        loss_history: list[float] = []

        for epoch in range(1, epochs + 1):
            perm = rng.permutation(n_pairs)
            c_shuf = centers[perm]
            y_shuf = contexts[perm]
            current_lr = lr * (1.0 - 0.7 * (epoch - 1) / max(1, epochs - 1))

            epoch_loss = 0.0
            for start in range(0, n_pairs, batch_size):
                end = min(start + batch_size, n_pairs)
                b_centers = c_shuf[start:end]
                b_contexts = y_shuf[start:end]
                m = len(b_centers)

                # Forward pass: H = W1[b_centers], logits = H @ W2
                H = self.W1[b_centers]                   # (m, d)
                logits = H @ self.W2                     # (m, V)
                probs = self._softmax(logits)            # (m, V)

                # Cross-entropy loss
                target_probs = np.clip(probs[np.arange(m), b_contexts], 1e-12, 1.0)
                epoch_loss += float(-np.sum(np.log(target_probs)))

                # Backward pass
                d_logits = probs
                d_logits[np.arange(m), b_contexts] -= 1.0
                d_logits /= m                            # (m, V)

                d_W2 = H.T @ d_logits                    # (d, V)
                d_H = d_logits @ self.W2.T               # (m, d)

                self.W2 -= current_lr * d_W2
                np.add.at(self.W1, b_centers, -current_lr * d_H)

            loss_history.append(epoch_loss / n_pairs)

        return loss_history

    def get_embeddings(self) -> np.ndarray:
        """Return learned word embedding matrix of shape (V, embedding_dim)."""
        return self.W1.copy()


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity matrix for all vocabulary vectors."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    normalized = embeddings / norms
    return normalized @ normalized.T


def find_similar_words(
    query_word: str,
    word2idx: dict[str, int],
    idx2word: dict[int, str],
    sim_matrix: np.ndarray,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Return top-k most similar words to query_word using cosine similarity."""
    q_idx = word2idx[query_word]
    sims = sim_matrix[q_idx]
    ranked = np.argsort(sims)[::-1]
    results: list[tuple[str, float]] = []
    for idx in ranked:
        if idx == q_idx:
            continue
        results.append((idx2word[int(idx)], float(sims[idx])))
        if len(results) >= top_k:
            break
    return results


def plot_training_loss(loss_history: list[float], save_path: Path) -> None:
    """Plot Skip-gram cross-entropy loss across training epochs."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(loss_history) + 1), loss_history, color="#1f77b4", linewidth=2.2)
    ax.set_title("Q6: Word2Vec (Skip-gram) Training Loss Curve", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Cross-Entropy Loss")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def assign_topic(word: str) -> str:
    """Assign semantic topic label purely for coloring words in the visualization."""
    ml_words = {
        "neural", "networks", "network", "learn", "feature", "representations",
        "training", "datasets", "dataset", "deep", "learning", "models", "model",
        "weights", "gradient", "descent", "loss", "prediction", "accuracy",
        "machine", "algorithms", "layer", "layers", "epoch", "data", "vector",
    }
    fruit_words = {
        "fresh", "apples", "apple", "sweet", "bananas", "banana", "fruit",
        "fruits", "salad", "ripe", "mangoes", "mango", "juicy", "oranges",
        "orange", "natural", "vitamins", "vitamin", "juice", "healthy",
    }
    animal_words = {
        "wild", "lions", "lion", "tigers", "tiger", "hunt", "forest", "dogs",
        "dog", "playful", "cats", "cat", "run", "loyal", "pets", "green",
    }
    code_words = {
        "developers", "write", "clean", "python", "code", "software",
        "programs", "program", "script", "scripts", "functions", "function",
        "variables", "debug", "test", "tests", "engineering",
    }
    if word in ml_words:
        return "ML / Neural Nets"
    if word in fruit_words:
        return "Fruits & Food"
    if word in animal_words:
        return "Animals & Nature"
    if word in code_words:
        return "Python / Software"
    return "General"


def plot_embeddings_2d(
    embeddings: np.ndarray,
    idx2word: dict[int, str],
    save_path: Path,
) -> None:
    """Visualize learned word embeddings in 2D using PCA and t-SNE."""
    words = [idx2word[i] for i in range(len(idx2word))]
    topics = [assign_topic(w) for w in words]

    # Normalize embeddings before projection so directional similarity drives layout
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    emb_norm = embeddings / np.where(norms > 0, norms, 1.0)

    pca = PCA(n_components=2, random_state=42)
    coords_pca = pca.fit_transform(emb_norm)

    perplexity = max(5, min(10, len(words) // 5))
    tsne = TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto", random_state=42)
    coords_tsne = tsne.fit_transform(emb_norm)

    palette = {
        "ML / Neural Nets": "#1f77b4",
        "Fruits & Food": "#2ca02c",
        "Animals & Nature": "#d62728",
        "Python / Software": "#9467bd",
        "General": "#7f7f7f",
    }

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    panels = [
        (axes[0], coords_pca, f"PCA Projection (Var: {pca.explained_variance_ratio_.sum() * 100:.1f}%)"),
        (axes[1], coords_tsne, f"t-SNE Projection (perplexity={perplexity})"),
    ]

    for ax, coords, title in panels:
        for topic_name, color in palette.items():
            indices = [i for i, t in enumerate(topics) if t == topic_name]
            if not indices:
                continue
            ax.scatter(
                coords[indices, 0],
                coords[indices, 1],
                c=color,
                label=topic_name,
                s=70,
                alpha=0.85,
                edgecolors="white",
                linewidth=0.6,
            )
        for i, word in enumerate(words):
            ax.annotate(
                word,
                (coords[i, 0], coords[i, 1]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=8,
                alpha=0.9,
            )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Dimension 1")
        ax.set_ylabel("Dimension 2")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8.5)

    fig.suptitle("Q6: 2D Visualization of Learned Word2Vec Embeddings", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    create_corpus_if_missing(CORPUS_PATH)

    # 1. Load document corpus
    documents = [line.strip() for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    print("=" * 74)
    print("Q6: WORD EMBEDDING GENERATION USING NEURAL NETWORKS (WORD2VEC)")
    print("=" * 74)
    print(f"Corpus path           : {CORPUS_PATH}")
    print(f"Total documents       : {len(documents)}")

    # 2. Text preprocessing (tokenization + stopword removal)
    tokenized_docs, raw_token_count = preprocess_corpus(documents)
    cleaned_token_count = sum(len(d) for d in tokenized_docs)
    print(f"Raw tokens            : {raw_token_count}")
    print(f"Tokens after cleaning : {cleaned_token_count} (removed {raw_token_count - cleaned_token_count} stopwords/short tokens)")
    print(f"Sample doc 1 (raw)    : {documents[0]}")
    print(f"Sample doc 1 (tokens) : {tokenized_docs[0]}")

    # 3. Build vocabulary
    word2idx, idx2word, counts, encoded_docs = build_vocabulary(tokenized_docs, min_count=2)
    vocab_size = len(word2idx)
    print(f"\nVocabulary size (freq >= 2): {vocab_size} unique words")
    top_10 = counts.most_common(10)
    print(f"Top 10 frequent words : {top_10}")

    # 4 & 5. Design and train Skip-gram Word2Vec neural network
    window_size = 2
    embedding_dim = 24
    epochs = 400
    centers, contexts = generate_skipgram_pairs(encoded_docs, window_size=window_size)
    print(f"\nSkip-gram window size : {window_size}")
    print(f"Training pairs        : {len(centers)}")
    print(f"NN Architecture       : Input(V={vocab_size}) -> Embedding(d={embedding_dim}) -> Softmax(V={vocab_size})")

    model = SkipGramWord2Vec(vocab_size=vocab_size, embedding_dim=embedding_dim, seed=42)
    loss_history = model.fit(centers, contexts, epochs=epochs, lr=0.08, batch_size=64, seed=42)
    print(f"Training completed    : Initial loss = {loss_history[0]:.4f} -> Final loss = {loss_history[-1]:.4f}")

    # 6 & 7. Generate and display embedding vectors for selected words
    embeddings = model.get_embeddings()
    selected_words = ["neural", "gradient", "apple", "orange", "lions", "dogs", "python", "code"]
    selected_words = [w for w in selected_words if w in word2idx]

    print("\n" + "-" * 74)
    print("TASK 7: LEARNED EMBEDDING VECTORS FOR SELECTED WORDS (first 8 dims shown)")
    print("-" * 74)
    vec_rows = []
    for word in selected_words:
        vec = embeddings[word2idx[word]]
        row = {"Word": word, "L2_Norm": round(float(np.linalg.norm(vec)), 4)}
        for d_i in range(8):
            row[f"d{d_i}"] = round(float(vec[d_i]), 4)
        vec_rows.append(row)
    print(pd.DataFrame(vec_rows).to_string(index=False))

    # 8. Identify similar words using cosine similarity
    sim_matrix = cosine_similarity_matrix(embeddings)
    query_words = ["neural", "apple", "lions", "dogs", "python", "datasets"]
    query_words = [w for w in query_words if w in word2idx]

    print("\n" + "-" * 74)
    print("TASK 8: MOST SIMILAR WORDS VIA COSINE SIMILARITY")
    print("-" * 74)
    for qw in query_words:
        neighbors = find_similar_words(qw, word2idx, idx2word, sim_matrix, top_k=5)
        formatted = ", ".join([f"{w} ({score:.4f})" for w, score in neighbors])
        print(f"  {qw:<10} -> {formatted}")

    # 9. Visualize embeddings (PCA & t-SNE) + training loss curve
    loss_plot_path = OUTPUT_DIR / "q6_training_loss.png"
    emb_plot_path = OUTPUT_DIR / "q6_word_embeddings.png"

    plot_training_loss(loss_history, loss_plot_path)
    plot_embeddings_2d(embeddings, idx2word, emb_plot_path)

    print("\nSaved visualizations:")
    print(f"  - {loss_plot_path}")
    print(f"  - {emb_plot_path}")


if __name__ == "__main__":
    main()
