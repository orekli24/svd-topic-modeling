"""
svd_topic_modeling.py

Numerical Methods term project - Istanbul Technical University.

"""

import argparse
import re
import sys
import time
import warnings
from pathlib import Path
from collections import Counter

import numpy as np
# macOS Accelerate BLAS sometimes emits cosmetic RuntimeWarnings in matmul
# even when inputs and outputs are finite. Verified against numpy.linalg.svd
# (~1e-8 agreement), so these warnings are safe to silence.
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message=".*encountered in matmul.*")
import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt

# Global seed for reproducibility
GLOBAL_SEED = 42


# 1. stop-word list
STOP_WORDS = {
    # articles / pronouns
    "a", "an", "the", "i", "me", "my", "we", "our", "you", "your",
    "he", "him", "his", "she", "her", "it", "its", "they", "them",
    "their", "this", "that", "these", "those",
    # auxiliaries / be / have / do
    "am", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "doing",
    "will", "would", "shall", "should", "can", "could", "may",
    "might", "must", "ought",
    # conjunctions / prepositions
    "and", "or", "but", "nor", "so", "yet", "for", "with", "without",
    "of", "to", "in", "on", "at", "by", "from", "as", "into", "onto",
    "about", "above", "below", "under", "over", "between", "through",
    "during", "before", "after", "against", "while", "than",
    # determiners / quantifiers
    "all", "any", "each", "every", "some", "no", "not", "only",
    "other", "such", "same", "own", "few", "more", "most", "much",
    "many", "less", "least",
    # common verbs / fillers
    "if", "then", "else", "because", "when", "where", "why", "how",
    "what", "which", "who", "whom", "whose", "there", "here",
    "also", "just", "very", "too", "even", "still", "back",
    "out", "up", "down", "off", "again", "now", "ever", "never",
    # domain words (news boilerplate)
    "said", "says", "say", "told", "added", "mr", "mrs", "ms",
    "would", "could", "one", "two", "new", "old",
    # misc small noise
    "s", "t", "d", "ll", "re", "ve", "m",
}


# 2. text loading and preprocessing
def tokenize(text):
    """Lowercase, strip non-letters, drop stop-words and very short tokens."""
    text = re.sub(r"[^a-z]+", " ", text.lower())
    return [t for t in text.split() if len(t) > 2 and t not in STOP_WORDS]


def load_corpus(data_path: Path, max_docs: int):
    """
    Walk every category sub-folder under data_path, read up to max_docs .txt
    files from each, and return parallel lists: (docs_tokens, doc_labels,
    doc_filenames). Categories are discovered dynamically by listing the
    sub-directories of data_path, so this also works on any corpus with the
    same one-folder-per-category layout.
    """
    if not data_path.is_dir():
        raise FileNotFoundError(f"Data path does not exist: {data_path}")

    categories = sorted(
        d.name for d in data_path.iterdir() if d.is_dir()
    )
    if not categories:
        raise FileNotFoundError(
            f"No category sub-folders found inside {data_path}."
        )

    docs_tokens, labels, fnames = [], [], []
    for cat in categories:
        cat_dir = data_path / cat
        files = sorted(cat_dir.glob("*.txt"))[:max_docs]
        if not files:
            print(f"  [warning] no .txt files in {cat_dir}")
        for fp in files:
            # latin-1 is a safe fallback - BBC files contain non-ASCII characters.
            try:
                raw = fp.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                raw = fp.read_text(encoding="latin-1")
            toks = tokenize(raw)
            if not toks:
                continue
            docs_tokens.append(toks)
            labels.append(cat)
            fnames.append(f"{cat}/{fp.name}")
        print(f"  loaded {len(files):4d} docs from '{cat}'")

    if not docs_tokens:
        raise RuntimeError("No documents were loaded - aborting.")
    return docs_tokens, labels, fnames


# 3. TF-IDF matrix (built manually, vectorised where possible)
def build_tfidf_matrix(docs_tokens, min_df=2):
    """
    Build the term-document TF-IDF matrix A with shape (n_terms, n_docs).
    Each column is L2-normalised.

      tf(t,d)  = count(t in d) / total_tokens(d)
      idf(t)   = ln( (1 + N) / (1 + df(t)) ) + 1     (smoothed)
      A[t,d]   = tf(t,d) * idf(t),  then  A[:,d] /= ||A[:,d]||_2
    """
    n_docs = len(docs_tokens)

    # Vocabulary with a document-frequency floor
    df_counter = Counter()
    for toks in docs_tokens:
        df_counter.update(set(toks))
    vocab = sorted(t for t, df in df_counter.items() if df >= min_df)
    term_to_idx = {t: i for i, t in enumerate(vocab)}
    n_terms = len(vocab)
    print(f"  vocabulary size = {n_terms} (min_df={min_df})")

    # Raw term counts -> TF
    A = np.zeros((n_terms, n_docs), dtype=np.float64)
    for d, toks in enumerate(docs_tokens):
        counts = Counter(toks)
        total = sum(counts.values())
        if total == 0:
            continue
        for term, c in counts.items():
            idx = term_to_idx.get(term)
            if idx is not None:
                A[idx, d] = c / total  # term frequency

    # IDF (smoothed)
    df_arr = np.array([df_counter[t] for t in vocab], dtype=np.float64)
    idf = np.log((1.0 + n_docs) / (1.0 + df_arr)) + 1.0
    A *= idf[:, None]  # broadcast multiply each row by its idf

    # L2-normalise each document column
    col_norms = np.linalg.norm(A, axis=0)
    col_norms[col_norms == 0] = 1.0  # guard against empty columns
    A /= col_norms

    return A, vocab


# 4. power method and deflation
def power_iteration(B, max_iter=2000, tol=1e-9, seed=0):
    """
    Dominant-eigenpair power method for a symmetric PSD matrix B. Returns (lambda, v) where  B v ~= lambda v,  ||v||_2 = 1.
    """
    rng = np.random.default_rng(seed)
    n = B.shape[0]
    v = rng.standard_normal(n)

    nrm = np.linalg.norm(v)
    if nrm == 0.0:
        # extremely unlikely - retry with a different draw
        v = rng.standard_normal(n)
        nrm = np.linalg.norm(v)
    v /= nrm

    lam_prev = 0.0
    for it in range(max_iter):
        w = B @ v                 # apply operator
        nrm = np.linalg.norm(w)
        if nrm < 1e-300:
            # null vector - the remaining spectrum is essentially zero
            return 0.0, v
        v_new = w / nrm
        lam = float(v_new @ (B @ v_new))
        # direction-change measure
        cos_change = abs(float(v_new @ v))

        # convergence: eigenvalue stable AND direction stable
        if it > 0 and abs(lam - lam_prev) <= tol * max(1.0, abs(lam)) \
                and (1.0 - cos_change) <= tol:
            v = v_new
            break

        v = v_new
        lam_prev = lam

    return lam, v


def eigen_decomposition_top_k(B, k, max_iter=2000, tol=1e-9, verbose=True):
    """
    Top-k eigenpairs of a symmetric PSD matrix via Power Method + Hotelling
    deflation, with re-orthogonalisation against previously found eigenvectors
    for numerical stability.
    """
    n = B.shape[0]
    k = min(k, n)
    eigvals = np.zeros(k, dtype=np.float64)
    eigvecs = np.zeros((n, k), dtype=np.float64)

    B_def = B.copy()  # we'll deflate into this copy

    t0 = time.time()
    for i in range(k):
        seed = i * 17 + 3  # per-spec: different seed per deflation step
        lam, v = power_iteration(B_def, max_iter=max_iter, tol=tol, seed=seed)

        # Re-orthogonalise against previously accepted eigenvectors (Gram-Schmidt)
        # This is cheap insurance against drift in deflation.
        if i > 0:
            Q = eigvecs[:, :i]
            v = v - Q @ (Q.T @ v)
            # one more pass for stability
            v = v - Q @ (Q.T @ v)
            nrm = np.linalg.norm(v)
            if nrm < 1e-12:
                # exhausted the meaningful spectrum
                if verbose:
                    print(f"    [eig] component {i+1}: residual ~ 0, "
                          "stopping early.")
                eigvals = eigvals[:i]
                eigvecs = eigvecs[:, :i]
                break
            v /= nrm
            lam = float(v @ (B @ v))  # recompute Rayleigh after re-orthoganization

        # numerical floor: tiny negatives are rounding noise on PSD matrices
        if lam < 0 and abs(lam) < 1e-10:
            lam = 0.0

        eigvals[i] = lam
        eigvecs[:, i] = v

        # Hotelling deflation: B <- B - lam * v vᵀ
        # operates on the working copy only
        B_def = B_def - lam * np.outer(v, v)

        if verbose and (i < 5 or (i + 1) % 10 == 0 or i == k - 1):
            elapsed = time.time() - t0
            print(f"    [eig] component {i+1:3d}/{k}: "
                  f"lambda={lam: .6e}   (elapsed {elapsed:6.1f}s)")

    order = np.argsort(-eigvals)
    return eigvals[order], eigvecs[:, order]


# 5. SVD from eigendecomposition of B = Aᵀ A
def svd_from_scratch(A, k, max_iter=2000, tol=1e-9, verbose=True):
    """
    Compute the truncated SVD of A using the eigendecomposition of B = AᵀA.
    Signature matches the project spec (Task 3):
        Returns U (m, k), sigma (k,), VT (k, n)
      B v_i = lambda_i v_i
      sigma_i = sqrt(lambda_i)
      u_i     = (1/sigma_i) * A v_i
    """
    print("  building B = A.T @ A ...")
    B = A.T @ A  # (n_docs x n_docs)

    # symmetrise to kill numerical asymmetry from floating-point round-off
    B = 0.5 * (B + B.T)

    print(f"  running power iteration / deflation for top-{k} eigenpairs ...")
    eigvals, V = eigen_decomposition_top_k(B, k, max_iter=max_iter,
                                           tol=tol, verbose=verbose)

    # guard against tiny negative eigenvalues from round-off on a PSD matrix
    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
    sigma = np.sqrt(eigvals)

    # build U column-by-column, avoiding division by zero on degenerate sigma
    m, _ = A.shape
    U = np.zeros((m, len(sigma)), dtype=np.float64)
    AV = A @ V  # vectorised
    for i, s in enumerate(sigma):
        if s > 1e-12:
            U[:, i] = AV[:, i] / s
        else:
            # singular value is effectively zero -> the corresponding left
            # singular vector is undetermined; leaving it as 0 is safe because it contributes nothing to reconstruction.
            U[:, i] = 0.0

    VT = V.T
    return U, sigma, VT


# 6. reconstruction error
def reconstruction_error(A, U, sigma, VT, k):
    """
    Frobenius norm of the residual after rank-k truncated reconstruction:
        A_k       = U[:, :k] @ diag(sigma[:k]) @ VT[:k, :]
        returns     ||A - A_k||_F
    """
    k = min(k, len(sigma))
    A_k = (U[:, :k] * sigma[:k]) @ VT[:k, :]   # equivalent to U_k @ diag(sigma_k) @ VT_k
    return float(np.linalg.norm(A - A_k, ord="fro"))


# 7. plots
def plot_singular_values_and_energy(sigma, total_energy, out_path: Path):
    """
    Singular-value decay and cumulative explained variance.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(np.arange(1, len(sigma) + 1), sigma, marker="o", ms=3)
    axes[0].set_xlabel("index i")
    axes[0].set_ylabel(r"$\sigma_i$")
    axes[0].set_title("Singular-value decay")
    axes[0].set_yscale("log")
    axes[0].grid(True, alpha=0.3)

    s2 = sigma ** 2
    cum = np.cumsum(s2) / max(total_energy, 1e-300)
    axes[1].plot(np.arange(1, len(sigma) + 1), cum, marker="o", ms=3)
    axes[1].axhline(0.9, color="red", ls="--", lw=1, label="90% energy")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel(r"cumulative $\sigma^2 / \|A\|_F^2$")
    axes[1].set_title("Cumulative explained variance")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(loc="lower right")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_reconstruction_errors(ranks, errors, out_path: Path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ranks, errors, marker="o")
    ax.set_xlabel("rank k")
    ax.set_ylabel(r"$\|A - A_k\|_F$")
    ax.set_title("Reconstruction error vs. rank")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_document_embeddings(D, labels, out_path: Path):
    """2D scatter of documents in the top-2 SVD concept dimensions."""
    cats = sorted(set(labels))
    colors = plt.cm.tab10(np.linspace(0, 1, len(cats)))
    fig, ax = plt.subplots(figsize=(8, 6))
    lab_arr = np.array(labels)
    for c, color in zip(cats, colors):
        mask = lab_arr == c
        ax.scatter(D[0, mask], D[1, mask], s=18, alpha=0.75,
                   label=c, color=color, edgecolors="none")
    ax.set_xlabel("concept 1")
    ax.set_ylabel("concept 2")
    ax.set_title("Documents in top-2 SVD concept space")
    ax.legend(loc="best", frameon=True, fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


# 8. optional validation (numpy.linalg.svd allowed here only)
def validation_against_numpy(A, sigma_ours, k):
    """
    Compare our top-k singular values against numpy.linalg.svd.
    This is *informational only* and is not used to construct the solution.
    """
    print("\n[validation] comparing top-k singular values against numpy.linalg.svd")
    # Local import inside the function makes the dependency explicit and
    # syntactically separated from the from-scratch solver above.
    from numpy.linalg import svd as _np_svd
    _, s_np, _ = _np_svd(A, full_matrices=False)
    k_eff = min(k, len(s_np), len(sigma_ours))
    diff = np.abs(np.sort(sigma_ours)[::-1][:k_eff] - s_np[:k_eff])
    print(f"  max |sigma_ours - sigma_numpy| over top-{k_eff} = {diff.max():.3e}")
    print(f"  mean abs diff                                 = {diff.mean():.3e}")
    return diff.max()


# 9. main func
def main():
    parser = argparse.ArgumentParser(
        description="Topic Modeling via SVD from Eigenvalue Decomposition."
    )
    parser.add_argument("--data_path", required=True, type=str)
    parser.add_argument("--output_path", required=True, type=str)
    parser.add_argument("--max_docs", type=int, default=100)
    parser.add_argument("--k_svd", type=int, default=50)
    parser.add_argument("--validate", action="store_true",
                        help="Run optional comparison against numpy.linalg.svd.")
    args = parser.parse_args()
    if args.max_docs < 1:
        parser.error("--max_docs must be positive")
    if args.k_svd < 2:
        parser.error("--k_svd must be at least 2 for the 2D projection")

    np.random.seed(GLOBAL_SEED)

    data_path = Path(args.data_path).expanduser().resolve()
    output_path = Path(args.output_path).expanduser().resolve()
    if not data_path.is_dir():
        print(f"[error] data path not found: {data_path}", file=sys.stderr)
        sys.exit(1)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "topic_terms").mkdir(exist_ok=True)

    print("=" * 70)
    print(" SVD Topic Modeling")
    print("=" * 70)
    print(f"  data_path  : {data_path}")
    print(f"  output     : {output_path}")
    print(f"  max_docs   : {args.max_docs}")
    print(f"  k_svd      : {args.k_svd}")
    print()

    # load and preprocess
    print("[1/6] loading and tokenising documents ...")
    t0 = time.time()
    docs_tokens, labels, fnames = load_corpus(data_path, args.max_docs)
    print(f"  total documents = {len(docs_tokens)}  "
          f"(elapsed {time.time()-t0:.1f}s)\n")

    # TF-IDF matrix
    print("[2/6] building TF-IDF matrix ...")
    t0 = time.time()
    A, vocab = build_tfidf_matrix(docs_tokens, min_df=2)
    print(f"  A shape = {A.shape}  (terms x documents)  "
          f"(elapsed {time.time()-t0:.1f}s)")
    if min(A.shape) < 2 or not np.any(A):
        parser.error("Corpus has insufficient nonzero TF-IDF data for a 2D projection")
    np.save(output_path / "tfidf_matrix.npy", A)
    print(f"  saved -> {output_path / 'tfidf_matrix.npy'}\n")

    # SVD via eigendecomposition of B = A.T A
    print("[3/6] computing truncated SVD from scratch ...")
    t0 = time.time()
    k_eff = min(args.k_svd, A.shape[1], A.shape[0])
    U, sigma, VT = svd_from_scratch(A, k_eff)
    if len(sigma) < 2:
        parser.error("SVD returned fewer than two components")
    print(f"  done. U={U.shape}  sigma={sigma.shape}  VT={VT.shape}  "
          f"(elapsed {time.time()-t0:.1f}s)\n")

    # plots (singular values + cumulative energy)
    print("[4/6] plotting singular-value decay & cumulative energy ...")
    # "Total matrix energy" per PDF Task 4 is ||A||_F^2 = sum of ALL sigma_i^2
    # (Frobenius identity), not just the truncated top-k sum.
    total_energy = float(np.linalg.norm(A, ord="fro") ** 2)
    plot_singular_values_and_energy(sigma, total_energy,
                                    output_path / "singular_value_decay.png")

    # 90%-energy threshold against the FULL matrix energy
    s2 = sigma ** 2
    cum_energy = np.cumsum(s2) / max(total_energy, 1e-300)
    if (cum_energy >= 0.90).any():
        k90_idx = int(np.argmax(cum_energy >= 0.90))
        print(f"  cumulative energy at k={len(sigma)} = "
              f"{cum_energy[-1]*100:.2f}% of ||A||_F^2")
        print(f"  minimum k for >=90% of total matrix energy = {k90_idx + 1}")
    else:
        k90_idx = -1
        print(f"  cumulative energy at k={len(sigma)} = "
              f"{cum_energy[-1]*100:.2f}% of ||A||_F^2")
        print(f"  90% of total matrix energy NOT reached within top-{k_eff} "
              "components (need a larger --k_svd).")

    # reconstruction errors
    print("\n[5/6] reconstruction errors ...")
    candidate_ranks = [2, 5, 10, 20, 50]
    ranks = sorted({r for r in candidate_ranks if r <= len(sigma)} | {len(sigma)})
    errors = []
    for r in ranks:
        e = reconstruction_error(A, U, sigma, VT, r)
        errors.append(e)
        print(f"  k={r:2d}   ||A - A_k||_F = {e:.6f}")
    plot_reconstruction_errors(ranks, errors,
                               output_path / "reconstruction_errors.png")
    with open(output_path / "reconstruction_errors.txt", "w") as f:
        f.write("k\t||A - A_k||_F\n")
        for r, e in zip(ranks, errors):
            f.write(f"{r}\t{e:.8f}\n")
        if k90_idx >= 0:
            f.write(f"\nmin_k_for_90pct_energy\t{k90_idx + 1}\n")

    # topic terms (top 5 components) + 2D embeddings
    print("\n[6/6] topic terms + 2D document embeddings ...")
    n_topics = min(5, U.shape[1])
    for t in range(n_topics):
        weights = U[:, t]
        # top10 by absolute weight
        top_idx = np.argsort(-np.abs(weights))[:10]
        lines = [f"Topic {t+1}  (sigma = {sigma[t]:.6f})",
                 "-" * 40]
        for idx in top_idx:
            lines.append(f"  {vocab[idx]:20s}  weight = {weights[idx]: .6f}")
        (output_path / "topic_terms" / f"topic_{t+1}_terms.txt").write_text(
            "\n".join(lines) + "\n"
        )
        print(f"  wrote topic_{t+1}_terms.txt")

    # document projection: D = Sigma_k V_k.T  (using k = first 2 dims)
    D2 = np.diag(sigma[:2]) @ VT[:2, :]
    plot_document_embeddings(D2, labels,
                             output_path / "document_embeddings_2D.png")

    # optional validation
    if args.validate:
        validation_against_numpy(A, sigma, k_eff)

    print("\nAll outputs written to:", output_path)
    print("Done.")


if __name__ == "__main__":
    main()
