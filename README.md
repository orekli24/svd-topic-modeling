# SVD Topic Modeling

**A from-scratch implementation of truncated Singular Value Decomposition (SVD) for Latent Semantic Analysis (LSA).**

A Numerical Methods in Computational Engineering (BBF202E) term project at Istanbul Technical University. The project explores how numerical linear algebra can uncover latent semantic structure in text, without calling a library SVD or eigensolver to construct the decomposition.

## Results at a glance

| Metric | BBC News experiment |
| --- | ---: |
| Documents / categories | 500 / 5 |
| TF-IDF matrix | 6,923 × 500 |
| Computed singular values | 50 |
| Maximum absolute difference from NumPy SVD | 8.05 × 10⁻⁸ |
| Frobenius energy retained at rank 50 | 29.60% |

The original experiment used 100 articles from each of five BBC News categories. The first two latent dimensions separate sport and entertainment relatively well; business and politics overlap. These are exploratory embeddings, not classification accuracy scores.

![Document embeddings in the first two SVD dimensions](results/document_embeddings_2D.png)

## Method

1. Tokenize documents, remove stop words and filter rare terms.
2. Construct and L2-normalize the term-document TF-IDF matrix manually using NumPy.
3. Form the smaller Gram matrix $B=A^T A$. For the BBC experiment, this is a 500 × 500 matrix rather than a 6,923 × 6,923 matrix.
4. Compute the leading eigenpairs of $B$ using **Power Iteration**, **Hotelling deflation** and two passes of **Gram–Schmidt re-orthogonalization**.
5. Recover singular values $\sigma_i=\sqrt{\lambda_i}$ and left singular vectors $u_i=Av_i/\sigma_i$.
6. Analyze truncated reconstruction error, cumulative Frobenius energy, topic terms and 2D document embeddings.

The optional `--validate` flag compares the result against `numpy.linalg.svd`. That reference decomposition is not used by the solver.

![Singular value decay and cumulative matrix energy](results/singular_value_decay.png)

![Frobenius reconstruction error by rank](results/reconstruction_errors.png)

| Rank | Reconstruction error (Frobenius norm) |
| ---: | ---: |
| 2 | 21.83164929 |
| 5 | 21.38211293 |
| 10 | 20.92820697 |
| 20 | 20.27033110 |
| 50 | 18.76151044 |

See [topic terms](results/topic_terms/) and the [full technical report](docs/report.pdf) for the numerical analysis, topic interpretations and discussion.

## Quick start

Python 3.11 or newer is recommended. On macOS or Linux, open Terminal in the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Try the pipeline without downloading external data using the included small, fictional example corpus:

```bash
python svd_topic_modeling.py --data_path examples/corpus --output_path output/demo --max_docs 3 --k_svd 3 --validate
```

The generated plots, TF-IDF matrix and topic files will appear in `output/demo/`. The example is only a pipeline demonstration; it will not reproduce the BBC results.

## Reproduce the BBC experiment

Get the **raw text files for Dataset: BBC** from [Derek Greene's BBC Datasets page](https://derekgreene.com/bbc/). The articles are provided by the dataset authors for non-commercial research use. The publisher's copyright remains with the BBC. The corpus is intentionally not redistributed in this repository.

Extract the dataset locally, preserving one directory per category:

```text
data/bbc/
├── business/
├── entertainment/
├── politics/
├── sport/
└── tech/
```

Run:

```bash
python svd_topic_modeling.py --data_path data/bbc --output_path output/bbc --max_docs 100 --k_svd 50 --validate
```

The loader sorts category and file names and uses up to 100 documents per category. It accepts other folder-organized text corpora too. For the reported outcome, use the same raw corpus and preprocessing; BLAS and platform differences can affect the final floating-point digits.

### CLI arguments

| Argument | Purpose |
| --- | --- |
| `--data_path` | Required path containing class subdirectories with text files |
| `--output_path` | Required local results directory |
| `--max_docs` | Maximum files per category (default 100) |
| `--k_svd` | Requested rank (default 50; at least 2 for the required 2D plot) |
| `--validate` | Optionally compare singular values with NumPy |

### Outputs

The script generates the TF-IDF matrix, singular-value and energy plots, reconstruction-error values, document embeddings, and per-component top terms. Fresh runs go in `output/`, which is ignored by Git. Selected outputs from the original experiment are kept under `results/`; the large generated TF-IDF matrix is not tracked.

## Repository structure

```text
svd-topic-modeling/
├── svd_topic_modeling.py
├── requirements.txt
├── examples/corpus/
├── tests/
├── results/
│   ├── document_embeddings_2D.png
│   ├── reconstruction_errors.png
│   ├── reconstruction_errors.txt
│   ├── singular_value_decay.png
│   └── topic_terms/
└── docs/
    ├── report.pdf
    ├── report.tex
    └── listings/
```

## Validation and limitations

- Unit tests check preprocessing, eigenpairs, SVD against NumPy, orthogonality and reconstruction, and an end-to-end sample run.
- The archived original experiment matrix was independently rerun at rank 50 during repository preparation. Its largest absolute singular-value difference was about 8.05 × 10⁻⁸ and all five archived reconstruction-error values matched to eight decimal places. The raw BBC articles were not rerun during this check.
- Forming $A^TA$ squares the condition number (for full-rank matrices), can amplify error in small singular values and uses a dense Gram matrix. Closely spaced eigenvalues may slow power iteration; rank-deficient inputs can produce near-zero components.
- The method is an educational implementation, not a replacement for optimized production-scale sparse SVD solvers.
- SVD singular-vector signs are arbitrary. Topic-term signs may differ across implementations without changing the decomposition's meaning.

The original course report is preserved with its student identifier removed. Small CLI guards and documentation/tests were added for portfolio reproducibility; the core decomposition was preserved. The report source uses the IEEEtran LaTeX class and can be compiled from the `docs/` directory when that class is installed.

## References

- D. Greene and P. Cunningham, “Practical Solutions to the Problem of Diagonal Dominance in Kernel Document Clustering,” ICML 2006. [Dataset information](https://derekgreene.com/bbc/).
- G. H. Golub and C. F. Van Loan, *Matrix Computations*, 4th ed., 2013.
- S. Deerwester et al., “Indexing by Latent Semantic Analysis,” JASIS, 41(6), 1990.

The source code and course report are presented for portfolio review. No license to third-party dataset content is granted or implied.
