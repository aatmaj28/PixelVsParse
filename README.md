# pixel_vs_parse

Does retrieving **page images** beat **parsing PDFs into text** for question answering over financial filings full of tables and charts? A small, reproducible benchmark on 60 questions over 13 PDFs (10-Ks, earnings releases and earnings slides).

## Methods

Each method retrieves 5 pages. The same reader, Claude Sonnet 5.6, answers from them, and the same judge grades the answers. The letters are the ones used in the code and the reports.

| | Method | What it searches | What the reader sees |
|---|---|---|---|
| A | **Text RAG** | text chunks (Qwen3-VL-Embedding-2B) | page text |
| B | **Detect + summarize** | text chunks plus Claude summaries of tables and figures found by DocLayout-YOLO | page text, or the table or figure crop with its summary |
| C1 | **PixelRAG** | page screenshots, as [PixelRAG](https://github.com/StarTrail-org/PixelRAG) ships | page images |
| C2 | **PixelRAG + LoRA** | the same, with the paper's LoRA adapter on pages and queries | page images |
| D | **ColQwen2.5** | multi-vector page-image embeddings (ColPali family) | page images |
| E | **Hybrid** | Reciprocal Rank Fusion of B and C2 | page images, each with its text layer |

An **Oracle** run gives the reader the gold pages directly, as an upper bound.

## Result

PixelRAG + LoRA answered 48 of 60 questions correctly (80%), against 40 (67%) for Text RAG and for Detect + summarize; the gap is on chart questions (16/16 against 8/16 for Text RAG).
With 60 questions this lead is **not statistically significant**: McNemar p = 0.096 against Text RAG (0.87 after Holm correction over 10 comparisons), and the 95% CI for the gap runs from 0 to +27 points.

<img src="results/figures/accuracy.png" alt="% correct per method" width="480">

- **Full write-up: [RESULTS.md](RESULTS.md).** It covers the setup, answer and retrieval tables, cost, paired statistics, findings and limitations.
- **Figures** in [results/figures/](results/figures/). Each is a PNG at 2400 × 3000 plus an SVG; [numbers.md](results/figures/numbers.md) checks every plotted number.

| Figure | Shows |
|---|---|
| [accuracy.png](results/figures/accuracy.png) | % correct per method, with the gold-page oracle |
| [by_type.png](results/figures/by_type.png) | % correct on text, table and chart questions |
| [cost_vs_accuracy.png](results/figures/cost_vs_accuracy.png) | reader cost per question against % correct |
| [retrieval_settings.png](results/figures/retrieval_settings.png) | hit@5 searching all 13 PDFs against searching only the question's company |
| [example_chart.png](results/figures/example_chart.png) | a chart question: text RAG finds a text page and says NOT FOUND; PixelRAG + LoRA finds the slide and answers 22% |
| [example_wrong_company.png](results/figures/example_wrong_company.png) | a Boeing question where PixelRAG's top page is J&J's tax table |

## Reproduce

All Claude calls are cached in `indexes/llm_cache/`. Once the indexes are built, the answers, judging, statistics and figures can be rebuilt without new API calls. Indexes and caches live in `indexes/`, which is gitignored and not published.

### Setup

- **Main environment** (Python 3.12):

  ```bash
  uv venv .venv --python 3.12
  uv pip install --python .venv/bin/python 'pixelrag[index,pdf,serve]' anthropic peft matplotlib
  ```
- **Extra environments**, both Python 3.12:
  - `.venv-layout`, for DocLayout-YOLO (AGPL-3.0, run as a separate process): `uv pip install doclayout-yolo huggingface_hub pymupdf`
  - `.venv-colpali`: `uv pip install colpali-engine pymupdf`
- **PDFs:** the 13 PDFs are not redistributed. [data/pdf_sources.json](data/pdf_sources.json) lists each file's source URL, sha256 and page count. Put the files in `data/pdfs/`.
- **API key** (for B's summaries, the reader and the judge): `ANTHROPIC_API_KEY`, set in the environment or in a git-ignored `.env`.

### Retrieval

Every method exposes `retrieve(question, k=5, docs=None) -> [{doc, page, score, ...}]` (shared code in `methods/common.py`). `docs` restricts the search to those PDFs before ranking; the eval uses it for the **company filter** setting (only the question's company's PDFs), next to the **open corpus** setting (all 13 PDFs). Indexes and caches go to `indexes/` (gitignored). Run from the repo root:

```bash
# C1: PixelRAG as shipped (also writes the 200-dpi page renders the other methods reuse)
.venv/bin/pixelrag index build -c methods/pixelrag/pixelrag_c1.yaml
# A: text RAG
.venv/bin/python -m methods.text_rag.text_rag build
# B: detect tables/figures (separate env), summarize crops (needs ANTHROPIC_API_KEY), embed summaries
.venv-layout/bin/python methods/detect_summarize/detect.py
.venv/bin/python -m methods.detect_summarize.summarize --dry-run   # cost estimate; drop --dry-run to call the API
.venv/bin/python -m methods.detect_summarize.detect_summarize build
#    (or all of B's remaining steps + scoring at once: methods/detect_summarize/finish_b.sh)
# C2: PixelRAG + the paper's LoRA adapter on pages and queries
.venv/bin/python -m methods.pixelrag.build_c2 merge && .venv/bin/python -m methods.pixelrag.build_c2 embed
# D: ColQwen2.5 (separate env)
.venv-colpali/bin/python -m methods.colpali.colqwen build --no-cap --max-total-min 150
# score (each call writes both settings: results/retrieval/ and results/retrieval/company_filter/)
for m in A B C1 C2; do .venv/bin/python -m eval.score_retrieval --method $m; done
.venv-colpali/bin/python -m eval.score_retrieval --method D
.venv/bin/python -m eval.score_retrieval --summarize
# example figures (results/examples/)
.venv/bin/python -m eval.make_examples chart_07 fb_00585 fb_01028
.venv/bin/python -m eval.make_examples --first-hit chart_14   # first gold page in each top 5
```

On a 16 GB machine, run the GPU steps one at a time: when B's summary embedding and D's build shared the GPU, one 64-page part of D ran ~9x slower.

### Company metadata setting

The company filter needs the company known upfront. The metadata setting
puts the company identity inside the system instead: `metadata.py` builds
company, year, quarter and document type for every PDF from its file name,
maps the names people actually write in questions (American Express / AMEX,
Johnson & Johnson / JnJ / J&J, Best Buy, MGM Resorts, Ulta Beauty) to the
company key with word-boundary matching, and `docs_for_question()` returns
that company's PDFs for the existing `docs` filter. A question naming no
company searches the whole corpus.

Company extraction on the 60 questions: 59 correct, 0 wrong, 1 naming no
company (`fb_00601`, which is the whole gap to the company filter).

Retrieval hit@5, from the stored result rows:

| Setting | C1 open | C1 metadata | C1 filter | C2 open | C2 metadata | C2 filter |
|---|---:|---:|---:|---:|---:|---:|
| hit@5 | 31/60 (51.7%) | 37/60 (61.7%) | 38/60 (63.3%) | 33/60 (55.0%) | 42/60 (70.0%) | 43/60 (71.7%) |

```bash
# score the metadata setting from the stored open/company-filter rows
.venv/bin/python -m eval.evaluate_metadata --variant c1
.venv/bin/python -m eval.evaluate_metadata --variant c2
# verify live against a built index (exact top-5 match on 60/60)
.venv/bin/python -m eval.verify_metadata_live --variant c1
.venv/bin/python -m eval.verify_metadata_live --variant c2
```

The evaluate script fails loudly if extraction ever returns a wrong company
or the metadata PDFs stop matching the company-filter searched docs, rather
than copying a row built from the question's gold doc.

### Answers

Company-filter setting only. Method E fuses B's and C2's stored top-20 rankings (Reciprocal Rank Fusion, k = 60; `methods/hybrid/hybrid.py`, scored with `eval.score_retrieval --method E`). The reader and the judge are `claude-sonnet-5-6` (needs `ANTHROPIC_API_KEY` in the environment or a git-ignored `.env`); every call is cached in `indexes/llm_cache/`, so reruns are free.

```bash
.venv/bin/python -m eval.answers --dry-run     # token + cost estimate (free)
.venv/bin/python -m eval.answers --run         # reader: 7 methods (A-E + ORACLE) x 60 questions -> results/answers/
.venv/bin/python -m eval.judge                 # judge: CORRECT / PARTIAL / WRONG / NOT_FOUND
.venv/bin/python -m eval.score_answers         # results/answer_summary.md, answer_metrics.json, examples
# or all three: eval/finish_step3.sh
```

### Statistics and figures

```bash
.venv/bin/python -m eval.score_retrieval --regold --summarize   # refresh gold pages in stored retrieval rows (no re-retrieval)
.venv/bin/python -m eval.score_answers                         # applies results/label_overrides.json (cache only, free)
.venv/bin/python -m eval.paired_stats                          # results/paired_stats.md
.venv/bin/python -W ignore -m eval.make_figures                # results/figures/
```

## Community contributions

- **Company metadata retrieval**, by [Abdullah Mirza](https://github.com/Abdullah3021-ace) ([#1](https://github.com/aatmaj28/PixelVsParse/pull/1)). It reads the company from the question text and searches only that company's PDFs, so no company has to be given upfront. With PixelRAG + LoRA, the top page comes from the wrong company in 1 of 60 questions instead of 14, and hit@5 rises from 33/60 to 42/60, close to the 43/60 of the company filter, which is told the company. Details: [Company metadata setting](#company-metadata-setting) and [RESULTS.md](RESULTS.md#community-contributions).

## Licence

The MIT licence in [LICENSE](LICENSE) covers the code written for this project: `methods/`, `eval/`, `data/scripts/` and the shell scripts. It does not cover:

- the content of `data/` derived from FinanceBench (questions, answers and evidence text), which stays under FinanceBench's CC BY-NC 4.0 licence ([github.com/patronus-ai/financebench](https://github.com/patronus-ai/financebench));
- the page images and crops rendered from the companies' public filings and slides (`data/chart_pages/`, `results/examples/*.png`, and `results/figures/example_*.png` and `.svg`), included for illustration;
- third-party models and packages, which keep their own licences (see [Credits](#credits)).

## Credits

- **FinanceBench**: Islam et al., "FinanceBench: A New Benchmark for Financial Question Answering", 2023 ([arXiv:2311.11944](https://arxiv.org/abs/2311.11944)), [github.com/patronus-ai/financebench](https://github.com/patronus-ai/financebench). Licensed CC BY-NC 4.0. Questions, answers and evidence text in `data/` are derived from its open-source sample; the PDFs are not redistributed here.
- **PixelRAG**: Wang, Li et al., "PIXELRAG: Web Screenshots Beat Text for Retrieval-Augmented Generation", 2026 ([arXiv:2606.28344](https://arxiv.org/abs/2606.28344)), [github.com/StarTrail-org/PixelRAG](https://github.com/StarTrail-org/PixelRAG), Apache-2.0.
- **Qwen3-VL-Embedding-2B** (`Qwen/Qwen3-VL-Embedding-2B`, Apache-2.0): embedding model for A, B, C1 and C2.
- **DocLayout-YOLO**: Zhao et al., 2024 ([arXiv:2410.12628](https://arxiv.org/abs/2410.12628)), `juliozhao/DocLayout-YOLO-DocStructBench` checkpoint; the `doclayout-yolo` package is AGPL-3.0 and runs only in its own environment (`.venv-layout`), as a separate process.
- **ColPali / ColQwen2.5**: Faysse et al., "ColPali: Efficient Document Retrieval with Vision Language Models", 2024 ([arXiv:2407.01449](https://arxiv.org/abs/2407.01449)); `vidore/colqwen2.5-v0.2` (MIT) on `vidore/colqwen2.5-base` (Apache-2.0); `colpali-engine` (MIT).

## How this was built

The project was built in five runs. Each run has a report that records what was done, every decision and every problem found:

| Run | What | Report |
|---|---|---|
| 1. Setup | corpus, question set (44 FinanceBench questions + 16 hand-written chart questions), PixelRAG smoke test | [REPORT_SETUP.md](REPORT_SETUP.md) |
| 2. Retrieval | indexes and retrieval scores for A, B (detection only), C1, C2 and D | [REPORT_STEP2.md](REPORT_STEP2.md) |
| 2b. Retrieval, finished | B's summaries, the full ColQwen2.5 build, the company-filter setting | [REPORT_STEP2B.md](REPORT_STEP2B.md) |
| 3. Answers | hybrid E, reader answers for all 7 runs (A to E + Oracle), judge, numeric cross-check | [REPORT_STEP3.md](REPORT_STEP3.md) |
| 4. Final | one judge-label override, evidence-page fixes, paired statistics, figures | [REPORT_STEP4.md](REPORT_STEP4.md) |

- **Machine:** everything ran on one Apple M5 laptop (16 GB, MPS).
- **API spend:** $16.59 for the reader and judge, plus $0.44 for B's summaries.
- **Upstream bugs:** the ones found in the libraries we depend on are listed in [UPSTREAM_ISSUES.md](UPSTREAM_ISSUES.md), with ready-to-paste issue drafts in [upstream_issues/](upstream_issues/). None has been filed yet.
