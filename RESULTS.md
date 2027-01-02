# pixel_vs_parse: results

Does retrieving page images beat parsing PDFs into text, for questions about financial filings full of tables and charts? Final numbers after run 4.

## Setup

1. **Corpus:** 13 PDFs, 1,456 pages, 10 companies: 10 annual or quarterly filings from FinanceBench, plus the Q4 2022 earnings slides of AES, J&J and Verizon.
2. **Questions:** 60 in total. 44 come from FinanceBench (19 text, 25 table). The other 16 are chart questions we wrote by hand on the slides and checked by hand.
3. **Retrievers** (each returns 5 pages):
   - **Text RAG:** text chunks.
   - **Detect + summarize:** text chunks plus Claude summaries of detected tables and figures.
   - **PixelRAG:** page screenshots.
   - **PixelRAG + LoRA:** the paper's LoRA adapter.
   - **ColQwen2.5:** multi-vector page images.
   - **Hybrid:** rank fusion of Detect + summarize and PixelRAG + LoRA.

   The first four use the same Qwen3-VL-Embedding-2B embedder.
4. **Reader:** Claude Sonnet 5.6 (effort medium) answers from those 5 pages, or says NOT FOUND. It sees text for the text methods and page images for the image methods. **Oracle (gold pages)** gives the reader the evidence pages directly.
5. **Judge:** Claude Sonnet 5.6 labels each answer CORRECT, PARTIAL, WRONG or NOT FOUND against the gold answer.

Answers use the **company filter** (each method searches only the PDFs of the company asked about). Retrieval is scored with and without that filter.

## Answers (company filter)

![% correct per method](results/figures/accuracy.png)

| Method | correct | partial | wrong | not found | % correct |
|---|---:|---:|---:|---:|---:|
| PixelRAG + LoRA | 48 | 1 | 0 | 11 | **80%** |
| Hybrid | 46 | 2 | 0 | 12 | 77% |
| ColQwen2.5 | 43 | 1 | 1 | 15 | 72% |
| PixelRAG | 41 | 2 | 1 | 16 | 68% |
| Text RAG | 40 | 1 | 0 | 19 | 67% |
| Detect + summarize | 40 | 2 | 1 | 17 | 67% |
| Oracle (gold pages) | 59 | 0 | 1 | 0 | 98% |

All counts are out of 60. They include one hand ruling ([results/label_overrides.json](results/label_overrides.json)). On fb_01911, five answers of "about −3.25x, Adjusted EBIT is negative, so the ratio is not covered" count as correct. The judge had marked two of them (Text RAG's and Hybrid's) wrong.

### By question type: % correct (count)

![% correct by question type](results/figures/by_type.png)

| Method | text (19) | table (25) | chart (16) |
|---|---:|---:|---:|
| Text RAG | 63% (12) | 80% (20) | 50% (8) |
| Detect + summarize | 58% (11) | **88% (22)** | 44% (7) |
| ColQwen2.5 | **68% (13)** | 56% (14) | **100% (16)** |
| PixelRAG | 58% (11) | 64% (16) | 88% (14) |
| PixelRAG + LoRA | **68% (13)** | 76% (19) | **100% (16)** |
| Hybrid | 58% (11) | 84% (21) | 88% (14) |
| Oracle (gold pages) | 100% (19) | 96% (24) | 100% (16) |

## Retrieval: hit@1 and hit@5 (a gold page at rank 1 or in the top 5), out of 60

![hit@5 in both settings](results/figures/retrieval_settings.png)

| Method | open corpus hit@1 | open corpus hit@5 | company filter hit@1 | company filter hit@5 | open corpus: top page from another company |
|---|---:|---:|---:|---:|---:|
| Text RAG | 22 (37%) | 34 (57%) | 24 (40%) | 37 (62%) | 7 |
| Detect + summarize | 18 (30%) | 40 (67%) | 19 (32%) | 41 (68%) | 5 |
| PixelRAG | 15 (25%) | 31 (52%) | 19 (32%) | 38 (63%) | 12 |
| PixelRAG + LoRA | 16 (27%) | 33 (55%) | 20 (33%) | **43 (72%)** | 14 |
| ColQwen2.5 | **23 (38%)** | 37 (62%) | **29 (48%)** | 41 (68%) | 14 |
| Hybrid | 20 (33%) | 37 (62%) | 21 (35%) | **43 (72%)** | 7 |

Open corpus means every method searches all 13 PDFs. Gold pages are FinanceBench's evidence pages, plus pages that state the same value for the same item. That includes 13 pages added in run 4 after a page-by-page check of every answer judged correct whose context had no gold page; [REPORT_STEP4.md](REPORT_STEP4.md) lists every page checked. For hit@5 by question type, see [results/retrieval_summary.md](results/retrieval_summary.md).

## Cost

![accuracy vs reader cost](results/figures/cost_vs_accuracy.png)

| Method | reader cost per question | index build (Apple M5) | index size | stored besides the index | one-off API cost | query time |
|---|---:|---:|---:|---:|---:|---:|
| Text RAG | $0.014 | 16 min | 19.8 MB | – | – | 47 ms |
| Detect + summarize | $0.021 | 141 min* | 25.7 MB | 167 MB crops | $0.44 | 48 ms |
| PixelRAG | $0.050 | 49 min | 5.8 MB | 722 MB page renders | – | 71 ms |
| PixelRAG + LoRA | $0.050 | 45 min | 5.7 MB | 4.0 GB merged model | – | 72 ms |
| ColQwen2.5 | $0.050 | 130 min* | 268 MB | – | – | 112 ms |
| Hybrid | $0.060 | (Detect + summarize + PixelRAG + LoRA) | 31.4 MB | – | – | 120 ms |
| Oracle (gold pages) | $0.017 | – | – | – | – | – |

- **Reader cost** is Claude Sonnet 5.6 cost per question, averaged over the 60 questions. Five page images cost 3.6x as much to read as five text chunks: about 24,200 input tokens against 5,700.
- **API cost:** the 413 unique reader calls cost $15.60 and the 289 unique judge calls cost $0.99.
- **\* Build times:** these two overlapped with other jobs, so their times are inflated. Layout detection ran while PixelRAG was building (47 min; about 12 min alone), and the summary embedding shared the GPU with ColQwen2.5's build. See [REPORT_STEP2B.md](REPORT_STEP2B.md).
- **Query time:** company filter, with the model already loaded.

## Paired comparisons (% correct, same 60 questions)

| Comparison | correct | difference | 95% CI | only first / only second right | McNemar p | Holm p |
|---|---|---:|---|---:|---:|---:|
| Detect + summarize vs Text RAG | 40 vs 40 | 0.0 | −10.0 to +10.0 | 5 / 5 | 1.00 | 1.00 |
| PixelRAG vs Text RAG | 41 vs 40 | +1.7 | −11.7 to +15.0 | 9 / 8 | 1.00 | 1.00 |
| PixelRAG + LoRA vs Text RAG | 48 vs 40 | +13.3 | 0.0 to +26.7 | 13 / 5 | 0.096 | 0.87 |
| ColQwen2.5 vs Text RAG | 43 vs 40 | +5.0 | −10.0 to +20.0 | 12 / 9 | 0.66 | 1.00 |
| Hybrid vs Text RAG | 46 vs 40 | +10.0 | −3.3 to +23.3 | 11 / 5 | 0.21 | 1.00 |
| PixelRAG vs Detect + summarize | 41 vs 40 | +1.7 | −13.3 to +16.7 | 12 / 11 | 1.00 | 1.00 |
| PixelRAG + LoRA vs Detect + summarize | 48 vs 40 | +13.3 | 0.0 to +28.3 | 14 / 6 | 0.12 | 0.92 |
| ColQwen2.5 vs Detect + summarize | 43 vs 40 | +5.0 | −10.0 to +20.0 | 13 / 10 | 0.68 | 1.00 |
| Hybrid vs Detect + summarize | 46 vs 40 | +10.0 | −3.3 to +23.3 | 11 / 5 | 0.21 | 1.00 |
| PixelRAG + LoRA vs PixelRAG | 48 vs 41 | +11.7 | +5.0 to +20.0 | 7 / 0 | **0.016** | 0.16 |
| Oracle vs Text RAG (reference) | 59 vs 40 | +31.7 | +20.0 to +43.3 | 19 / 0 | <0.001 | – |
| Oracle vs Detect + summarize (reference) | 59 vs 40 | +31.7 | +20.0 to +43.3 | 19 / 0 | <0.001 | – |

- **Difference:** in percentage points.
- **95% CI:** paired bootstrap, 10,000 resamples of the 60 questions, seed 0.
- **McNemar p:** exact and two-sided, on the questions where only one of the two methods is right.
- **Holm p:** adjusted over the 10 non-oracle comparisons.
- Source: [results/paired_stats.md](results/paired_stats.md), made by `eval/paired_stats.py`.

## Findings

1. PixelRAG + LoRA answered the most questions, 48 of 60 (80%), against 40 (67%) for both text methods. The gain is +13 points, but the 95% CI is 0 to +27 and p = 0.096, so this is a lead, not a significant win at 60 questions.
2. The gap is in charts. The three page-image methods answered 14 to 16 of the 16 chart questions, the text methods 7 or 8. On tables, text holds up: Detect + summarize got 22 of 25 and PixelRAG + LoRA 19.
3. The LoRA is what lifts PixelRAG. It adds 7 questions, wins all 7 that differ, and loses none (p = 0.016 unadjusted; 0.16 after Holm). That makes it the only comparison below 0.05.
4. Retrieval is the bottleneck, not reading. Given the gold pages, the same reader gets 59 of 60. No method gives more than 1 wrong answer; the misses are NOT FOUND. PixelRAG + LoRA was right on all 43 questions where a gold page reached the reader.
5. Page images cost 3.6x as much per question to read ($0.050 against $0.014), and they need the company filter most. Searching all 13 PDFs, PixelRAG + LoRA's top page comes from the wrong company 14 times out of 60 (Text RAG: 7), and its hit@5 falls from 72% to 55%.

Examples: [results/figures/example_chart.png](results/figures/example_chart.png) (chart_03: Text RAG returns a 10-K text page and says NOT FOUND; PixelRAG + LoRA returns the pie-chart slide and answers 22%) and [results/figures/example_wrong_company.png](results/figures/example_wrong_company.png) (open corpus, fb_00585: a Boeing tax question, where PixelRAG's top page is J&J's tax-rate table). There are more in [results/examples/](results/examples/).

## Community contributions

**Company metadata retrieval**, by [Abdullah Mirza](https://github.com/Abdullah3021-ace) ([#1](https://github.com/aatmaj28/PixelVsParse/pull/1)). The company is read from the question text (word-boundary matching on company names and common aliases such as AMEX or J&J), and retrieval searches only that company's PDFs. A question that names no company searches the whole corpus. No company has to be given upfront, and no extra model calls are made. These are retrieval results only; answers were not rerun.

| PixelRAG + LoRA (C2), out of 60 | Open corpus | Company metadata | Company filter (told the company) |
|---|---:|---:|---:|
| hit@5 | 33 | **42** | 43 |
| Top page from the wrong company | 14 | **1** | 0 |

For PixelRAG without the LoRA (C1), hit@5 rises from 31 to 37 (38 with the filter), and wrong-company top pages fall from 12 to 1. The company is found for 59 of 60 questions, with none wrong. The one question that names no company (fb_00601) is the whole gap to the company filter. How to run it: [README](README.md#company-metadata-setting).

## Limitations

- **60 questions.** Most 95% confidence intervals span 20 to 30 points. Only one comparison has p < 0.05, and none survives a multiple-comparison correction. Treat the ranking as suggestive.
- **One reader and judge model:** Claude Sonnet 5.6 at effort medium, for both. Another reader may use page images or text better.
- **Judge.** We checked the judge on 15 random samples and on 37 disagreements with a numeric cross-check ([REPORT_STEP3.md](REPORT_STEP3.md)). We overrode it on one question (fb_01911).
- **Chart questions.** We wrote all 16 by hand on 3 slide decks and checked them by hand. They are not from FinanceBench, and charts are where page images win.
- **The LoRA is not applied by PixelRAG's own build.** `pixelrag serve --peft-adapter` silently has no effect, and `index build` has no adapter option. For PixelRAG + LoRA we merged the adapter into a full model copy (4 GB) and passed it as the model ([upstream_issues/](upstream_issues/)). The `pixelrag` CLI alone gives you PixelRAG without the LoRA.
- **The company filter assumes you know which company a question is about.** The open-corpus results show the cost of not knowing.
- **Oracle (gold pages)**:
  - It answered with the gold pages as they stood in run 3. The 13 pages added in run 4 were not re-asked, to avoid new API calls.
  - Its one wrong answer, fb_00540, stays wrong. FinanceBench's gold answer for it uses year-end inventory, while a sibling question (fb_00711) uses the average.
- **Licences.** Data in `data/` stays under FinanceBench's CC BY-NC 4.0.
