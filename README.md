# Classifying Mine Accident Narratives with Fine-Tuned Open-Weights Language Models

Tinotenda Chibvuri · James Cook University

**Try the app online:** https://msha-mining-safety-ai.streamlit.app/ (runs the TF-IDF baseline; see below for the Qwen model)

## Project description

Every accident, injury and illness at a US mine is reported to the Mine Safety and Health Administration
(MSHA) with a short free-text narrative. MSHA staff then read each narrative and assign one of 28
classifications by hand, such as *powered haulage*, *machinery* or *slip or fall of person*. These codes
feed national safety statistics, but coding them is slow and similar narratives can be coded differently.

This project tests whether small open-weights language models can assign the classification from the
narrative alone, and how calibrated confidence can keep a human safety analyst in charge of uncertain
reports. Seven approaches are compared on a temporal split of 114,575 reports (train 2011–2020,
validation 2021–2022, test 2023 to November 2026): a TF-IDF and logistic regression baseline, two GPT-2
fine-tunes, Qwen2.5-0.5B fine-tuned with LoRA, zero-shot and retrieval-augmented prompting of
Qwen2.5-1.5B-Instruct, and a nearest-neighbour vote over gte-small embeddings. Each model's confidence is
calibrated, and a review threshold is set so that reports the model is unsure about go to an analyst.

Qwen2.5-0.5B with LoRA is the most accurate model (test macro-F1 0.758 against 0.704 for the baseline).
At a 95% accuracy target it codes 47% of reports automatically, against 27% for the baseline. Prompting
without training falls far behind.

The project includes **Mining Safety AI**, a Streamlit app that classifies a report, sends low-confidence
reports to a reviewer, shows a dashboard of MSHA accident data, and answers questions about the data.

## Main results

Test set: 22,389 reports from 2023 to November 2026 (models trained on 2011–2020, tuned on 2021–2022).
Macro-F1 treats every category equally (1 = perfect).

| Model | Test macro-F1 (95% CI) | Accuracy | Auto-coded at a 95% accuracy target |
|---|---|---|---|
| A · TF-IDF + logistic regression (baseline) | 0.704 (0.693–0.714) | 73.3% | 27.1% |
| A · TF-IDF, all training data | 0.725 (0.714–0.735) | 77.3% | 32.1% |
| B · GPT-2, classification head only | 0.456 (0.444–0.466) | 47.5% | 6.4% |
| C · GPT-2, last block + head | 0.596 (0.585–0.606) | 63.5% | 18.6% |
| **D · Qwen2.5-0.5B + LoRA** | **0.758 (0.747–0.768)** | **79.4%** | **47.4%** |
| E · Qwen2.5-1.5B-Instruct, zero-shot* | 0.166 (0.143–0.188) | 22.8% | target not reached |
| F · Qwen2.5-1.5B-Instruct + 5 retrieved reports* | 0.425 (0.397–0.449) | 50.5% | 5.9% |
| R · gte-small embeddings, 10-nearest-neighbour vote | 0.621 (0.609–0.630) | 69.3% | 23.2% |

\* Scored on a fixed random 3,000 of the test reports. All differences are significant on paired McNemar
tests (p < 0.05). Full outputs are in `results/`; the comparison table is `results/comparison/comparison.md`.

## Run the app on your computer

You need Python 3.11 or newer.

```bash
git clone https://github.com/tnchib/msha-accident-llm.git
cd msha-accident-llm
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m streamlit run app/app.py
```

The app opens at http://localhost:8501. Out of the box it runs the TF-IDF baseline (A) and the
rule-based assistant, which need no GPU and no PyTorch. The first run takes about a minute to load the
data and build the similar-report search.

### Optional: the fine-tuned Qwen + LoRA model

The trained LoRA adapter (about 35 MB) is attached to the
[GitHub release](https://github.com/tnchib/msha-accident-llm/releases), not stored in the repository.

```bash
pip install -r requirements-train.txt
# download qwen05_lora_adapter.zip (and retrieval_index.zip for dense similar-report search)
# from the release page, then unzip both inside the project folder:
unzip qwen05_lora_adapter.zip
unzip retrieval_index.zip
python -m streamlit run app/app.py
```

The app then lists `qwen05_lora` first in the **Classifier** menu. The first run downloads the base
Qwen2.5-0.5B model (about 1 GB) from Hugging Face. Running it needs about 2.6 GB of memory, and it works
on a CPU, just more slowly. PyTorch no longer ships for Intel Macs, so use the baseline there.

## What the app does

| Tab | What it does |
|---|---|
| Classify a report | The selected model predicts the MSHA category with calibrated confidence. Reports below the confidence threshold (fitted on validation data for a 95% accuracy target) go to a reviewer, who confirms or corrects them; each decision is written to `data/review_log.csv`. The three most similar past reports are shown alongside. |
| Dashboard | Report counts by category, mine type and year, and fatal reports (2000–2026). These are counts of reports, not injury rates. |
| Ask the data | A question is mapped to one of five approved analysis functions, and pandas computes every number, so the assistant cannot invent figures. Keyword rules are the default router: on 40 test questions they answered 36 correctly, against 13 for a Qwen2.5-1.5B-Instruct router. |

The app is decision support: classifications are suggestions for a qualified safety analyst.

## Reproduce the experiments

```bash
pip install -r requirements-train.txt

# 1. Data: download Accidents.zip ("Accident Injuries Data Set") from
#    https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp into data/raw/
python src/prepare_data.py --src data/raw/Accidents.zip --out data/processed

# 2. Baseline (CPU)
python src/baseline_tfidf.py --out results/tfidf_lr

# 3. GPU experiments: run notebooks/kaggle_run_all.ipynb on Kaggle (free T4), or run_all.sh on any
#    Linux machine with an NVIDIA GPU. The full run took about 2.9 hours on a Kaggle T4.
bash run_all.sh
```

The processed data (`data/processed/`) is already in the repository, so step 1 is only needed to rebuild it.

### Design decisions

* **Narrative only.** The other coded fields are never model inputs, so models cannot copy other coders' labels.
* **Temporal split:** train 2011–2020, validation 2021–2022, test 2023 onward, to mirror real use on future reports.
* **Duplicates removed**; identical narratives with conflicting labels dropped.
* **Rare classes** (fewer than 300 training examples) merged into OTHER, leaving 20 classes.
* **Training set capped** at 4,000 reports per class; every model uses the same capped set.
* **Class-weighted loss** (inverse square-root frequency) for the neural models.
* **All decision rules** (checkpoint, temperature, review threshold) fitted on validation and applied unchanged to test.

## Repository layout

```
app/                     Streamlit app: app.py, classifier.py, analytics.py, router.py
src/prepare_data.py      data cleaning, audit, temporal split
src/baseline_tfidf.py    experiment A
src/train_classifier.py  experiments B–D (GPT-2 head / last block, Qwen + LoRA)
src/zero_shot.py         experiments E (zero-shot) and F (retrieval-augmented prompting)
src/retrieval.py         gte-small embeddings + FAISS index, retrieval metrics, kNN run (R)
src/evaluate.py          metrics, calibration, review threshold, figures
src/compare.py           comparison table, McNemar tests, comparison figures
src/eval_router.py       assistant routing evaluation (rules vs LLM)
src/build_analytics_table.py  all-years table for the dashboard and assistant
notebooks/               Kaggle and Colab notebooks for the GPU runs
data/processed/          prepared data and audit
results/                 metrics, predictions and figures for every model
tests/                   fake-data generator for offline smoke tests
```

## Data and licence

MSHA accident data is a US Government work in the public domain. Source: Mine Safety and Health
Administration, Accident Injuries Data Set, U.S. Department of Labor (downloaded 22 November 2026).

## References

Addanki, K. (2026a). *Evaluating large language models* [PowerPoint slides]. CP5403 Large Language Models, James Cook University.

Addanki, K. (2026b). *Fine-tuning for classification* [PowerPoint slides]. CP5403 Large Language Models, James Cook University.

Addanki, K. (2026c). *Retrieval-augmented generation* [PowerPoint slides]. CP5403 Large Language Models, James Cook University.

Dela Peña, A., Clariza, J., & Aballiar-Vista, M. A. (2026). Evidence-grounded decision support for aircraft line maintenance using conformal prediction and retrieval-augmented NLP from technical log records. *Transactions on Aerospace Research, 2026*(2), 53–85. https://doi.org/10.2478/tar-2026-0009

Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation, 10*(7), 1895–1923. https://doi.org/10.1162/089976698300017197

Ganguli, R., Miller, P., & Pothina, R. (2021). Effectiveness of natural language processing based machine learning in analyzing incident narratives at a mine. *Minerals, 11*(7), 776. https://doi.org/10.3390/min11070776

Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., Wang, M., & Wang, H. (2023). *Retrieval-augmented generation for large language models: A survey* (arXiv:2312.10997). arXiv. https://doi.org/10.48550/arXiv.2312.10997

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proceedings of the 34th International Conference on Machine Learning* (Vol. 70, pp. 1321–1330). PMLR. https://proceedings.mlr.press/v70/guo17a.html

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. In *International Conference on Learning Representations*. https://openreview.net/forum?id=nZeVKeeFYf9

Johnson, J., Douze, M., & Jégou, H. (2021). Billion-scale similarity search with GPUs. *IEEE Transactions on Big Data, 7*(3), 535–547. https://doi.org/10.1109/TBDATA.2019.2921572

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. In *Advances in Neural Information Processing Systems* (Vol. 33). https://papers.nips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html

Li, Z., Zhang, X., Zhang, Y., Long, D., Xie, P., & Zhang, M. (2023). *Towards general text embeddings with multi-stage contrastive learning* (arXiv:2308.03281). arXiv. https://doi.org/10.48550/arXiv.2308.03281

McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika, 12*(2), 153–157. https://doi.org/10.1007/BF02295996

Mine Safety and Health Administration. (2026). *Accident injuries data set* [Data set]. U.S. Department of Labor. Retrieved November 22, 2026, from https://arlweb.msha.gov/OpenGovernmentData/OGIMSHA.asp

Pothina, R., & Ganguli, R. (2022). The importance of specific phrases in automatically classifying mine accident narratives using natural language processing. *Knowledge, 2*(3), 365–387. https://doi.org/10.3390/knowledge2030021

Pothina, R., & Ganguli, R. (2023). Contextual representation in NLP to improve success in accident classification of mine safety narratives. *Minerals, 13*(6), 770. https://doi.org/10.3390/min13060770

Qwen Team. (2024). *Qwen2.5 technical report* (arXiv:2412.15115). arXiv. https://doi.org/10.48550/arXiv.2412.15115

Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf

Raschka, S. (2024). *Build a large language model (from scratch)*. Manning.

Stewart, M., Hodkiewicz, M., & Li, S. (2023). *Large language models for failure mode classification: An investigation* (arXiv:2309.08181). arXiv. https://doi.org/10.48550/arXiv.2309.08181
