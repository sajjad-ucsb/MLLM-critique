<div align="center">

# Can MLLMs Critique Like Humans?

### Evaluating Open-Ended Aesthetic Reasoning in Multimodal Large Language Models

**Sajjad Ghiasvand · Maryam Amirizaniani · Haniyeh Ehsani Oskouie · Mahnoosh Alizadeh · Ramtin Pedarsani**

<a href="https://wacv.thecvf.com/"><img src="https://img.shields.io/badge/WACV-2027-1f4e9a?style=for-the-badge" alt="WACV 2027"></a>
<a href="https://arxiv.org/abs/2606.29689"><img src="https://img.shields.io/badge/arXiv-2606.29689-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
<img src="https://img.shields.io/badge/Python-3.10-3776ab?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10">
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f?style=for-the-badge" alt="MIT License"></a>

</div>

---

Open-ended aesthetic critique has no single correct answer. Most aesthetic
benchmarks score models against numeric ratings, not against the written
critiques people actually give. We ask whether MLLM critiques are **close to
human ones**. We score **eight open-weight MLLMs (7B–397B) plus GPT-5.5**
against three ranked human critiques for each of **1,227 `r/photocritique`
posts**, under **eight prompt conditions**.

## ✨ Key findings

- 📏 **Similarity tracks length, not insight.** Asking for shorter critiques raises
  every reference-based score. Withholding the image barely changes them.
- 🧩 **Metrics disagree.** Lexical and learned metrics align only weakly with
  human critiques, while a coarse embedding cosine reports broad topical overlap.
- ⚖️ **LLM judges don't settle it.** In the primary condition all four judges
  prefer the frontier models' critiques to the human ones. On the 7–8B models
  they diverge from **9% to 81%** preference on identical pairs.
- 🧑‍🤝‍🧑 **Judges and humans agree on similarity.** Asked how similar each pair is
  in substance, judges and two human annotators rate every model between
  **1.81 and 2.59** on a 1–5 scale, close to *"mostly different"*.
- 🔁 **Models are comprehensive, humans are selective.** Models cover nearly every
  aesthetic aspect and repeat themselves across critiques of the same photo, even
  when prompted to write at human length.

## 🔬 Pipeline

```mermaid
flowchart LR
    A["📷 RPCD test IDs"] --> B["Benchmark<br/>1,227 posts × 3 human critiques"]
    B --> C["Generation<br/>9 MLLMs × 8 prompt conditions<br/>3 critiques / post"]
    C --> D["Similarity<br/>ROUGE-L · SBERT-cos<br/>BERTScore · BLEURT"]
    C --> E["Image grounding<br/>correct · shuffled · text-only"]
    C --> F["Behavior<br/>length · aspects · repetition"]
    C --> G["Judges + humans<br/>usefulness · similarity"]
```

## 📊 Main result

Critique–human similarity under the primary **Capped-Plain** condition
(3×3 max-mapping, 1,227 posts). *Human agreement* is the leave-one-out baseline
among the three human critiques.

| Model | Words | ROUGE-L | SBERT-cos | BERTScore | BLEURT |
|:--|--:|--:|--:|--:|--:|
| Qwen2-VL-7B | 112.4 | 0.142 | 0.621 | 0.0986 | **−0.601** |
| LLaVA-1.6-Mistral-7B | 150.1 | 0.134 | 0.594 | 0.0548 | −0.698 |
| LLaVA-OneVision-7B | 143.0 | 0.132 | 0.611 | 0.0655 | −0.631 |
| InternVL3-8B | 129.2 | 0.128 | 0.615 | 0.0736 | −0.602 |
| Llama-3.2-11B-Vision | 150.7 | 0.141 | 0.626 | 0.0834 | −0.619 |
| Qwen3.5-397B-A17B | 118.8 | 0.135 | 0.641 | 0.0816 | −0.852 |
| Gemma-4-31B | 121.5 | **0.147** | 0.648 | **0.1031** | −0.876 |
| Kimi-K2.6 | 101.0 | 0.139 | 0.632 | 0.0846 | −0.932 |
| GPT-5.5 | 115.9 | 0.143 | **0.649** | 0.0986 | −0.880 |
| *Human agreement* | *54.0* | *0.147* | *0.514* | *0.1139* | *−1.077* |

## 🗂️ Repository structure

```
MLLM-critique/
├── src/
│   ├── benchmark/      # fetch RPCD posts, filter, remove OP-authored comments
│   ├── generation/     # prompts, local (HF) and API-served critique generation
│   ├── evaluation/     # metrics, 3×3 max-mapping, human baseline, robustness
│   ├── grounding/      # shuffled-image / text-only controls and comparisons
│   ├── behavior/       # length, aspect coverage, aspect judge, self-similarity
│   ├── judges/         # LLM-as-judge: pairwise usefulness, 1–5 similarity
│   ├── annotation/     # human-study sheets, agreement, validation table
│   └── paper_tables/   # LaTeX tables reported in the paper
├── scripts/            # batch runners (generation, evaluation, grounding, judges)
├── data/splits/        # post IDs of the benchmark
└── tests/
```

## ⚙️ Installation

```bash
git clone https://github.com/sajjad-ucsb/MLLM-critique.git
cd MLLM-critique
conda create -n mllm-critique python=3.10 -y && conda activate mllm-critique
pip install -r requirements.txt
```

Run all commands from the repository root. API keys are read from the
environment, and only when the corresponding model or judge is used:

| Variable | Used for |
|:--|:--|
| `NRP_API_KEY` (+ `NRP_BASE_URL`) | Qwen3.5-397B-A17B, Gemma-4-31B (any OpenAI-compatible vLLM endpoint works) |
| `OPENROUTER_API_KEY` | Kimi-K2.6, Gemini-3.1-Pro judge |
| `OPENAI_API_KEY` | GPT-5.5, GPT-4o / GPT-5.5 judges, aspect judge |
| `ANTHROPIC_API_KEY` | Claude judge |

## 🚀 Reproducing the paper

### 1 · Build the benchmark

We release only the **post IDs** (`data/splits/`). Reddit text and images are
re-fetched from public archives and are not redistributed.

```bash
git clone https://github.com/mediatechnologycenter/Aestheval data/raw/Aestheval   # RPCD test IDs

python src/benchmark/data_prep.py --step fetch
python src/benchmark/data_prep.py --step filter
python src/benchmark/data_prep.py --step verify
python src/benchmark/data_prep.py --step download

python src/benchmark/check_op_authorship.py   # fetch submission authors
python src/benchmark/build_benchmark.py       # → data/processed/rpcd_filtered_op_clean.parquet (1,227 posts)
```

A post is kept if it has an image, at least 10 words of title and body, and at
least three qualifying comments. A qualifying comment is top-level, at least 5
words, not by the poster, not a duplicate and not a moderator notice. The top
three by score become the human references.

> [!NOTE]
> `data_prep.py` uses the PullPush archive. If PullPush is down, use
> [Arctic-Shift](https://arctic-shift.photon-reddit.com), as
> `check_op_authorship.py` already does. Archives can drift over time, so to
> evaluate on exactly the paper's posts, pass `--test_ids data/splits/test_ids_op_clean.txt`.

### 2 · Generate critiques

Every model writes **three critiques per post** with temperature 0.5, top-p 0.9
and seed 42. Outputs go to `outputs/responses/<model>_<condition>.jsonl`, and
every run is resumable.

| CLI condition | Paper name | Prompt |
|:--|:--|:--|
| `focused` | **Capped-Plain** (primary) | 50–150 words, no aspect hints |
| `short` | Capped-Hinted | 50–150 words, persona + aspect hints |
| `initial` | Open-Hinted | persona + aspect hints, no length cap |
| `bare` | Unguided | minimal instruction |
| `natural` | Multi-Plain | three critiques in one response |
| `3in1` | Multi-Hinted | three critiques, persona + hints |
| `matched60` · `matched45` | Capped-Plain (30–60 · 20–45) | length-matched to human mean · median |

```bash
# local models: Qwen2-VL-7B, LLaVA-1.6, LLaVA-OneVision, InternVL3-8B, Llama-3.2-11B-Vision
bash scripts/run_generate_local.sh Qwen/Qwen2-VL-7B-Instruct focused
bash scripts/run_generate_matched.sh

# API-served models: Qwen3.5-397B, Gemma-4-31B, Kimi-K2.6, GPT-5.5
bash scripts/run_generate_api_all.sh
MODELS="kimi gpt-5.5" CONDITIONS="focused matched60" bash scripts/run_generate_api_all.sh
```

<details>
<summary>Llama-3.2-11B multi-critique cells</summary>

The paper's Llama-3.2-11B Multi-Plain and Multi-Hinted cells use a
repetition-penalty rerun, saved under a separate tag:

```bash
bash scripts/run_generate_local.sh meta-llama/Llama-3.2-11B-Vision-Instruct natural Llama-3.2-11B-Vision-Instruct-reppen
bash scripts/run_generate_local.sh meta-llama/Llama-3.2-11B-Vision-Instruct 3in1    Llama-3.2-11B-Vision-Instruct-reppen
```
</details>

### 3 · Reference-based similarity

Each model critique is scored against all three human references. The
row-wise max is taken, then averaged into a post score (3×3 max-mapping).

| Key | Metric |
|:--|:--|
| `rouge_l` | ROUGE-L (stemmed) |
| `bertscore` | SBERT cosine, `all-mpnet-base-v2` (*SBERT-cos*) |
| `bertscore_real` | BERTScore F1, `roberta-large`, baseline-rescaled |
| `bleurt` | BLEURT-20 |

```bash
bash scripts/run_evaluate.sh                    # all cells + human baseline → outputs/results_op_clean/
python src/paper_tables/main_table.py           # main table
python src/paper_tables/appendix_tables.py      # all conditions + length-matched

# robustness, reusing the saved pairwise matrices
python src/evaluation/robustness.py --condition focused   # equal ref. counts, 1-to-1 matching, CIs, length strata
python src/evaluation/baseline_sensitivity.py
python src/evaluation/baseline_reference_count.py --max-k 6
python src/evaluation/ref_count_bias.py
```

### 4 · Image grounding

The grounding test compares three arms: **C** (correct image), **S** (shuffled
image with the correct post text) and **T** (text only).

```bash
bash scripts/run_grounding_local.sh             # S and T arms, local models (500-post subset)
bash scripts/run_grounding_api.sh               # S and T arms, API models
python src/grounding/compare_sbert.py --model Gemma-4-31B --condition focused
python src/grounding/compare_bertscore.py
```

### 5 · Critique behavior

```bash
python src/behavior/aspect_coverage.py          # lexicon-based aspect tagger
python src/paper_tables/aspect_tables.py
python src/behavior/aspect_judge.py --responses outputs/responses/<model>_focused.jsonl \
                                    --output    outputs/judge/<model>_focused.jsonl
python src/behavior/aspect_judge.py --human --output outputs/judge/human.jsonl
python src/behavior/self_similarity.py --latex  # repetition within a post
python src/behavior/plot_length_hist.py
```

### 6 · LLM judges and human study

```bash
# blinded A/B sheet: each model critique paired with its closest human reference
ANNOT_MODELS="Qwen2-VL-7B-Instruct InternVL3-8B Qwen3.5-397B-A17B" \
  python src/annotation/build_sheets.py --out-dir outputs/annotation_clean --condition focused

# four judges: GPT-4o, GPT-5.5, Gemini-3.1-Pro, Claude
TASK=usefulness DIR=outputs/annotation_clean bash scripts/run_judges.sh
TASK=similarity DIR=outputs/annotation_clean bash scripts/run_judges.sh

# position-bias check
python src/annotation/swap_sheet.py outputs/annotation_clean/sheet.csv
TASK=usefulness DIR=outputs/annotation_clean SHEET=outputs/annotation_clean/sheet_swapped.csv \
  SUFFIX=_swapped JUDGES=gpt4o bash scripts/run_judges.sh

# human similarity study (completed workbooks in outputs/annotation_v2/completed/)
python src/annotation/consolidate.py
python src/annotation/validation_table.py
```

## 📝 Citation

```bibtex
@inproceedings{ghiasvand2027mllmcritique,
  title     = {Can MLLMs Critique Like Humans? Evaluating Open-Ended Aesthetic Reasoning in Multimodal Large Language Models},
  author    = {Ghiasvand, Sajjad and Amirizaniani, Maryam and Oskouie, Haniyeh Ehsani and Alizadeh, Mahnoosh and Pedarsani, Ramtin},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## 🙏 Acknowledgements

The benchmark builds on the test split of the Reddit Photo Critique Dataset
([Aestheval](https://github.com/mediatechnologycenter/Aestheval)). Open-weight
models were served through the National Research Platform (NRP).

## 📄 License

Code is released under the [MIT License](LICENSE). Reddit content and images
retrieved with these scripts remain subject to Reddit's terms and their
authors' rights.
