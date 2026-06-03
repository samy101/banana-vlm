cat > /mnt/user-data/outputs/README.md << 'ENDOFREADME'
# BananaVLM: Domain-Adapted Vision–Language Model for Banana Disease Diagnosis



---

## Abstract

Banana diseases are a major cause of agricultural yield loss in tropical and subtropical regions worldwide, yet accurate field diagnosis remains difficult due to the strong visual similarity between many disease classes and the limited availability of trained agronomists in farming communities. Although recent vision–language models (VLMs) have demonstrated strong general-purpose image understanding, they consistently fail at the fine-grained visual patterns required for agricultural disease classification — a finding corroborated by related work in crop-specific VLMs such as PaddyVLM (Arun Kumar, Sangam Kumar Jena, Pandarasamy Arjunan, AAAI AgriAI Workshop 2026).

This repository presents **BananaVLM**, a domain-adapted vision–language model for banana disease diagnosis built on **LLaVA-v1.5-7B** and fine-tuned using **parameter-efficient LoRA adaptation** on **BananaInstruct** — a multimodal instruction-tuning dataset of approximately 80,000 image–question–answer pairs generated via a three-stage automated pipeline from 9,018 banana disease images, without any manual annotation.

BananaVLM achieves **92.31% in-domain classification accuracy** and **96.90% in-domain identification accuracy**, and generalises strongly to an independent out-of-domain test set with **83.28% classification** and **98.38% identification** — surpassing all evaluated open-source and closed-source baselines including Gemini 2.5 Pro by up to **+49.8 percentage points** on in-domain classification.

---

## Table of Contents

- [Motivation](#motivation)
- [Contributions](#contributions)
- [Related Work](#related-work)
- [Repository Structure](#repository-structure)
- [Project Pipeline](#project-pipeline)
- [Setup](#setup)
- [Dataset](#dataset)
- [BananaInstruct — Instruction Dataset Generation](#bananainstructs--instruction-dataset-generation)
- [Model Architecture](#model-architecture)
- [Training Methodology](#training-methodology)
- [Training Configuration](#training-configuration)
- [Run Training](#run-training)
- [Evaluation](#evaluation)
- [Evaluation Scripts](#evaluation-scripts)
- [Results — LoRA Training](#results--lora-training)
- [LoRA vs DoRA Analysis](#lora-vs-dora-analysis)
- [Qualitative Evaluation (G-Eval)](#qualitative-evaluation-g-eval)
- [Human Expert Evaluation](#human-expert-evaluation)
- [Conclusion](#conclusion)
- [Limitations and Future Work](#limitations-and-future-work)
- [Images in This README](#images-in-this-readme)
- [References](#references)

---

## Motivation

Banana is one of the most economically important food crops worldwide, serving as a staple for hundreds of millions of people across Sub-Saharan Africa, South and Southeast Asia, and Latin America. Fungal, bacterial, and viral diseases — including Panama disease (*Fusarium wilt*), Black and Yellow Sigatoka, and Moko (*Banana Xanthomonas wilt*) — can devastate harvests with little warning. Early and accurate diagnosis is critical for limiting spread and reducing crop loss.

Traditional diagnosis depends on on-site expert inspection: a slow, expensive, and geographically constrained process that is impractical for smallholder farming communities. Deep learning classifiers improve automation but only produce disease labels, offering no reasoning, symptom explanation, or actionable guidance. Vision–language models (VLMs) bridge this gap naturally — but general-purpose VLMs trained on internet-scale data lack the domain knowledge required to distinguish visually similar banana diseases reliably.

**BananaVLM** demonstrates that a lightweight 7B-parameter model, domain-adapted via an automated three-stage instruction-tuning pipeline, can surpass frontier proprietary models on this task without any manual annotation.

---

## Contributions

1. **BananaVLM** — A domain-adapted VLM for banana disease diagnosis built on LLaVA-v1.5-7B with LoRA fine-tuning, achieving state-of-the-art performance across 8 disease classes on both in-domain and out-of-domain benchmarks.
2. **BananaInstruct pipeline** — A three-stage automated pipeline that converts raw banana disease images into ~80,000 multimodal instruction-tuning Q&A pairs using LLaVA-1.5-13B and Mistral-7B, with zero manual annotation.
3. **Comprehensive quantitative evaluation** — Benchmarking against 13 open-source and 6 closed-source VLM baselines on both in-domain and out-of-domain test sets across identification and fine-grained classification tasks.
4. **LoRA vs DoRA empirical analysis** — Rigorous comparison showing that LoRA substantially outperforms DoRA for agricultural disease classification, with DoRA in-domain classification *degrading* from 34.50% to 19.45% across training epochs while identification remains unaffected.
5. **Qualitative evaluation** — G-Eval scoring by 9 independent LLM judges across four agronomic dimensions, corroborated by blind human expert evaluation across 990 pairwise comparisons.

---

## Related Work

**PaddyVLM** (Arun Kumar, Sangam Kumar Jena, Pandarasamy Arjunan — AAAI AgriAI Workshop 2026) is the closest parallel work, applying the same LLaVA-v1.5-7B-LoRA + automated instruction tuning paradigm to paddy (rice) disease diagnosis. PaddyVLM trains on PaddyInstruct, derived from the Paddy Doctor dataset (10,407 images, 10 disease classes) and Paddy Pest dataset (5,673 images, 20 pest classes), with descriptions generated by LLaVA-13B, Q&A pairs by Mistral-7B, and expert knowledge refinement by agronomists. PaddyVLM demonstrates that the same automated instruction-tuning strategy generalises across crop types, validating the broader applicability of this domain adaptation approach beyond banana.

BananaVLM extends and complements PaddyVLM by: (1) providing rigorous out-of-domain evaluation on an independent test set, (2) conducting a head-to-head LoRA vs. DoRA ablation, and (3) evaluating against a substantially larger baseline suite including the latest Qwen3-VL and Gemini 3 family models.

---

## Repository Structure

```
banana-vlm
│
├── BananaInstruct
│   ├── attribute.zip              # Per-class disease attribute metadata
│   ├── external_knowledge.zip     # Curated agricultural knowledge per disease
│   ├── data_generation.py         # Three-stage instruction generation pipeline
│   └── data_format_converter.py   # Converts JSONL to LLaVA training format
│
├── dataset
│   ├── banana.zip                 # Preprocessed banana disease image subset
│   └── readme.md
│
├── eval
│   ├── identification.py          # LoRA binary identification eval (LoRA inference via eval_model)
│   ├── classification.py          # LoRA multi-class classification eval (LoRA inference via eval_model)
│   ├── dora_identification.py     # DoRA binary identification eval (DoRA inference via load_pretrained_model + PeftModel)
│   ├── dora_classification.py     # DoRA multi-class classification eval (DoRA inference via load_pretrained_model + PeftModel)
│   ├── qualitative_eval.py        # Side-by-side qualitative comparison of base vs. fine-tuned model outputs (Word report)
│   ├── geval.py                   # G-Eval LLM-as-judge scoring across 9 open-source judge models
│   └── open_source_model_compare.py  # Zero-shot open-source VLM baseline benchmarking via Ollama
│
├── images
│   ├── Slide1.jpg                 # Three-stage BananaInstruct pipeline diagram
│   ├── dataset_overview-1.png     # Sample images per disease class
│   ├── lora_epoch_banana.png      # LoRA epoch-wise performance chart
│   └── dora_plot_bananavlm.png    # DoRA epoch-wise performance chart
│
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

---

## Project Pipeline

```
1. Download banana disease dataset
        ↓
2. Generate BananaInstruct instruction dataset
   (3-stage automated pipeline: LLaVA-13B → Mistral-7B → Mistral-7B)
        ↓
3. Convert dataset to LLaVA training format
        ↓
4. Fine-tune LLaVA-v1.5-7B using LoRA (7 epochs, DeepSpeed ZeRO-2)
        ↓
5. Evaluate on in-domain (10% held-out) and out-of-domain test sets
```

---

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/samy101/banana-vlm.git
cd banana-vlm
```

### 2. Create Environment

```bash
conda create -n bananavlm python=3.10.19
conda activate bananavlm
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Dataset

### Source

The banana disease images are derived from the **Multi-Crop Disease Dataset** (Mendeley Data).

- **Original dataset:** https://data.mendeley.com/datasets/6243z8r6t6/1
- **Preprocessed banana subset:** https://drive.google.com/file/d/1AT8SL4yjpOBOxyyQB3CK-dSCJcssnRjv/view?usp=sharing
- **Out-of-domain test set:** https://drive.google.com/file/d/1GouAfOa2071qS9x_VPSVr_RvLZuSXh_F/view?usp=sharing
### Dataset Overview
<p align="center">
  <img src="images/dataset_overview-1.png" width="500">
</p>

<p align="center">
<b>Figure 1. Sample images showing one representative per disease class, illustrating the visual diversity across the 8 categories and the diagnostic challenge posed by visually similar conditions.
</p>
Sample images showing one representative per disease class, illustrating the visual diversity across the 8 categories and the diagnostic challenge posed by visually similar conditions.

Download and extract the banana subset inside the project directory. Expected folder structure:

```
banana_images/
├── bract_mosaic_virus/
├── cordana/
├── healthy/
├── insect_pest/
├── moko/
├── panama/
├── pestalotiopsis/
├── sigatoka/
└── yellow_and_black_sigatoka/
```

### Training Dataset Statistics

| Disease / Condition     | # Images |
|-------------------------|----------|
| Bract Mosaic Virus      | 399      |
| Cordana                 | 558      |
| Insect Pest             | 688      |
| Moko                    | 445      |
| Panama                  | 1,117    |
| Pestalotiopsis          | 573      |
| Sigatoka                | 1,368    |
| Yellow & Black Sigatoka | 2,791    |
| Healthy                 | 1,079    |
| **Total**               | **9,018** |

The dataset exhibits moderate class imbalance — Yellow & Black Sigatoka is the most represented class (2,791 images) and Bract Mosaic Virus the least (399 images). This imbalance has a direct effect on per-class performance, particularly for the Bunchy Top Insect Pest class.

### In-Domain Test Set (10% stratified held-out)

| Class                   | # Test Images |
|-------------------------|---------------|
| Bract Mosaic Virus      | 40            |
| Bunchy Top Insect Pest  | 61            |
| Cordana                 | 56            |
| Moko                    | 45            |
| Panama                  | 112           |
| Pestalotiopsis          | 58            |
| Sigatoka                | 137           |
| Yellow & Black Sigatoka | 280           |
| **Total**               | **797**       |

### Out-of-Domain Test Set (independent source, unseen during training)

| Class                   | # Test Images |
|-------------------------|---------------|
| Pestalotiopsis          | 173           |
| Cordana                 | 162           |
| Yellow & Black Sigatoka | 90            |
| Insect Pest             | 79            |
| Healthy                 | 86            |
| Moko                    | 55            |
| Bract Mosaic Virus      | 50            |
| Panama                  | 41            |
| **Total**               | **743**       |

---

## BananaInstruct — Instruction Dataset Generation

The **BananaInstruct** pipeline transforms the raw image-only banana disease dataset into a rich multimodal instruction-tuning dataset without any manual annotation. Each image is enriched with symptom descriptions, multi-turn reasoning conversations, and short classification Q&A pairs across three automated stages. The same pipeline architecture was independently validated for paddy disease diagnosis in PaddyVLM (Kumar et al., 2026).

<p align="center">
  <img src="images/Slide1.jpg" width="500">
</p>

<p align="center">
 Three-stage BananaInstruct pipeline diagram: Stage 1 (Image-Grounded Symptom Description via LLaVA-13B) → Stage 2 (Complex Agricultural Q&A via Mistral-7B) → Stage 3 (Short Q&A Label Grounding via Mistral-7B).

---

### Stage 1 — Agricultural Image Description Generation

**Model:** `LLaVA-1.5-13B`

Each banana disease image is passed to a multimodal large language model to generate a detailed natural language description of the visible symptoms. Descriptions are strictly grounded in observable visual features — lesion morphology, chlorosis patterns, necrotic tissue, streak formation, leaf deformation — with no speculation or unsupported inference.

**Prompt Template:**

```
You are an agricultural assistant.
Describe visible symptoms in this image of a {crop} plant
affected by {disease}. Focus only on what is visible.
```

**Example Output:**

```
The image shows a banana leaf with elongated dark streaks and irregular
black lesions surrounded by yellow discoloration. Several portions of the
leaf appear necrotic and dried, indicating severe fungal damage that
reduces the photosynthetic capacity of the plant.
```

These descriptions serve as the semantic foundation for both Stage 2 and Stage 3 generation.

---

### Stage 2 — Complex Agricultural Q&A Generation

**Model:** `Mistral-7B`

Multi-turn conversational supervision is generated by combining the Stage 1 description with structured disease attributes, crop metadata, and curated external agricultural knowledge sourced from university extension publications, plant pathology reports, and technical agronomic documentation.

Between 3 and 5 Q&A pairs are generated per image, covering:
- Symptom interpretation and visual differential diagnosis
- Disease progression mechanics and environmental triggers
- Spread mechanisms and infection cycles
- Integrated pest management strategies and treatment options

**Prompt Template:**

```
You are an AI assistant specialized in agricultural topics.

Generate exactly 3 to 5 Q&A pairs.
Each question must begin with "Q:" and each answer with "A:".
Do not include any text outside Q&A.

Instructions:
- Focus on visible plant details.
- No speculation.
- No dataset references.
- No scientific names.

Context:
Crop: {crop}
Disease: {disease}
Image Description: {description}
Attributes: {attributes}
External Knowledge: {external_knowledge}
```

**Example Output:**

```
Q: What disease symptoms are visible on the leaf?
A: The leaf shows dark streaks, yellow discoloration, and necrotic lesions.

Q: How does this disease affect the banana plant?
A: The damaged leaf tissue reduces the photosynthetic area, weakening
   plant growth and reducing fruit yield.

Q: What environmental conditions favour this disease?
A: High humidity and prolonged leaf wetness promote spore germination
   and disease development.

Q: How is this disease spread between plants?
A: It spreads through fungal spores carried by wind and rain splash
   from infected to healthy plants.

Q: What management actions can reduce crop loss?
A: Removing infected leaves, applying approved fungicides, and
   ensuring good field drainage are effective management strategies.
```

---

### Stage 3 — Short Q&A Label Grounding

**Model:** `Mistral-7B`

Short classification-oriented Q&A pairs are generated to strengthen the model's disease label grounding and improve discrimination between visually similar classes. Answers are intentionally single-word and deterministic — reinforcing precise category associations necessary for fine-grained classification.

**Prompt Template:**

```
You are a helpful agricultural tutor.

Generate 3–5 short Q&A pairs.

Rules:
- Start each question with "Q:" and answer with "A:".
- Answers must be single words only.
- No explanations.

Context:
Crop: {crop}
Disease: {disease}
```

**Example Output:**

```
Q: What crop is shown in the image?
A: Banana

Q: Is the plant healthy or diseased?
A: Diseased

Q: What disease is present on the leaf?
A: Sigatoka

Q: What plant part is affected?
A: Leaf
```

---

### Final BananaInstruct Dataset

After all three stages, each record is stored in JSONL format containing: image path, Stage 1 symptom description, Stage 2 multi-turn conversation, and Stage 3 short Q&A pairs. A random subset per disease class was reviewed by agricultural domain experts for factual and agronomic correctness. Generation was executed on an NVIDIA RTX 5090 GPU.

Output file: `banana_disease.jsonl`

| Statistic           | Value         |
|---------------------|---------------|
| Source images       | 9,018         |
| Q&A pairs (approx.) | ~80,000       |
| Generation hardware | NVIDIA RTX 5090 |

---

## 6. Convert Dataset to LLaVA Format

The generated JSONL must be converted to the official LLaVA conversation format before training.

Open `data_format_converter.py` and set:

```python
INPUT_FILE  = "banana_disease.jsonl"
OUTPUT_FILE = "banana.json"
```

Run:

```bash
python data_format_converter.py
```

The output `banana.json` is directly compatible with LLaVA training scripts.

---

## Model Architecture

BananaVLM is built on **LLaVA-v1.5-7B**, combining three components:

- **Vision Encoder:** CLIP ViT-L/14 at 336×336 resolution — encodes input images into visual feature tokens representing spatial and semantic content.
- **Projection Layer:** A two-layer MLP that maps visual tokens into the language model's embedding space, bridging the vision and language modalities.
- **Language Model:** Vicuna-7B (LLaMA-2 based) — generates natural language responses conditioned on both visual tokens and the instruction prompt.

During fine-tuning, LoRA adapters are applied to the attention layers of Vicuna-7B. The MLP projection head is also fine-tuned at the same learning rate to adapt the visual-to-language mapping to the agricultural domain. The CLIP vision encoder is kept frozen throughout training.

---

## Training Methodology

### Why Parameter-Efficient Fine-Tuning?

Full fine-tuning of a 7B parameter model requires tens of gigabytes of GPU VRAM and is computationally prohibitive on standard research hardware. **Low-Rank Adaptation (LoRA)** addresses this by freezing all pretrained weights and introducing a small number of trainable low-rank decomposition matrices into the attention layers only.

For a pretrained weight matrix W₀ ∈ ℝ^(d×k), LoRA parameterises the update as:

```
W = W₀ + ΔW = W₀ + B·A
```

where B ∈ ℝ^(d×r) and A ∈ ℝ^(r×k) are the trainable matrices, r ≪ min(d, k) is the LoRA rank, and W₀ is kept frozen. The effective trainable parameter count is r(d + k) per layer — orders of magnitude smaller than full fine-tuning, enabling single-GPU training.

### LLaVA Framework Setup

```bash
git clone https://github.com/haotian-liu/LLaVA.git
cd LLaVA

conda create -n llava python=3.10 -y
conda activate llava

pip install --upgrade pip
pip install -e .
pip install -e ".[train]"
pip install flash-attn --no-build-isolation
```

### Prepare Training Data

Copy the image folder and annotation file into `LLaVA/playground/data/`:

```
LLaVA/playground/data/
├── banana/          ←  banana_images/ folder
└── banana.json      ←  converted annotation file
```

### Configure Training Script

Open `scripts/v1_5/finetune_task_lora.sh` and update:

```bash
--data_path ./playground/data/banana.json \
--image_folder ./playground/data/
```

---

## Training Configuration

BananaVLM uses LoRA fine-tuning with **DeepSpeed ZeRO-2** for memory-efficient single-GPU training.

| Parameter             | Value                        |
|-----------------------|------------------------------|
| Base Model            | LLaVA-v1.5-7B                |
| Vision Encoder        | CLIP ViT-L/14-336            |
| LoRA Rank (r)         | 64                           |
| LoRA Alpha (α)        | 16                           |
| LoRA Dropout          | 0.05                         |
| Training Epochs       | 7                            |
| Learning Rate         | 2 × 10⁻⁵                     |
| Projector LR          | 2 × 10⁻⁵                     |
| Batch Size            | 1                            |
| Gradient Accumulation | 2 (effective batch size: 2)  |
| LR Scheduler          | Cosine                       |
| Warmup Ratio          | 0.03                         |
| Weight Decay          | 0.01                         |
| Max Sequence Length   | 1,024 tokens                 |
| Precision             | BF16 + TF32                  |
| Optimiser             | DeepSpeed ZeRO-2             |
| Hardware              | 1 × NVIDIA RTX A6000 (48 GB) |

---

## Run Training

```bash
bash scripts/v1_5/finetune_task_lora.sh
```

LoRA weights are saved under `checkpoints/` after each epoch and can be evaluated independently.

---

## Evaluation

Evaluation is performed on two held-out test sets:

- **In-Domain (ID):** 10% stratified split from the same distribution as training (797 images).
- **Out-of-Domain (OOD):** An independent dataset from a separate source, not seen during training (743 images).

Two tasks are evaluated:

- **Identification** — Binary Healthy vs. Diseased classification. Metrics: accuracy, precision, recall, F1-score.
- **Classification** — Fine-grained 8-class disease prediction. Metrics: per-class precision, recall, F1, overall accuracy.

All evaluation uses **substring matching** between the model's predicted text and ground truth labels.

---

## Evaluation Scripts

All evaluation scripts are located in the `eval/` directory. Each script targets a specific combination of adapter type (LoRA or DoRA), task (identification or classification), and evaluation mode (quantitative or qualitative).

---

### `identification.py` — LoRA Binary Disease Identification

Evaluates a **LoRA fine-tuned** BananaVLM checkpoint on the **binary identification task** (Healthy vs. Diseased). The model is queried with the fixed prompt `"Is this crop diseased or not? Answer only yes or no."` and the free-text response is mapped to `disease` (if "yes" appears) or `healthy` (if "no" appears).

Inference runs through LLaVA's `eval_model` function, which loads LoRA weights in the standard merged manner. The model is reloaded per image via `eval_model`, making it straightforward but slower than batch inference. stdout is redirected to capture the model's text output, and the last non-empty line is taken as the prediction.

**Metrics computed:** accuracy, precision, recall, F1, TP/TN/FP/FN, average latency (sec/image), throughput (images/sec), peak GPU memory (MB).

Results are checkpointed to CSV every 5 images and a final timestamped report is written to `./binary_crop_reports/`.

```bash
python eval/identification.py
```

---

### `classification.py` — LoRA Multi-Class Disease Classification

Evaluates a **LoRA fine-tuned** BananaVLM checkpoint on **fine-grained multi-class classification**. The prompt is dynamically constructed from the disease folder names present in the dataset directory: `"Choose the correct disease from: [class1, class2, ...]. Return ONLY one label from the list."` This ensures the model always receives the valid label set for the crop being evaluated.

Inference uses LLaVA's `eval_model`, with stdout capture to retrieve the predicted label. Prediction matching uses substring overlap — the model's raw free-text output is compared against ground truth via exact substring, Jaccard token overlap (threshold 0.5), and SequenceMatcher similarity (threshold 0.6), accepting a match if any criterion is met.

**Metrics computed:** sklearn `classification_report` (per-class precision, recall, F1), confusion matrix, macro AUC-ROC, average latency, throughput, peak GPU memory.

Results are checkpointed every 5 images and a final CSV report is saved to `./crop_reports/`.

```bash
python eval/classification.py
```

---

### `dora_identification.py` — DoRA Binary Disease Identification

Evaluates a **DoRA fine-tuned** checkpoint on the **binary identification task**. Unlike the LoRA scripts which use `eval_model`, DoRA requires a custom loading sequence: the base model is first loaded via `load_pretrained_model`, then `non_lora_trainables.bin` is applied via `load_state_dict`, and finally `PeftModel.from_pretrained` is called to attach the DoRA adapter. The model is cast to `float16` and set to eval mode.

Because DoRA loads the model in full on first call and inference is run per-image (no batching), this script is memory-intensive (~14.8 GB VRAM at fp16). The model is **reloaded from scratch for every image** in the current implementation — matching the pattern used during the paper's DoRA ablation runs.

The same prompt, output parsing logic, and metrics as `identification.py` apply. Results are saved to `./binary_crop_reports/`.

```bash
python eval/dora_identification.py
```

---

### `dora_classification.py` — DoRA Multi-Class Disease Classification

Evaluates a **DoRA fine-tuned** checkpoint on **fine-grained multi-class classification**. Uses the same DoRA loading sequence as `dora_identification.py` (`load_pretrained_model` → `non_lora_trainables.bin` → `PeftModel`), but the primary version of this script loads the model **once per crop** (stored as `tokenizer, model, image_processor`) and reuses it across all images in that crop's folder — making inference significantly faster than reloading per image.

The classification prompt asks the model to identify the disease from a fixed label `"Identify the disease present in this crop image. Respond with only the disease name."`, with matching via the same multi-criterion fuzzy match used in `classification.py`.

**Metrics computed:** overall accuracy, average latency, throughput, average GPU delta per inference.

Results are checkpointed every 5 images and saved to `./crop_reports/`.

```bash
python eval/dora_classification.py
```

---

### `qualitative_eval.py` — Side-by-Side Qualitative Comparison (Word Report)

Generates a **side-by-side qualitative comparison** between the base LLaVA-v1.5-7B model and the LoRA fine-tuned BananaVLM on open-ended disease description. The prompt used is `"see the image and tell me what type of disease, visible symptoms and possible solution?"`, eliciting detailed natural language responses from both models.

The script samples a balanced set of 200 images across all disease classes (configurable via `TOTAL_SAMPLES`) using `random.seed(42)` for reproducibility, with `per_class = total_samples // num_classes` images drawn from each folder. Both models are queried sequentially for each image via `eval_model`. GPU memory and utilisation are tracked before and after each inference using `nvidia-smi`.

Output is saved in two formats:
- `banana_eval_results.csv` — raw outputs from both models per image with ground truth label
- `banana_report.docx` — a formatted Word document embedding the input image alongside both model responses, suitable for human expert review

```bash
python eval/qualitative_eval.py
```

---

### `geval.py` — G-Eval LLM-as-Judge Scoring

Implements the **G-Eval evaluation protocol** to score BananaVLM and the base model outputs across four agronomic dimensions using 9 independent open-source LLM judges running locally via [Ollama](https://ollama.com/). The judges evaluated are: `qwen2.5:7b`, `qwen2.5:14b`, `qwen2.5:32b`, `qwen2.5:72b`, `mixtral:latest`, `mistral:latest`, `mistral-small:latest`, `llama3.1:latest`, and `gemma3:12b`.

Each judge is given: the ground truth class label, structured disease attributes loaded from per-class `.txt` files in `gt_groundnut/`, and both model outputs from the qualitative eval CSV. It scores each model on a 0–5 Likert scale across four dimensions — disease identification, classification accuracy, visible symptoms, and management strategy — and declares an overall winner (`A` for base model, `B` for BananaVLM).

The judge prompt requests **strict JSON output only**; responses are parsed with `json.loads` after extracting the outermost `{}` block. Up to 3 retries are attempted per sample on parse failure. Results are checkpointed every 5 samples per judge model and a final aggregated CSV and human-readable summary `.txt` file are written.

**Output files:**
- `multi_llm_comparison_groundnut.csv` — per-judge averaged scores across all four dimensions plus win rate
- `final_llm_results_groundnut.txt` — formatted summary table

```bash
python eval/geval.py
```

> **Note:** Requires Ollama running locally with all 9 judge models pulled. Run `ollama pull <model_name>` for each model before executing.

---

### `open_source_model_compare.py` — Zero-Shot Open-Source VLM Baseline Benchmarking

Benchmarks **zero-shot open-source VLMs** on both the identification and classification tasks to establish baseline comparisons against BananaVLM. Models are queried via the Ollama API using base64-encoded images, with no fine-tuning or domain adaptation applied.

Two task modes are supported, selected via the `tasks` list:
- **`"id"` (identification):** prompt `"Tell whether the plant shown is healthy or not. Answer strictly yes if the plant is diseased, and no if it is healthy."` — matched via the same `get_gt` / `get_pred` binary logic as `identification.py`.
- **`"cls"` (classification):** prompt `"Identify the disease present in this crop image. Respond with only the disease name."` — matched via the multi-criterion fuzzy match (`check_match`) used in `classification.py`.

Results per model and task are saved to `results/<model_name>_<task>_results.csv`, and overall accuracy for each run is appended to `accuracy.txt`.

To add or swap models, update the `models` list:

```python
models = ["mapler/llama3-llava-next-8b"]  # Add any Ollama-compatible VLM
```

```bash
python eval/open_source_model_compare.py
```

> **Note:** Requires Ollama running locally with the target models available. The dataset directory is set to `DATASET_DIR` (defaults to the in-domain split).

---

### Evaluation Script Summary

| Script | Adapter | Task | Inference Backend | Output |
|---|---|---|---|---|
| `identification.py` | LoRA | Binary ID | `eval_model` | CSV (metrics) |
| `classification.py` | LoRA | Multi-class | `eval_model` | CSV (metrics + report) |
| `dora_identification.py` | DoRA | Binary ID | `load_pretrained_model` + PeftModel | CSV (metrics) |
| `dora_classification.py` | DoRA | Multi-class | `load_pretrained_model` + PeftModel | CSV (metrics) |
| `qualitative_eval.py` | LoRA | Open-ended QA | `eval_model` | CSV + DOCX |
| `geval.py` | — | LLM-as-judge | Ollama API | CSV + TXT |
| `open_source_model_compare.py` | None (zero-shot) | ID + Classification | Ollama API | CSV + TXT |

---

## Results — LoRA Training

### Epoch-wise Performance

> 📸 **`images/lora_epoch_banana.png`**

![LoRA Epoch-wise Performance Analysis](images/lora_epoch_banana.png)

*The chart shows four trajectories across epochs 3, 5, and 7. In-domain classification (blue solid) rises steeply from 63.61% → 91.31% → 92.31%, confirming continued fine-grained learning. OOD classification (orange dashed) shows a strong late improvement: 63.61% → 65.75% → 83.28%, annotated in the chart as "Strong Improvement in OOD Classification Accuracy". Both identification lines (green solid and red dashed) remain consistently high throughout (≥96.90%), indicating binary disease detection converges well before multi-class classification.*

| Epoch | ID Classification (%) | OOD Classification (%) | ID Identification (%) | OOD Identification (%) |
|-------|-----------------------|------------------------|-----------------------|------------------------|
| 3     | 63.61                 | ~63.61                 | 97.67                 | 99.73                  |
| 5     | 91.31                 | 65.75                  | 97.23                 | 99.60                  |
| **7** | **92.31**             | **83.28**              | **96.90**             | **98.38**              |

**Key observations:**
- Classification improves substantially with more epochs; Epoch 7 is optimal.
- OOD classification shows a particularly large jump between Epoch 5 and 7 (+17.5 pp), consistent with the model consolidating disease-discriminative features that transfer across domains.
- Identification accuracy is already near-ceiling by Epoch 3, confirming binary detection is a simpler task that domain fine-tuning resolves early.

---

### In-Domain Results — Epoch 7

#### Per-Class Classification Report

| Class                   | Precision | Recall | F1-Score | Support |
|-------------------------|-----------|--------|----------|---------|
| Bract Mosaic Virus      | 0.97      | 0.95   | 0.96     | 40      |
| Bunchy Top Insect Pest  | 0.90      | 0.44   | 0.59     | 61      |
| Cordana                 | 0.96      | 0.93   | 0.95     | 56      |
| Moko                    | 1.00      | 0.96   | 0.98     | 45      |
| Panama                  | 0.95      | 0.91   | 0.93     | 112     |
| Pestalotiopsis          | 1.00      | 0.88   | 0.94     | 58      |
| Sigatoka                | 0.99      | 0.99   | 0.99     | 137     |
| Yellow & Black Sigatoka | 0.95      | 0.99   | 0.97     | 280     |
| **Overall Accuracy**    |           |        |          | **92.31%** |

Six of eight classes achieve F1 ≥ 0.93. The lowest-performing class is **Bunchy Top Insect Pest** (F1: 0.59, Recall: 0.44). This is attributable to two compounding factors: relatively limited training representation, and the visual heterogeneity of insect damage patterns — which can resemble early-stage healthy tissue or mild nutrient stress rather than a discrete disease signature.

#### Identification Report (In-Domain)

| Metric    | Value      |
|-----------|------------|
| Accuracy  | **96.91%** |
| Precision | 0.9661     |
| Recall    | **1.0000** |
| F1-Score  | 0.9827     |

The model achieves **perfect recall (1.0000)** on the in-domain identification task — every diseased plant in the test set is correctly flagged as diseased, with zero false negatives. This is the most safety-critical property for a field deployment system, where missing a disease (false negative) is far more costly than a spurious alert.

---

### Out-of-Domain Results — Epoch 7

#### Per-Class Classification Report

| Class                        | Precision | Recall | F1-Score | Support |
|------------------------------|-----------|--------|----------|---------|
| Cordana                      | 0.9933    | 0.9198 | 0.9551   | 162     |
| Pestalotiopsis               | 0.9568    | 0.7688 | 0.8526   | 173     |
| Moko                         | 0.9483    | 1.0000 | 0.9735   | 55      |
| Panama                       | 0.7400    | 0.9024 | 0.8132   | 41      |
| Bract Mosaic Virus           | 0.6712    | 0.9800 | 0.7967   | 50      |
| Yellow & Black Sigatoka      | 0.5732    | 1.0000 | 0.7287   | 90      |
| Insect Pest                  | 1.0000    | 0.2532 | 0.4040   | 79      |
| **Overall Accuracy**         |           |        |          | **83.28%** |

Cordana and Moko show strong out-of-domain generalisation (F1: 0.955 and 0.974). The most challenging OOD class is **Insect Pest** (F1: 0.404, Recall: 0.253) — when the model predicts Insect Pest it is always correct (Precision: 1.000), but it misses the majority of instances, reflecting that insect damage patterns vary considerably across the training and evaluation sources.

#### Identification Report (Out-of-Domain)

| Metric    | Value      |
|-----------|------------|
| Accuracy  | **98.38%** |
| Precision | 0.9864     |
| Recall    | 0.9954     |
| F1-Score  | 0.9909     |

Identification generalises exceptionally well to the OOD test set, demonstrating that the binary healthy-vs-diseased distinction learned during fine-tuning is robust to domain shift.

---

### Comparison with Open-Source VLMs

| Model                  | ID Identification (%) | ID Classification (%) | OOD Identification (%) | OOD Classification (%) |
|------------------------|----------------------|-----------------------|------------------------|------------------------|
| LLaVA-7B               | 67.40                | 12.15                 | 27.55                  | 9.59                   |
| LLaVA-13B              | 68.95                | 10.72                 | 7.61                   | 20.85                  |
| LLaVA-34B              | 80.44                | 8.73                  | 79.15                  | 17.35                  |
| Qwen2.5-VL-7B          | 71.05                | 0.00                  | 90.72                  | 21.92                  |
| Qwen3-VL-8B            | 85.97                | 12.04                 | 99.24                  | 21.46                  |
| Qwen3-VL-32B           | 85.52                | 9.72                  | 99.70                  | 18.57                  |
| Qwen2.5-VL-72B         | 82.54                | 8.95                  | 98.63                  | 17.05                  |
| LLaMA3-LLaVA-Next-8B  | 56.80                | 11.16                 | 14.61                  | 10.96                  |
| Granite3.2-Vision      | 80.66                | 0.11                  | 2.44                   | 31.81                  |
| Gemma3-4B              | 89.72                | 12.49                 | 100.00                 | 14.92                  |
| Gemma3-12B             | 90.94                | 4.86                  | 99.70                  | 15.22                  |
| LLaVA-Phi3-3.8B        | 17.57                | 2.32                  | 11.87                  | 27.70                  |
| MiniCPM-V              | 92.27                | 11.60                 | 43.68                  | 23.29                  |
| **BananaVLM (Ours)**   | **96.90**            | **92.31**             | **98.38**              | **83.28**              |

### Comparison with Closed-Source VLMs

| Model                  | ID Identification (%) | ID Classification (%) | OOD Identification (%) | OOD Classification (%) |
|------------------------|----------------------|-----------------------|------------------------|------------------------|
| Gemini 2.5 Flash Lite  | 90.01                | 22.98                 | 97.14                  | 13.24                  |
| Gemini 2.5 Flash       | 91.22                | 40.87                 | 93.36                  | 14.76                  |
| Gemini 2.5 Pro         | 93.22                | 42.42                 | 95.01                  | 20.09                  |
| Gemini 3 Flash Preview | 93.90                | 40.08                 | 96.44                  | 23.90                  |
| Gemini 3.1 Flash Lite  | 92.90                | 42.28                 | 98.10                  | 13.85                  |
| **BananaVLM (Ours)**   | **96.90**            | **92.31**             | **98.38**              | **83.28**              |

**Key insight:** Every general-purpose VLM — regardless of model size or whether it is open-source or a frontier proprietary system — fails at fine-grained banana disease *classification*. The best closed-source baseline (Gemini 2.5 Pro) reaches only 42.42% in-domain classification. BananaVLM surpasses it by **+49.9 percentage points** in-domain and **+63.2 pp** out-of-domain. Scaling alone does not close this gap: Qwen2.5-VL-72B (72 billion parameters, zero-shot) achieves only 8.95% in-domain classification. Domain-specific instruction tuning is the decisive factor.

---

## LoRA vs DoRA Analysis

Weight-Decomposed Low-Rank Adaptation (DoRA) decomposes the pretrained weight matrix into a magnitude component and a direction component, updating direction via LoRA while treating magnitude as a separately trainable scalar. In theory, this more closely mimics full fine-tuning behaviour. In practice, the results tell a different story for multi-class agricultural disease classification.

Both methods were trained with identical hyperparameters (rank 64, alpha 16, 7 epochs, same dataset and hardware) for a rigorous comparison.

### DoRA — Epoch-wise Performance


![DoRA Epoch-wise Performance](images/dora_plot_bananavlm.png)

| Epoch | ID Classification (%) | OOD Classification (%) | ID Identification (%) | OOD Identification (%) |
|-------|-----------------------|------------------------|-----------------------|------------------------|
| 3     | 34.50                 | ~9.00                  | 97.67                 | 99.32                  |
| 5     | 29.23                 | 8.98                   | 97.23                 | 99.59                  |
| 7     | **19.45**             | **8.83**               | 96.90                 | 99.73                  |

DoRA's in-domain classification accuracy *degrades* from 34.50% at Epoch 3 to 19.45% at Epoch 7 — a decline of **−15.05 pp** over training. OOD classification similarly stagnates at ~8.9% throughout. Critically, identification accuracy under DoRA remains as high as under LoRA (≥96.90%), confirming that the failure is specific to multi-class discrimination and not a general failure to learn.

---

### LoRA vs DoRA — Direct Comparison

| Method   | ID Classification (%) | OOD Classification (%) | ID Identification (%) | OOD Identification (%) |
|----------|-----------------------|------------------------|-----------------------|------------------------|
| **LoRA** | **92.31**             | **83.28**              | 96.90                 | 98.38                  |
| DoRA     | 19.45 *(degrades)*    | 8.83                   | 96.90                 | 99.73                  |

**Analysis:** DoRA's weight decomposition into magnitude and direction components introduces optimisation instability that is fatal for fine-grained multi-class disease classification. Small errors in the learned magnitude component appear to amplify misclassifications between visually similar disease classes — for instance, Sigatoka vs. Yellow & Black Sigatoka, or Cordana vs. Panama — where precise feature calibration is required. The identification task (binary Healthy vs. Diseased) is coarser and is not sensitive to these magnitude errors, which is why identification accuracy remains high and stable under both methods.

**LoRA is used for all final BananaVLM models.**

---

## Qualitative Evaluation (G-Eval)

Beyond numerical accuracy, the quality of the model's natural language responses is assessed using the **G-Eval prompting strategy**: nine independent open-source LLM judges score model outputs on a 1–5 Likert scale across four agronomic dimensions. The Win Rate represents the fraction of pairwise comparisons where BananaVLM is preferred over the base LLaVA-v1.5-7B model.

| Dimension           | Description                                               |
|---------------------|-----------------------------------------------------------|
| Disease ID          | Correctness and specificity of disease identification     |
| Classification      | Accuracy of fine-grained disease class assignment         |
| Symptom Description | Quality and observational precision of symptom narration  |
| Management          | Relevance and accuracy of treatment/management guidance   |

### BananaVLM G-Eval Results

| Judge Model   | Base ID | BananaVLM ID | Base Cls | BananaVLM Cls | Base Symptoms | BananaVLM Symptoms | Base Mgmt | BananaVLM Mgmt | Win Rate |
|---------------|---------|--------------|----------|----------------|---------------|-------------------|-----------|----------------|----------|
| Llama 3.1     | 1.47    | 4.28         | 1.87     | 4.45           | 2.86          | 4.63              | 2.87      | 4.61           | 0.92     |
| Mistral       | 1.16    | 4.72         | 1.13     | 4.46           | 2.60          | 4.23              | 2.79      | 3.97           | 0.83     |
| Mistral-Small | 0.72    | 3.70         | 0.80     | 3.57           | 2.17          | 3.95              | 2.93      | 3.75           | 0.89     |
| Gemma3-12B    | 1.17    | 3.70         | 1.01     | 3.61           | 2.03          | 3.68              | 2.25      | 3.70           | 0.96     |
| Qwen2.5-14B   | 0.81    | 3.87         | 0.55     | 3.56           | 1.48          | 3.86              | 2.75      | 3.81           | 0.90     |
| Qwen2.5-32B   | 1.27    | 3.53         | 0.98     | 3.30           | 1.95          | 3.57              | 3.03      | 3.66           | 0.82     |
| Qwen2.5-7B    | 1.33    | 3.68         | 1.07     | 3.18           | 2.18          | 4.01              | 2.47      | 3.58           | 0.81     |
| Qwen2.5-72B   | 1.19    | 3.56         | 0.62     | 3.20           | 2.14          | 3.66              | 2.89      | 3.85           | 0.87     |
| Mixtral       | 1.90    | 4.37         | 1.45     | 4.27           | 2.43          | 4.63              | 2.33      | 4.37           | 0.96     |

BananaVLM is preferred in **81–96% of all pairwise comparisons** across every judge and every evaluation dimension. The consistent scoring lift across all four dimensions — not just classification — confirms that domain fine-tuning improves the overall quality, agronomic accuracy, and practical utility of the model's responses, not just its label prediction accuracy.

---

## Human Expert Evaluation

Five domain experts in agronomy and plant pathology independently reviewed **198 pairwise comparisons** between base model and BananaVLM outputs under a **strict blind evaluation protocol** — evaluators were not told which response came from which model. They selected the response they considered more accurate, complete, and agronomically actionable.

| Evaluator     | Base Model    | BananaVLM     | Win Rate    |
|---------------|---------------|---------------|-------------|
| Evaluator 1   | 1 / 198       | 197 / 198     | 99.49%      |
| Evaluator 2   | 0 / 198       | 198 / 198     | **100.00%** |
| Evaluator 3   | 7 / 198       | 191 / 198     | 96.46%      |
| Evaluator 4   | 4 / 198       | 194 / 198     | 97.98%      |
| Evaluator 5   | 3 / 198       | 195 / 198     | 98.48%      |
| **Aggregate** | **15 / 990**  | **975 / 990** | **98.48%**  |

Human agronomists preferred BananaVLM in **98.48% of all comparisons** (975 out of 990 total). The near-unanimous agreement across five independent evaluators — closely corroborated by automated G-Eval win rates of 0.81–0.96 across nine LLM judges — provides strong convergent validity confirming the practical agronomic utility introduced by domain fine-tuning.

---

## Conclusion

BananaVLM demonstrates that **targeted domain adaptation through automated instruction tuning is a highly effective and scalable strategy for agricultural AI**, capable of surpassing much larger general-purpose models. Key findings:

- **LoRA substantially outperforms DoRA for multi-class disease classification** (92.31% vs. 19.45% in-domain). DoRA identification accuracy remains high (96.90%), confirming the failure is specific to fine-grained class discrimination — not a general learning failure.
- **Perfect recall on in-domain identification** (1.0000) — every diseased plant is correctly flagged, with zero false negatives. This is the most critical property for field deployment.
- **Strong OOD generalisation** — BananaVLM retains 83.28% classification accuracy and 98.38% identification on a fully independent dataset, showing domain adaptation generalises beyond the training distribution.
- **Domain adaptation decisively outperforms scale** — BananaVLM (7B parameters, fine-tuned) exceeds Gemini 2.5 Pro by +49.9 pp on in-domain classification and +63.2 pp OOD, and outperforms a 72B zero-shot model by more than 83 pp. Fine-tuning on domain-specific instruction data is the decisive factor; raw model scale does not compensate.
- **Expert validation confirms practical utility** — Human agronomists preferred BananaVLM in 98.48% of 990 blind comparisons, corroborated by G-Eval win rates of 0.81–0.96 across nine independent LLM judges.

---

## Limitations and Future Work

- **Bunchy Top Insect Pest generalisation:** The lowest-performing class (in-domain F1: 0.59, OOD recall: 0.253) requires targeted augmentation, synthetic data generation, or few-shot adaptation strategies. Insect damage is visually heterogeneous and does not follow the discrete lesion patterns typical of fungal and bacterial diseases.
- **Banana variety coverage:** The dataset covers standard Cavendish-type bananas; performance on other commercially important varieties (Gros Michel, Plantain, Red Banana) remains untested.
- **Multilingual and low-resource deployment:** Adapting for multilingual instruction tuning and on-device deployment via 4-bit quantisation would substantially increase accessibility for smallholder farmers in developing regions.
- **Continual learning:** A continual learning framework would allow incremental model updates as new disease variants or regional strains emerge without full retraining.
- **Mobile field deployment:** Integration into a mobile application with real-time inference, GPS-tagged disease reporting, offline operation mode, and agronomist feedback loops is an important direction for translating research into practical impact.
- **Crop extension:** The same three-stage BananaInstruct pipeline can be directly applied to other staple crops. This has already been demonstrated for paddy (PaddyVLM, Kumar et al. 2026) and groundnut (GroundnutVLM), validating the pipeline's generalisability.

---


---

## References

- [LLaVA Official Repository](https://github.com/haotian-liu/LLaVA)
- [Ollama](https://ollama.com/)
- [Multi-Crop Disease Dataset (Mendeley)](https://data.mendeley.com/datasets/6243z8r6t6/1)
- Arun Kumar, Sangam Kumar Jena, Pandarasamy Arjunan (2026). PaddyVLM: An Expert-tuned Vision-Language Model for Paddy Disease Diagnosis. *AAAI Workshop on AI in Agriculture (AgriAI 2026).*
- Liu et al. (2023). Visual Instruction Tuning. *NeurIPS.*
- Liu et al. (2024). Improved Baselines with Visual Instruction Tuning. *CVPR.*
- Hu et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR.*
- Liu et al. (2024). DoRA: Weight-Decomposed Low-Rank Adaptation. *arXiv:2402.09353.*
- Liu et al. (2023). G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment. *EMNLP.*
- Rajbhandari et al. (2020). ZeRO: Memory Optimizations Toward Training Trillion Parameter Models. *SC20.*
ENDOFREADME
Output

exit code 0
Done
