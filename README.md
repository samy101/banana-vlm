# BananaVLM: Domain-Adapted Vision–Language Model for Banana Disease Diagnosis

[![arXiv](https://img.shields.io/badge/arXiv-2609.25040-B31B1B.svg)](https://arxiv.org/abs/2609.25040)



<img width="675" height="765" alt="image" src="https://github.com/user-attachments/assets/8e9a7111-1028-4f1a-ab83-5e0d8da6495b" />


## Abstract

Banana diseases are a major cause of agricultural yield loss in tropical and subtropical regions worldwide, yet accurate field diagnosis remains difficult due to the strong visual similarity between many disease classes and the limited availability of trained agronomists in farming communities. Although recent vision–language models (VLMs) have demonstrated strong general-purpose image understanding, they consistently fail at the fine-grained visual patterns required for agricultural disease classification — a finding corroborated by related work in crop-specific VLMs such as PaddyVLM (Arun Kumar, Sangam Kumar Jena, Pandarasamy Arjunan, AAAI AgriAI Workshop 2026).

This repository presents **BananaVLM**, a domain-adapted vision–language model for banana disease diagnosis built on **LLaVA-v1.5-7B** and fine-tuned using **parameter-efficient LoRA adaptation** on **BananaInstruct** — a multimodal instruction-tuning dataset of approximately 80,000 image–question–answer pairs generated via a three-stage automated pipeline from 9,018 banana disease images, without any manual annotation.

BananaVLM achieves **92.31% in-domain classification accuracy** and **96.90% in-domain identification accuracy**, and generalises strongly to an independent out-of-domain test set with **83.28% classification** and **98.38% identification** — surpassing all evaluated open-source and closed-source baselines including Gemini 2.5 Pro by up to **+49.8 percentage points** on in-domain classification.

---

## Table of Contents

- [Background](#background)
- [Motivation](#motivation)
- [Problem Statement](#problem-statement)
- [Limitations of Existing Approaches](#limitations-of-existing-approaches)
- [Proposed Approach — BananaVLM](#proposed-approach--bananavlm)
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
- [References](#references)

---

## Background

Agriculture underpins the food security and livelihoods of billions of people worldwide, yet it remains acutely vulnerable to crop diseases. The Food and Agriculture Organization (FAO) estimates that plant diseases, pests, and pathogens are responsible for **20–40% of global crop losses** every year — a staggering toll that disproportionately impacts smallholder farmers and developing economies with the fewest resources to respond.

The challenge is not merely economic. As global population is projected to reach nearly 10 billion by 2050, sustaining sufficient agricultural output will require dramatically reducing these preventable losses. Yet the tools available to farmers in the field remain fundamentally unchanged: either wait for a trained agronomist to inspect the plant in person, or rely on experience and intuition. In large parts of sub-Saharan Africa, South Asia, and Southeast Asia — where banana is a critical staple and cash crop — there is roughly **one agricultural extension officer for every 1,000–3,000 farming households**. Timely expert diagnosis is simply not available at scale.

The consequences of delayed or incorrect diagnosis cascade quickly. A fungal infection identified a week late can spread to an entire field. A viral disease misidentified as a nutrient deficiency receives the wrong treatment. A farmer who cannot name the disease cannot source the correct fungicide, cannot follow quarantine protocols, and cannot report an outbreak to regional authorities. Each missed diagnosis is a compounding failure — agronomic, economic, and systemic.

>  **Banana** is the world's most consumed fruit and a dietary staple for over 400 million people across Sub-Saharan Africa, South and Southeast Asia, and Latin America. It is threatened by at least eight major diseases — including Fusarium wilt (Panama disease), Black and Yellow Sigatoka, Moko (*Banana Xanthomonas wilt*), Cordana leaf spot, and Banana Bunchy Top Virus — many of which are visually similar in early stages and require expert differentiation to diagnose correctly.

The global scale of this problem demands automated, accessible, and explainable diagnostic tools — ones that work in the field, on a mobile device, and without an agronomist standing next to the farmer.

---

## Motivation

Automated plant disease diagnosis is not a new idea. Computer vision has been applied to this problem for over a decade, and CNN-based classifiers trained on curated datasets like PlantVillage have achieved impressive accuracy numbers in controlled settings. But controlled accuracy and field utility are not the same thing.

Most deployed or published systems share a fundamental limitation: **they are pure classifiers**. Given an image, they output a label. They do not explain *why* they made that prediction, describe the visual symptoms they observed, discuss likely disease progression, or suggest a management strategy. A farmer who receives the output `"Panama Disease"` with no further context is not significantly better equipped than before — they still need an agronomist to translate that label into action.

This gap between classification accuracy and agronomic utility is the core motivation for this work. What farmers, extension officers, and crop diagnosticians actually need is not just a label — they need a *diagnostic response*: a description of what the model sees, a justification for the diagnosis, and practical guidance on what to do next.

Vision–language models (VLMs) are uniquely positioned to bridge this gap. By combining a visual encoder with a large language model backbone, VLMs can generate free-form natural language responses grounded in image content — responses that can describe symptoms, explain reasoning, and recommend management actions in plain language. This is precisely the form of output that has real utility in an agricultural advisory context.

However, the general-purpose VLMs available today — whether open-source models like LLaVA, Qwen-VL, and Gemma, or frontier closed-source systems like GPT-4o and Gemini — are trained on internet-scale data that contains almost no specialised agricultural pathology content. They can describe a plant in broad terms, but they cannot reliably identify fine-grained banana disease classes, distinguish visually similar conditions like Cordana from Pestalotiopsis, or produce the kind of confident, specific, agronomically grounded response that a real diagnostic tool requires. The domain gap is simply too large for zero-shot generalisation to close.

**The motivation for BananaVLM is therefore twofold:** to bring the *format* of VLM responses (natural language, explanatory, actionable) to a domain where it is acutely needed, and to close the domain gap through targeted fine-tuning so that the model's outputs are accurate enough to be trusted.

---

## Problem Statement

> **Can a compact, open-source vision–language model be domain-adapted to perform accurate, explainable banana disease diagnosis — surpassing both unimodal classifiers in utility and general-purpose VLMs in accuracy — using only automated instruction tuning without manual annotation?**

More concretely, this work addresses the following requirements:

**1. Fine-grained visual discrimination.** Banana disease diagnosis requires distinguishing between classes that are visually very similar — Sigatoka versus Yellow & Black Sigatoka, Cordana versus Pestalotiopsis, or early Panama wilt versus healthy tissue. The model must make these distinctions reliably, not just identify broad "diseased vs. healthy" categories.

**2. Explainable, language-grounded output.** The diagnostic output must go beyond a class label. It must describe the visible symptoms in the image, ground the diagnosis in those observations, and communicate useful information about disease progression and management — in natural language that a non-expert can act on.

**3. Out-of-domain generalisation.** A model that works only on images from the same distribution as its training data has limited practical value. The model must generalise to banana images captured under different lighting, at different growth stages, with different camera hardware, and from geographically distinct populations of the same disease.

**4. Scalability without expert annotation.** Manual annotation of agricultural datasets is expensive and requires rare domain expertise. A practical pipeline must be able to generate high-quality instruction-tuning data at scale from image datasets alone, using automation rather than human labelling.

**5. Efficiency.** The model must be trainable and deployable on accessible hardware — a single GPU rather than a multi-node cluster — to lower the barrier to replication and extension to new crops.

---

## Limitations of Existing Approaches

### Unimodal Classifiers (CNNs, ViTs)

The dominant paradigm for automated crop disease diagnosis has been supervised CNN or Vision Transformer classification on labelled image datasets. While these models can achieve high top-1 accuracy on held-out test sets, they have several structural limitations for real-world deployment:

- **Label-only outputs.** A classifier outputs a disease label and a confidence score. It cannot describe symptoms, explain its reasoning, recommend treatment, or answer follow-up questions. The diagnostic utility is therefore fundamentally limited — the label is a starting point, not an answer.

- **Closed vocabulary.** A classifier trained on a fixed set of classes cannot handle novel diseases, ambiguous presentations, or multi-label scenarios (e.g., a banana plant with both a fungal infection and insect pest damage). It will always force the image into one of its training classes, even when none fits.

- **No grounding in visual evidence.** There is no mechanism for a standard classifier to communicate *which* visual features drove its prediction. Explainability methods like Grad-CAM produce heatmaps, but these are post-hoc approximations, not natural-language explanations that can be communicated to a farmer.

- **Poor distribution shift robustness.** CNNs trained on curated datasets notoriously degrade under distribution shift — changes in lighting, camera angle, growth stage, or geographic region. Without explicit augmentation or domain randomisation, generalisation to truly out-of-distribution banana images is fragile.

### General-Purpose Vision–Language Models (Zero-Shot)

Recent large VLMs such as GPT-4o, Gemini, LLaVA-34B, Qwen2.5-VL-72B, and Gemma3 represent a significant step forward in multimodal understanding. They can describe images, answer questions, and generate natural language — but they consistently underperform on specialised banana disease tasks for the following reasons:

- **Severe domain gap.** Internet-scale training data contains very little content on banana crop pathology at the level of granularity required for fine-grained classification. These models can identify "a sick-looking banana leaf" but rarely distinguish between Cordana and Pestalotiopsis, or Sigatoka and Yellow & Black Sigatoka.

- **Inconsistent label grounding.** General-purpose VLMs frequently produce responses that describe symptoms accurately but assign the wrong disease name, or produce correct labels with incorrect symptom descriptions. The connection between visual evidence and label is not reliably grounded.

- **No agronomic knowledge integration.** Standard VLMs do not have systematically integrated knowledge of banana disease progression, management protocols, fungicide recommendations, or environmental risk factors. Their management advice is generic and often inaccurate.

- **Scale does not compensate for domain specificity.** Our experiments show that even the largest tested baseline — Qwen2.5-VL-72B — achieves only **8.95%** classification accuracy on the banana in-domain test set and **17.05%** out-of-domain. BananaVLM, a 10× smaller domain-adapted model, achieves **92.31%** and **83.28%** respectively. Parameter count is not a substitute for domain knowledge.

| Approach | Disease Label | Symptom Description | Management Guidance | Out-of-Domain |
|---|---|---|---|---|
| CNN Classifier | Accurate | None | None | Fragile |
| General-Purpose VLM (zero-shot) | Often wrong | Generic | Generic | Degraded |
| **BananaVLM (ours)** | Accurate | Specific & grounded | Agronomically relevant | Robust |

---

## Proposed Approach — BananaVLM

BananaVLM addresses all of the above limitations through three integrated design choices:

**1. Vision–Language model foundation.** By building on LLaVA-v1.5-7B — which combines a CLIP ViT-L/14 vision encoder with a Vicuna-7B language model backbone — BananaVLM inherits strong visual understanding and fluent language generation. The model can describe what it sees on a banana leaf, not just classify it into a label bucket.

**2. Automated domain-specific instruction tuning via BananaInstruct.** Rather than relying on manual annotation or zero-shot prompting, BananaVLM is trained on ~80,000 Q&A pairs generated automatically from 9,018 banana disease images through a three-stage pipeline — covering grounded symptom description (LLaVA-13B), multi-turn agronomic reasoning (Mistral-7B), and classification label grounding (Mistral-7B) — without any human labelling of training data.

**3. Parameter-efficient LoRA fine-tuning.** Full fine-tuning of a 7B model is impractical on a single GPU. LoRA adaptation introduces fewer than 1% additional trainable parameters while achieving convergence. Both the LoRA weights on the language model and the MLP projection layer are trained, allowing the visual-to-language alignment to adapt alongside language generation.

The result is a model that is simultaneously more *accurate* than any tested baseline (open-source or proprietary) on banana disease classification, and more *useful* in the sense that matters agronomically — providing grounded symptom descriptions and actionable management guidance that human experts prefer in 98.48% of 990 blind pairwise comparisons.

---

## Contributions

1. **BananaVLM** — A domain-adapted VLM for banana disease diagnosis built on LLaVA-v1.5-7B with LoRA fine-tuning, achieving state-of-the-art performance across 8 disease classes on both in-domain and out-of-domain benchmarks.
2. **BananaInstruct pipeline** — A three-stage automated pipeline that converts raw banana disease images into ~80,000 multimodal instruction-tuning Q&A pairs using LLaVA-1.5-13B and Mistral-7B, with zero manual annotation.
3. **Comprehensive quantitative evaluation** — Benchmarking against 13 open-source and 6 closed-source VLM baselines on both in-domain and out-of-domain test sets across identification and fine-grained classification tasks.
4. **LoRA vs DoRA empirical analysis** — Rigorous comparison showing that LoRA substantially outperforms DoRA for banana disease classification, with DoRA in-domain classification *degrading* from 34.50% to 19.45% across training epochs while identification remains unaffected.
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
├── BananaInstruct/
│   ├── attribute.zip              # Per-class disease attribute metadata
│   ├── external_knowledge.zip     # Curated agricultural knowledge per disease
│   ├── data_generation.py         # Three-stage instruction generation pipeline
│   └── data_format_converter.py   # Converts JSONL to LLaVA training format
│
├── dataset/
│   ├── banana.zip                 # Preprocessed banana disease image subset
│   └── readme.md
│
├── eval/
│   ├── identification.py          # LoRA binary identification eval (via eval_model)
│   ├── classification.py          # LoRA multi-class classification eval (via eval_model)
│   ├── dora_identification.py     # DoRA binary identification eval (via load_pretrained_model + PeftModel)
│   ├── dora_classification.py     # DoRA multi-class classification eval (via load_pretrained_model + PeftModel)
│   ├── qualitative_eval.py        # Side-by-side base vs. fine-tuned comparison (Word report)
│   ├── geval.py                   # G-Eval LLM-as-judge scoring across 9 open-source judge models
│   └── open_source_model_compare.py  # Zero-shot open-source VLM baseline benchmarking via Ollama
│
├── images/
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
- **Preprocessed banana subset (training + in-domain test):** https://drive.google.com/file/d/1AT8SL4yjpOBOxyyQB3CK-dSCJcssnRjv/view?usp=sharing
- **Out-of-domain test set (743 images, independent source):** https://drive.google.com/file/d/1GouAfOa2071qS9x_VPSVr_RvLZuSXh_F/view?usp=sharing

### Dataset Overview

<p align="center">
  <img src="images/dataset_overview-1.png" width="600"/>
</p>

<p align="center"><i>Figure 1. Sample images showing one representative per disease class, illustrating the visual diversity across the 8 categories and the diagnostic challenge posed by visually similar conditions.</i></p>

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
  <img src="images/Slide1.jpg" width="600"/>
</p>

<p align="center"><i>Figure 2. Three-stage BananaInstruct pipeline: Stage 1 (Image-Grounded Symptom Description via LLaVA-13B) → Stage 2 (Complex Agricultural Q&A via Mistral-7B) → Stage 3 (Short Q&A Label Grounding via Mistral-7B).</i></p>

---

### Stage 1 — Agricultural Image Description Generation

**Model:** `LLaVA-1.5-13B`

Each banana disease image is passed to a multimodal large language model to generate a detailed natural language description of the visible symptoms. Descriptions are strictly grounded in observable visual features — lesion morphology, chlorosis patterns, necrotic tissue, streak formation, leaf deformation — with no speculation or unsupported inference.

**Prompt Template:**

```python
f"You are an agricultural assistant. "
f"Describe visible symptoms in this image of a {crop} plant "
f"affected by {disease}. Focus only on what is visible."
```

**Example Output:**

```
The image shows a banana leaf with elongated dark streaks and irregular
black lesions surrounded by yellow discoloration. Several portions of the
leaf appear necrotic and dried, indicating severe fungal damage that
reduces the photosynthetic capacity of the plant.
```

---

### Stage 2 — Complex Agricultural Q&A Generation

**Model:** `Mistral-7B`

Multi-turn conversational supervision is generated by combining the Stage 1 description with structured disease attributes, crop metadata, and curated external agricultural knowledge sourced from university extension publications, plant pathology reports, and technical agronomic documentation. Between 3 and 5 Q&A pairs are generated per image, covering symptom interpretation, disease progression, spread mechanisms, and management strategies.

**Prompt Template:**

```python
f"""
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
Crop: {data['crop']}
Disease: {data['disease']}
Image Description: {data["description"]}
Attributes: {data["attributes"]}
External Knowledge: {external_knowledge}
"""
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

```python
"""
You are a helpful agricultural tutor.

Generate 3–5 short Q&A pairs.

Rules:
- Start each question with "Q:" and answer with "A:".
- Answers must be single words only.
- No explanations.

Context:
Crop: {data['crop']}
Disease: {data['disease']}
"""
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

Each record is stored in JSONL format containing: image path, Stage 1 symptom description, Stage 2 multi-turn conversation, and Stage 3 short Q&A pairs. A random subset per disease class was reviewed by agricultural domain experts for factual and agronomic correctness. Generation was executed on an NVIDIA RTX 5090 GPU.

Output file: `banana_disease.jsonl`

| Statistic           | Value           |
|---------------------|-----------------|
| Source images       | 9,018           |
| Q&A pairs (approx.) | ~80,000         |
| Generation hardware | NVIDIA RTX 5090 |

---

### Convert Dataset to LLaVA Format

Open `BananaInstruct/data_format_converter.py` and set:

```python
INPUT_FILE  = "banana_disease.jsonl"
OUTPUT_FILE = "banana.json"
```

Run:

```bash
python BananaInstruct/data_format_converter.py
```

The output `banana.json` is directly compatible with LLaVA training scripts.

---

## Model Architecture

BananaVLM is built on **LLaVA-v1.5-7B**, combining three components:

- **Vision Encoder:** CLIP ViT-L/14 at 336×336 resolution — encodes input images into visual feature tokens representing spatial and semantic content.
- **Projection Layer:** A two-layer MLP that maps visual tokens into the language model's embedding space, bridging the vision and language modalities.
- **Language Model:** Vicuna-7B (LLaMA-2 based) — generates natural language responses conditioned on both visual tokens and the instruction prompt.

During fine-tuning, LoRA adapters are applied to the attention layers of Vicuna-7B. The MLP projection head is also fine-tuned at the same learning rate to adapt the visual-to-language mapping to the banana disease domain. The CLIP vision encoder is kept frozen throughout training.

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

BananaVLM uses LoRA fine-tuning with **DeepSpeed ZeRO-2** for memory-efficient single-GPU training. LoRA weights are applied exclusively to the attention layers of Vicuna-7B; the MLP projection head is fine-tuned at the same learning rate to adapt the visual-to-language mapping to the agricultural domain.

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
- **Out-of-Domain (OOD):** An independent dataset from a separate source, not seen during training (743 images) — [Google Drive](https://drive.google.com/file/d/1GouAfOa2071qS9x_VPSVr_RvLZuSXh_F/view?usp=sharing).

Two tasks are evaluated:

- **Identification** — Binary Healthy vs. Diseased classification. Metrics: accuracy, precision, recall, F1-score.
- **Classification** — Fine-grained 8-class disease prediction. Metrics: per-class precision, recall, F1, overall accuracy.

All evaluation uses **substring matching** between the model's predicted text and ground truth labels.

---

## Evaluation Scripts

All evaluation scripts are in the `eval/` directory. Before running any script, update `MODEL_PATH`, `MODEL_BASE`, and `DATASET_DIR` to match your local paths.

| Script | Adapter | Task | Inference Backend |
|--------|---------|------|-------------------|
| `identification.py` | LoRA | Binary ID | `eval_model` |
| `classification.py` | LoRA | Multi-class | `eval_model` |
| `dora_identification.py` | DoRA | Binary ID | `load_pretrained_model` + `PeftModel` |
| `dora_classification.py` | DoRA | Multi-class | `load_pretrained_model` + `PeftModel` |
| `qualitative_eval.py` | LoRA | Open-ended QA | `eval_model` |
| `geval.py` | — | LLM-as-Judge | Ollama API |
| `open_source_model_compare.py` | None (Zero-Shot) | ID + Classification | Ollama API |

---

### `identification.py` — LoRA Binary Disease Identification

Evaluates a **LoRA fine-tuned** BananaVLM checkpoint on the **binary identification task** (Healthy vs. Diseased). The model is queried with `"Is this crop diseased or not? Answer only yes or no."` and the response is mapped to `disease` (yes) or `healthy` (no).

Inference runs through LLaVA's `eval_model` with stdout redirected to capture the prediction. **Metrics computed:** accuracy, precision, recall, F1, TP/TN/FP/FN, average latency (sec/image), throughput (images/sec), peak GPU memory (MB). Results are checkpointed every 5 images and a final timestamped CSV is written to `./binary_crop_reports/`.

```bash
python eval/identification.py
```

---

### `classification.py` — LoRA Multi-Class Disease Classification

Evaluates a **LoRA fine-tuned** BananaVLM checkpoint on **fine-grained multi-class classification**. The prompt is dynamically constructed from the disease folder names: `"Choose the correct disease from: [class1, class2, ...]. Return ONLY one label from the list."` Prediction matching uses three-criterion fuzzy matching: exact substring, Jaccard token overlap (≥0.5), and SequenceMatcher similarity (≥0.6).

**Metrics computed:** sklearn `classification_report` (per-class precision, recall, F1), confusion matrix, macro AUC-ROC, average latency, throughput, peak GPU memory. Results are checkpointed every 5 images and saved to `./crop_reports/`.

```bash
python eval/classification.py
```

---

### `dora_identification.py` — DoRA Binary Disease Identification

Evaluates a **DoRA fine-tuned** checkpoint on the **binary identification task**. DoRA requires a custom loading sequence: the base model is loaded via `load_pretrained_model`, then `non_lora_trainables.bin` is applied via `load_state_dict`, and `PeftModel.from_pretrained` attaches the DoRA adapter. The model is cast to `float16` and set to eval mode. The model is **reloaded from scratch for every image** — matching the pattern used during the DoRA ablation runs (~14.8 GB VRAM at fp16). Results are saved to `./binary_crop_reports/`.

```bash
python eval/dora_identification.py
```

---

### `dora_classification.py` — DoRA Multi-Class Disease Classification

Evaluates a **DoRA fine-tuned** checkpoint on **fine-grained multi-class classification**. Uses the same DoRA loading sequence as `dora_identification.py`, but the model is loaded **once per crop** and reused across all images in that folder — making inference significantly faster. The classification prompt is `"Identify the disease present in this crop image. Respond with only the disease name."` with the same multi-criterion fuzzy match as `classification.py`. Results are saved to `./crop_reports/`.

```bash
python eval/dora_classification.py
```

---

### `qualitative_eval.py` — Side-by-Side Qualitative Comparison (Word Report)

Generates a **side-by-side qualitative comparison** between the base LLaVA-v1.5-7B model and BananaVLM on open-ended disease description. Prompt: `"see the image and tell me what type of disease, visible symptoms and possible solution?"`. Samples a balanced 200 images across all disease classes (`random.seed(42)`). Both models are queried sequentially via `eval_model`.

**Output files:**
- `banana_eval_results.csv` — raw outputs from both models per image
- `banana_report.docx` — Word document embedding input images alongside both responses, used directly for human expert blind evaluation

```bash
python eval/qualitative_eval.py
```

---

### `geval.py` — G-Eval LLM-as-Judge Scoring

Implements the **G-Eval evaluation protocol** using 9 open-source LLM judges via [Ollama](https://ollama.com/): `qwen2.5:7b`, `qwen2.5:14b`, `qwen2.5:32b`, `qwen2.5:72b`, `mixtral:latest`, `mistral:latest`, `mistral-small:latest`, `llama3.1:latest`, `gemma3:12b`.

Each judge scores both models 0–5 across four dimensions — disease identification, classification accuracy, visible symptoms, management strategy — and declares an overall winner. Responses are parsed as strict JSON with up to 3 retries on parse failure. Results are checkpointed every 5 samples per judge.

**Output files:**
- `multi_llm_comparison_groundnut.csv` — per-judge averaged scores and win rates
- `final_llm_results_groundnut.txt` — formatted summary table

> **Note:** Requires Ollama running locally with all 9 judge models pulled.

```bash
python eval/geval.py
```

---

### `open_source_model_compare.py` — Zero-Shot Open-Source VLM Baseline Benchmarking

Benchmarks **zero-shot open-source VLMs** via the Ollama API using base64-encoded images. Two task modes: `"id"` (identification, yes/no prompt) and `"cls"` (classification, disease name prompt) with the same matching logic as the primary evaluation scripts. Results per model and task are saved to `results/<model_name>_<task>_results.csv` and accuracy appended to `accuracy.txt`.

> **Note:** Requires Ollama running locally with target models available.

```bash
python eval/open_source_model_compare.py
```

---

## Results — LoRA Training

### Epoch-wise Performance

<p align="center">
  <img src="images/lora_epoch_banana.png" width="700"/>
</p>

| Epoch | ID Classification (%) | OOD Classification (%) | ID Identification (%) | OOD Identification (%) |
|-------|-----------------------|------------------------|-----------------------|------------------------|
| 3     | 63.61                 | ~63.61                 | 97.67                 | 99.73                  |
| 5     | 91.31                 | 65.75                  | 97.23                 | 99.60                  |
| **7** | **92.31**             | **83.28**              | **96.90**             | **98.38**              |

Classification accuracy improves substantially with more training epochs. OOD classification shows a particularly large jump between Epoch 5 and 7 (+17.5 pp), consistent with the model consolidating disease-discriminative features that transfer across domains. Identification accuracy is already near-ceiling by Epoch 3, confirming binary detection is a simpler task that fine-tuning resolves early.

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

Six of eight classes achieve F1 ≥ 0.93. The lowest-performing class is **Bunchy Top Insect Pest** (F1: 0.59, Recall: 0.44), attributable to limited training representation and the visual heterogeneity of insect damage patterns — which can resemble early-stage healthy tissue or mild nutrient stress.

#### Identification Report (In-Domain)

| Metric    | Value      |
|-----------|------------|
| Accuracy  | **96.91%** |
| Precision | 0.9661     |
| Recall    | **1.0000** |
| F1-Score  | 0.9827     |

The model achieves **perfect recall (1.0000)** — every diseased plant in the test set is correctly flagged as diseased, with zero false negatives. This is the most safety-critical property for a field deployment system.

---

### Out-of-Domain Results — Epoch 7

#### Per-Class Classification Report

| Class                   | Precision | Recall | F1-Score | Support |
|-------------------------|-----------|--------|----------|---------|
| Cordana                 | 0.9933    | 0.9198 | 0.9551   | 162     |
| Pestalotiopsis          | 0.9568    | 0.7688 | 0.8526   | 173     |
| Moko                    | 0.9483    | 1.0000 | 0.9735   | 55      |
| Panama                  | 0.7400    | 0.9024 | 0.8132   | 41      |
| Bract Mosaic Virus      | 0.6712    | 0.9800 | 0.7967   | 50      |
| Yellow & Black Sigatoka | 0.5732    | 1.0000 | 0.7287   | 90      |
| Insect Pest             | 1.0000    | 0.2532 | 0.4040   | 79      |
| **Overall Accuracy**    |           |        |          | **83.28%** |

Cordana and Moko show strong out-of-domain generalisation (F1: 0.955 and 0.974). The most challenging OOD class is **Insect Pest** (F1: 0.404, Recall: 0.253) — when the model predicts Insect Pest it is always correct (Precision: 1.000), but it misses most instances, reflecting that insect damage patterns vary considerably across training and evaluation sources.

#### Identification Report (Out-of-Domain)

| Metric    | Value      |
|-----------|------------|
| Accuracy  | **98.38%** |
| Precision | 0.9864     |
| Recall    | 0.9954     |
| F1-Score  | 0.9909     |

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
| LLaMA3-LLaVA-Next-8B   | 56.80                | 11.16                 | 14.61                  | 10.96                  |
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

Every general-purpose VLM — regardless of model size or whether open-source or proprietary — fails at fine-grained banana disease classification. The best closed-source baseline (Gemini 2.5 Pro) reaches only 42.42% in-domain classification. BananaVLM surpasses it by **+49.9 percentage points** in-domain and **+63.2 pp** out-of-domain. Qwen2.5-VL-72B (72B parameters, zero-shot) achieves only 8.95% in-domain. Domain-specific instruction tuning is the decisive factor; raw model scale does not compensate.

---

## LoRA vs DoRA Analysis

Weight-Decomposed Low-Rank Adaptation (DoRA) decomposes the pretrained weight matrix into a magnitude component and a direction component, updating direction via LoRA while treating magnitude as a separately trainable scalar. Both methods were trained with identical hyperparameters (rank 64, alpha 16, 7 epochs) for a rigorous comparison.

<p align="center">
  <img src="images/dora_plot_bananavlm.png" width="700"/>
</p>

### DoRA — Epoch-wise Performance

| Epoch | ID Classification (%) | OOD Classification (%) | ID Identification (%) | OOD Identification (%) |
|-------|-----------------------|------------------------|-----------------------|------------------------|
| 3     | 34.50                 | ~9.00                  | 97.67                 | 99.32                  |
| 5     | 29.23                 | 8.98                   | 97.23                 | 99.59                  |
| 7     | **19.45**             | **8.83**               | 96.90                 | 99.73                  |

DoRA's in-domain classification accuracy *degrades* from 34.50% at Epoch 3 to 19.45% at Epoch 7 — a decline of **−15.05 pp** over training. OOD classification stagnates at ~8.9% throughout. Critically, identification accuracy under DoRA remains as high as under LoRA (≥96.90%), confirming the failure is specific to multi-class discrimination, not a general learning failure.

### LoRA vs DoRA — Direct Comparison

| Method   | ID Classification (%) | OOD Classification (%) | ID Identification (%) | OOD Identification (%) |
|----------|-----------------------|------------------------|-----------------------|------------------------|
| **LoRA** | **92.31**             | **83.28**              | 96.90                 | 98.38                  |
| DoRA     | 19.45 *(degrades)*    | 8.83                   | 96.90                 | 99.73                  |

DoRA's weight decomposition into magnitude and direction components introduces optimisation instability that is fatal for fine-grained multi-class banana disease classification. Small errors in the learned magnitude component appear to amplify misclassifications between visually similar disease classes — Sigatoka vs. Yellow & Black Sigatoka, or Cordana vs. Panama — where precise feature calibration is required. The identification task (binary Healthy vs. Diseased) is coarser and is not sensitive to these magnitude errors. **LoRA is used for all final BananaVLM models.**

---

## Qualitative Evaluation (G-Eval)

Response quality is assessed using the **G-Eval prompting strategy**: nine independent open-source LLM judges score model outputs on a 0–5 Likert scale across four agronomic dimensions. The Win Rate represents the fraction of pairwise comparisons where BananaVLM is preferred over the base LLaVA-v1.5-7B model.

| Dimension           | Description                                               |
|---------------------|-----------------------------------------------------------|
| Disease ID          | Correctness and specificity of disease identification     |
| Classification      | Accuracy of fine-grained disease class assignment         |
| Symptom Description | Quality and observational precision of symptom narration  |
| Management          | Relevance and accuracy of treatment/management guidance   |

### BananaVLM G-Eval Results

| Judge Model   | Base ID | BananaVLM ID | Base Cls | BananaVLM Cls | Base Symptoms | BananaVLM Symptoms | Base Mgmt | BananaVLM Mgmt | Win Rate |
|---------------|---------|--------------|----------|---------------|---------------|--------------------|-----------|----------------|----------|
| Llama 3.1     | 1.47    | 4.28         | 1.87     | 4.45          | 2.86          | 4.63               | 2.87      | 4.61           | 0.92     |
| Mistral       | 1.16    | 4.72         | 1.13     | 4.46          | 2.60          | 4.23               | 2.79      | 3.97           | 0.83     |
| Mistral-Small | 0.72    | 3.70         | 0.80     | 3.57          | 2.17          | 3.95               | 2.93      | 3.75           | 0.89     |
| Gemma3-12B    | 1.17    | 3.70         | 1.01     | 3.61          | 2.03          | 3.68               | 2.25      | 3.70           | 0.96     |
| Qwen2.5-14B   | 0.81    | 3.87         | 0.55     | 3.56          | 1.48          | 3.86               | 2.75      | 3.81           | 0.90     |
| Qwen2.5-32B   | 1.27    | 3.53         | 0.98     | 3.30          | 1.95          | 3.57               | 3.03      | 3.66           | 0.82     |
| Qwen2.5-7B    | 1.33    | 3.68         | 1.07     | 3.18          | 2.18          | 4.01               | 2.47      | 3.58           | 0.81     |
| Qwen2.5-72B   | 1.19    | 3.56         | 0.62     | 3.20          | 2.14          | 3.66               | 2.89      | 3.85           | 0.87     |
| Mixtral       | 1.90    | 4.37         | 1.45     | 4.27          | 2.43          | 4.63               | 2.33      | 4.37           | 0.96     |

BananaVLM is preferred in **81–96% of all pairwise comparisons** across every judge and every dimension. The consistent scoring lift across all four dimensions confirms that domain fine-tuning improves overall response quality and agronomic utility — not just label prediction accuracy.

---

## Human Expert Evaluation

Five domain experts in agronomy and plant pathology independently reviewed **198 pairwise comparisons** between base model and BananaVLM outputs under a **strict blind evaluation protocol** — evaluators were not told which response came from which model.

| Evaluator     | Base Model   | BananaVLM     | Win Rate    |
|---------------|--------------|---------------|-------------|
| Evaluator 1   | 1 / 198      | 197 / 198     | 99.49%      |
| Evaluator 2   | 0 / 198      | 198 / 198     | **100.00%** |
| Evaluator 3   | 7 / 198      | 191 / 198     | 96.46%      |
| Evaluator 4   | 4 / 198      | 194 / 198     | 97.98%      |
| Evaluator 5   | 3 / 198      | 195 / 198     | 98.48%      |
| **Aggregate** | **15 / 990** | **975 / 990** | **98.48%**  |

Human agronomists preferred BananaVLM in **98.48% of all comparisons** (975 out of 990 total). The near-unanimous agreement across five independent evaluators, closely corroborated by automated G-Eval win rates of 0.81–0.96 across nine LLM judges, provides strong convergent validity confirming the practical agronomic utility of domain fine-tuning.

---

## Conclusion

BananaVLM demonstrates that **targeted domain adaptation through automated instruction tuning is a highly effective and scalable strategy for banana disease AI**. Key findings:

- **LoRA substantially outperforms DoRA for multi-class classification** (92.31% vs. 19.45% in-domain). DoRA identification accuracy remains high (96.90%), confirming the failure is specific to fine-grained class discrimination, not a general learning failure.
- **Perfect recall on in-domain identification** (1.0000) — every diseased banana plant is correctly flagged, with zero false negatives.
- **Strong OOD generalisation** — BananaVLM retains 83.28% classification and 98.38% identification on a fully independent dataset not seen during training.
- **Domain adaptation decisively outperforms scale** — BananaVLM (7B, fine-tuned) exceeds Gemini 2.5 Pro by +49.9 pp in-domain and +63.2 pp OOD, and outperforms Qwen2.5-VL-72B (zero-shot) by more than 83 pp. Fine-tuning on domain-specific instruction data is the decisive factor.
- **Expert validation confirms practical utility** — Human agronomists preferred BananaVLM in 98.48% of 990 blind comparisons, corroborated by G-Eval win rates of 0.81–0.96 across nine independent LLM judges.

---

## Limitations and Future Work

- **Bunchy Top Insect Pest generalisation:** The lowest-performing class (in-domain F1: 0.59, OOD recall: 0.253) requires targeted augmentation, synthetic data generation, or few-shot adaptation. Insect damage is visually heterogeneous and does not follow the discrete lesion patterns of fungal/bacterial diseases.
- **Banana variety coverage:** The dataset covers standard Cavendish-type bananas; performance on other varieties (Gros Michel, Plantain, Red Banana) remains untested.
- **Multilingual and low-resource deployment:** Adapting for multilingual instruction tuning and on-device deployment via 4-bit quantisation would substantially increase accessibility for smallholder farmers in developing regions.
- **Continual learning:** A framework for incremental model updates as new disease variants or regional strains emerge without full retraining.
- **Mobile field deployment:** Integration into a mobile application with real-time inference, GPS-tagged disease reporting, offline operation mode, and agronomist feedback loops.
- **Crop extension:** The same three-stage BananaInstruct pipeline has already been applied to paddy (PaddyVLM, Kumar et al. 2026) and groundnut (GroundnutVLM), validating the pipeline's generalisability to other staple crops.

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
