# Banana-VLM: Experiment Reproduction

This repository provides the **complete pipeline to reproduce the BananaVLM experiments**, including dataset preparation, instruction data generation, dataset conversion, and model fine-tuning.

BananaVLM is a **domain-adapted vision–language model for banana disease diagnosis**, built on **LLaVA-v1.5-7B** and trained using **parameter-efficient LoRA fine-tuning**.

---

# Project Pipeline

The complete reproduction pipeline consists of the following stages:

1. Download banana disease dataset
2. Generate **BananaInstruct** instruction dataset
3. Convert dataset to **LLaVA training format**
4. Fine-tune **LLaVA-v1.5-7B using LoRA**
5. Evaluate the trained model

---

# Repository Structure

```
banana-vlm
│
├── BananaInstruct
│   ├── attribute.zip
│   ├── external_knowledge.zip
│   ├── data_generation.py
│   └── data_format_converter.py
│
├── dataset
│   └── banana.zip
│   └── readme.md
|
├── images
|
├── .gitignore
├── LICENSE
├── requirements.txt
└── README.md
```

---

# 1. Clone the Repository

Clone this repository:

```bash
git clone https://github.com/samy101/banana-vlm.git
cd banana-vlm
```

---

# 2. Create Environment

Create a conda environment with Python 3.10.

```bash
conda create -n bananavlm python=3.10.19
conda activate bananavlm
```

---

# 3. Install Dependencies

Install required libraries.

```bash
pip install -r requirements.txt
```

---

# 4. Download Dataset

The banana disease images are derived from the **Multi-Crop Disease Dataset**.

Original dataset:
https://data.mendeley.com/datasets/6243z8r6t6/1

For convenience, we provide a **preprocessed banana subset**:

https://drive.google.com/file/d/1AT8SL4yjpOBOxyyQB3CK-dSCJcssnRjv/view?usp=sharing

Download and extract it inside the project directory.

Expected structure:

```
banana_images
├── bract_mosaic_virus
├── cordana
├── healthy
├── moko
├── panama
├── pestalotiopsis
├── sigatoka
└── yellow_and_black_sigatoka
```

Dataset statistics:

| Disease                 | Images |
| ----------------------- | ------ |
| Bract Mosaic Virus      | 399    |
| Cordana                 | 558    |
| Moko                    | 445    |
| Panama                  | 1117   |
| Pestalotiopsis          | 573    |
| Sigatoka                | 1368   |
| Yellow & Black Sigatoka | 2791   |
| Healthy                 | 1079   |

Total images: **8270**

---

# 5. BananaInstruct Dataset Generation

The BananaInstruct dataset converts the image dataset into a **multimodal instruction dataset** using a three-stage pipeline.

### Stage 1 — Image Description

A multimodal model generates detailed descriptions of disease symptoms visible in the image.

### Stage 2 — Complex Q&A

A language model generates **multi-turn agricultural question–answer conversations** using:

* image description
* disease attributes
* external agricultural knowledge

### Stage 3 — Simple Q&A

Short question–answer pairs are generated to reinforce **fine-grained disease classification**.

---

## Run Instruction Generation

Navigate to the BananaInstruct directory:

```bash
cd BananaInstruct
```

Extract the supporting files:

```
attribute.zip
external_knowledge.zip
```

Open `data_generation.py` and set the paths:

```python
DATASET_DIR = Path("dataset")
ATTRIBUTES_DIR = Path("other/attribute")
EXTERNAL_DIR = Path("other/new_external")
```

Run the script:

```bash
python data_generation.py
```

Output:

```
banana_disease.jsonl
```

This file contains the synthesized **instruction tuning dataset**.

---

# 6. Convert Dataset to LLaVA Format

The generated dataset must be converted into the **official LLaVA conversation format**.

Open:

```
data_format_converter.py
```

Modify:

```python
INPUT_FILE = "banana_disease.jsonl"
OUTPUT_FILE = "banana.json"
```

Run:

```bash
python data_format_converter.py
```

Output:

```
banana.json
```

This file is compatible with **LLaVA training**.

---

# 7. LLaVA Setup

Clone and install the LLaVA framework.

```bash
git clone https://github.com/haotian-liu/LLaVA.git
cd LLaVA
```

Create environment:

```bash
conda create -n llava python=3.10 -y
conda activate llava
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -e .
pip install -e ".[train]"
pip install flash-attn --no-build-isolation
```

---

# 8. Prepare Training Data

Copy dataset and annotation file:

```
banana_images
banana.json
```

into:

```
LLaVA/playground/data/
```

---

# 9. Configure Training Script

Open:

```
scripts/v1_5/finetune_task_lora.sh
```

Modify:

```
--data_path ./playground/data/banana.json
--image_folder ./playground/data/banana_images
```

---

# 10. Training Configuration

BananaVLM is trained using **LoRA parameter-efficient fine-tuning**.

Training configuration:

| Parameter             | Value             |
| --------------------- | ----------------- |
| Base Model            | LLaVA-v1.5-7B     |
| Vision Encoder        | CLIP ViT-L/14-336 |
| LoRA Rank             | 16                |
| LoRA Alpha            | 32                |
| LoRA Dropout          | 0.05              |
| Epochs                | 5                 |
| Learning Rate         | 2e-5              |
| Batch Size            | 1                 |
| Gradient Accumulation | 4                 |
| Max Sequence Length   | 2048              |

Hardware used in the paper:

```
1 × NVIDIA RTX A6000 (48GB VRAM)
```

---

# 11. Run Training

Start fine-tuning:

```bash
bash scripts/v1_5/finetune_task_lora.sh
```

After training completes, LoRA weights will be saved in:

```
checkpoints/
```

---

# 12. Evaluation

Evaluation is performed on **10% held-out test images**.

Two tasks are evaluated:

**Identification**

```
Healthy vs Diseased
```

**Classification**

```
8-class disease prediction
```

Evaluation uses **substring matching** between predicted text and ground truth labels.

---

# Expected Results

| Model         | Identification | Classification |
| ------------- | -------------- | -------------- |
| LLaVA-7B      | 67.40          | 21.20          |
| Qwen-VL-8B    | 85.97          | 37.39          |
| MiniCPM-V     | 92.27          | 40.40          |
| Gemini 3 Pro  | 94.90          | 41.79          |
| **BananaVLM** | **97.87**      | **93.54**      |

---

# Citation

If you use this repository, please cite the paper:

```
@inproceedings{bananavlm2026,
title={BananaVLM: Domain-Adapted Vision–Language Modeling for Banana Disease Diagnosis},
author={Anonymous},
booktitle={CVPR Workshops},
year={2026}
}
```

---

# References

* LLaVA: https://github.com/haotian-liu/LLaVA
* Multi-Crop Disease Dataset
* AgroGPT
* BananaVLM
