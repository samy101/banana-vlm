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

The **BananaInstruct dataset** converts the original banana disease image dataset into a **multimodal instruction tuning dataset** suitable for training vision–language models.

This process transforms **image-only data into structured conversational supervision** using a **three-stage automated pipeline**.

The pipeline enriches each image with:

* visual symptom descriptions
* multi-turn reasoning conversations
* short classification-oriented question–answer pairs

This enables the model to learn:

* disease recognition
* symptom interpretation
* contextual reasoning
* agricultural recommendations

---

## BananaInstruct Generation Pipeline

![BananaInstruct Pipeline](images/vertical_pipeline14.pdf)

The pipeline consists of **three stages**, where each stage progressively adds richer supervision.

---

# Stage 1 — Image-Grounded Symptom Description

**Model used:**
`LLaVA-13B`

In the first stage, each banana leaf image is processed by a **multimodal large language model (LLaVA-13B)**.

The goal is to generate **detailed natural language descriptions of the visible symptoms** in the image.

These descriptions create a semantic bridge between the **raw visual signal and agricultural terminology**.

---

## Inputs

Each image is accompanied by metadata derived from the dataset:

* disease class label
* plant type
* healthy/diseased status

Example metadata:

```
Plant: Banana
Diseased: Yes
Disease: Yellow and Black Sigatoka
```

---

## Prompt Template

The following prompt is used for description generation:

```
You are an agricultural assistant.

Describe this image of a {class_label} from the banana dataset.

Based on the class/file name, this plant is classified as {healthy_status}.

If diseased, clearly describe the visible symptoms.
If healthy, describe the normal plant characteristics.
```

---

## Output

The model generates **symptom-focused descriptions**, such as:

* lesion patterns
* chlorosis (yellowing)
* necrotic spots
* streak formation
* leaf deformation

Example output:

```
The image shows a banana leaf affected by Yellow and Black Sigatoka.
The leaf surface contains dark streaks and irregular black spots
surrounded by yellow halos. These lesions indicate fungal infection
that reduces the photosynthetic area of the plant.
```

These descriptions will later be used to generate **agronomic question–answer pairs**.

---

# Stage 2 — Complex Agricultural Q&A Generation

**Model used:**
`Mistral-7B`

In this stage, we generate **multi-turn conversational supervision** that teaches the model **agricultural reasoning**.

The LLM receives:

* Stage-1 image description
* disease attributes
* curated external agricultural knowledge

Using this information, the model generates **complex diagnostic conversations**.

---

## Inputs

1️⃣ **Image description (Stage-1 output)**

2️⃣ **Disease attributes**

Example:

```
Plant: Banana
Diseased: Yes
Disease: Yellow and Black Sigatoka
```

3️⃣ **External knowledge**

Collected from trusted agricultural sources including:

* agricultural university publications
* plant pathology reports
* extension service documentation

These sources provide information about:

* disease causes
* symptom progression
* environmental conditions
* treatment methods

---

## Prompt Template

```
You are an AI assistant specialized in agricultural topics.

Generate exactly 3 to 5 Q&A pairs.

Each question must begin with "Q:"
Each answer must begin with "A:"

Rules:
• Focus on visible plant symptoms
• Do not speculate
• Do not mention dataset names
• Do not include scientific plant taxonomy

Context:
Image Description: {description}
Attributes: {attributes}
External Knowledge: {external_knowledge}
```

---

## Output

Example generated conversation:

```
Q: What disease could be affecting the banana plant?
A: The symptoms such as black streaks and yellow halos on the leaves suggest Yellow Sigatoka disease.

Q: How does this disease impact banana plants?
A: The disease reduces the photosynthetic area of the leaf, leading to reduced fruit yield.

Q: How does this disease spread?
A: It spreads through fungal spores carried by wind and rain splash.
```

These conversations help the model learn **diagnostic reasoning and agricultural knowledge integration**.

---

# Stage 3 — Short Q&A Label Grounding

**Model used:**
`Mistral-7B`

The final stage generates **short classification-oriented questions and answers**.

The goal is to strengthen the model’s ability to **distinguish between visually similar diseases**.

Unlike Stage-2, answers here are **extremely short and deterministic**.

---

## Prompt Template

```
You are a helpful agricultural tutor.

Generate 3–5 short Q&A pairs.

Rules:
• Questions start with "Q:"
• Answers start with "A:"
• Answers must contain only one word
• No explanations
```

---

## Output Example

```
Q: What crop is shown in the image?
A: Banana

Q: Is the plant healthy or diseased?
A: Diseased

Q: What disease is visible?
A: Sigatoka
```

---

# Final Dataset

After completing the three stages, the generated supervision is stored in:

```
banana_disease.jsonl
```

This dataset contains:

* image path
* image description
* complex conversations
* simple classification Q&A

The final dataset contains approximately:

```
~80,000 image–question–answer pairs
```

generated from the **8270 original banana disease images**.

---

# Next Step

The generated dataset must be converted into **LLaVA conversational format** before training.

Proceed to **Step 6: Convert Dataset to LLaVA Format**.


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
