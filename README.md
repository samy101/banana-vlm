# Banana-VLM: Experiment Reproduction

This repository provides the code and instructions to reproduce the experiments for **Banana-VLM**.

---

## 1. Clone the Repository

First, clone this repository to your local machine:

```bash
git clone https://github.com/samy101/banana-vlm.git
cd banana-vlm
```

---

## 2. Create a Conda Environment

Create a new conda environment with Python 3.10:

```bash
conda create -n bananavlm python=3.10.19
conda activate bananavlm
```

---

## 3. Install Dependencies

Install the required Python packages using the provided `requirements.txt` file:

```bash
pip install -r requirements.txt
```

---
## 4. Download Dataset

The original dataset is available at:  
https://data.mendeley.com/datasets/6243z8r6t6/1

For this experiment, we provide a **preprocessed version of the dataset**:  
https://drive.google.com/file/d/1AT8SL4yjpOBOxyyQB3CK-dSCJcssnRjv/view?usp=sharing

Download the dataset from the above link and place it in the project directory before running the scripts.

After extraction, the dataset directory should look like this:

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

## 5. BananaInstruct Curation

After downloading the dataset (image-only), the next stage is to **synthesize the Question–Answer instruction data**.

1. Navigate to the `BananaInstruct` directory.

2. Unzip the following folders:
   - `attributes`
   - `external_knowledge`

3. Open the `data_generation.py` file and update the dataset paths as shown below:

```
DATASET_DIR = Path("dataset")
ATTRIBUTES_DIR = Path("other/attribute")
EXTERNAL_DIR = Path("other/new_external")
```

Make sure these paths correctly point to the locations of your dataset and supporting files.

4. Then run the following command:

```bash
python data_generation.py
```

This script will generate the **`banana_disease.jsonl`** instruction dataset, This file contains the question and answer pairs.

## 6. Convert Data Format

After generating the instruction dataset, it needs to be converted into the **LLaVA fine-tuning format**.

1. Open the `data_format_convert.py` file and update the following paths:

```
INPUT_FILE = "banana_disease.jsonl"     # Generated dataset
OUTPUT_FILE = "banana.json"
```

2. Run the following command to convert the dataset:

```bash
python data_format_convert.py
```

This script will generate a **`banana.json`** file.  
The format of this file is compatible with **LLaVA fine-tuning**.

## Model Release

The trained **Banana-VLM model will be released soon.**

Step 1: Dataset
Datset is used in this experiment is a subset of multicorp dataset available at https://data.mendeley.com/datasets/6243z8r6t6/1. A Preprocessed version is availble at https://drive.google.com/file/d/1oITuav4wgZB3NwJugUKX0X1FBJ6xn6F7/view?usp=sharing. click the link and download the dataset.

Step 2: Data generation using the below pipeline
render the pdf from image/vertical_pipeline14.pdf

open the 






1. Go to the **Dataset** directory and follow the provided link to download the dataset.

2. Go to the **BananaInstruct** directory and download the following:

   * Code
   * Attributes
   * External knowledge

3. Open `data_generation.py`, update the dataset folder path, and run the script.
   This will generate a file named **`banana.jsonl`**.

4. Run `data_format_convert.py` by specifying the generated `.jsonl` file.
   This will convert it into a **`.json`** file required for training.

5. To train the model, follow the official setup instructions of **LLaVA**:
   https://github.com/haotian-liu/LLaVA
