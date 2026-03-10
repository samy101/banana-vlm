# Banana-VLM: Experiment Reproducing

## Steps to Reproduce the Experiment

first clone this github repo.
git clone https://github.com/samy101/banana-vlm.git

create a conda environment for this project.

conda create -n bananavlm python=3.10.19
conda activate bananavlm

install requirements.txt

pip install -r requirements.txt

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
