# Banana-VLM: Experiment Reproducing

## Steps to Reproduce the Experiment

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
