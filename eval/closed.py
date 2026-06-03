

import os
import random
from PIL import Image
import google.generativeai as genai
from tqdm import tqdm
import zipfile





genai.configure(api_key="AIzaSyBWiFHAGJWBhXgd5WNQNPj1k9hiQkKh5Yg")
model = genai.GenerativeModel("gemini-2.5-flash")


# CLASSIFICATION


import os
import random
import re
import time
import pandas as pd
import unicodedata
from tqdm import tqdm
from PIL import Image
from difflib import SequenceMatcher
from sklearn.metrics import precision_recall_fscore_support


DATASET_DIR="ood_2/banana"
PAUSE_SECONDS=1.5
JITTER_SECONDS=0.5
RANDOM_SEED=42
CSV_PATH="banana_results.csv"
XLSX_PATH="banana_results.xlsx"


def normalize_label(label):
    if label is None:
        return ""
    return str(label).lower().replace("_", " ").strip()


def clean_prediction(pred):
    if pred is None:
        return ""
    pred=str(pred).lower()
    pred=re.sub(r"\b(the disease is|disease:|prediction:)\b", "", pred)
    pred=re.sub(r"[^a-z0-9\s]", " ", pred)
    pred=re.sub(r"\s+", " ", pred)
    return pred.strip()



def normalize_text(text):
    if not text:
        return ""

    text=text.lower()
    text=unicodedata.normalize("NFKD", text)
    text=re.sub(r"\(.*?\)", "", text)
    text=re.sub(r"[^a-z0-9\s]", " ", text)
    text=re.sub(r"\s+", " ", text)
    return text.strip()

def check_match(gt,pred,sim_thresh=0.6,overlap_thresh=0.5):

    gt_clean=normalize_text(gt)
    pred_clean=normalize_text(pred)

    if not gt_clean or not pred_clean:
        return False
    if gt_clean in pred_clean or pred_clean in gt_clean:
        return True


    gt_tokens = set(gt_clean.split())
    pred_tokens = set(pred_clean.split())

    if gt_tokens and pred_tokens:
        overlap=len(gt_tokens & pred_tokens)/len(gt_tokens | pred_tokens)
        if overlap>=overlap_thresh:
            return True

    
    similarity=SequenceMatcher(None,gt_clean,pred_clean).ratio()
    return similarity >= sim_thresh


def collect_all_images_by_class(root_dir):
    all_classes={}
    for name in sorted(os.listdir(root_dir)):
        class_dir=os.path.join(root_dir,name)
        if not os.path.isdir(class_dir):
            continue
        imgs=[
            os.path.join(class_dir,f)
            for f in os.listdir(class_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if imgs:
            all_classes[name]=imgs
    return all_classes


def evaluate_model(model,dataset,
                   csv_path="results.csv",
                   xlsx_path="results.xlsx",
                   pause_seconds=1.5,
                   jitter_seconds=0.5):

    processed_paths=set()
    existing_df=None

    if os.path.exists(csv_path):
        try:
            existing_df=pd.read_csv(csv_path)
            processed_paths=set(existing_df["image_path"].tolist())
            print(f"Resuming:{len(processed_paths)} already done")
        except:
            print("Starting fresh")

    results=[] if existing_df is None else existing_df.to_dict("records")

    correct=sum(r.get("correct",False) for r in results)
    total = len(results)

    
    prompt_template=(
        "Identify the disease present in this crop image. Respond with only the disease name."
    )

    for img_path,gt_label in tqdm(dataset,desc="Inferring"):
        if img_path in processed_paths:
            continue

        try:
            img=Image.open(img_path).convert("RGB")
            response=model.generate_content([img, prompt_template])
            pred_raw=getattr(response, "text", "")
            pred_clean=clean_prediction(pred_raw)

            gt_norm=normalize_label(gt_label)
            pred_norm=normalize_label(pred_clean)

            
            is_correct=check_match(gt_norm, pred_norm)

            results.append({
                "image_path":img_path,
                "ground_truth":gt_norm,
                "prediction_raw":pred_raw,
                "prediction_clean":pred_norm,
                "correct":is_correct
            })

            total+=1
            if is_correct:
                correct+=1

        except Exception as e:
            results.append({
                "image_path":img_path,
                "ground_truth":normalize_label(gt_label),
                "prediction_raw":"",
                "prediction_clean":"",
                "correct":False,
                "error":str(e)
            })

        pd.DataFrame(results).to_csv(csv_path, index=False)
        time.sleep(pause_seconds+random.uniform(0,jitter_seconds))

    df=pd.DataFrame(results)
    accuracy=correct/total if total>0 else 0.0

    y_true=df["correct"].astype(int)
    y_pred=df["correct"].astype(int)

    precision,recall,f1,_=precision_recall_fscore_support(
        y_true,y_pred,average="binary",zero_division=0
    )

    df.to_csv(csv_path,index=False)

    try:
        with pd.ExcelWriter(xlsx_path) as writer:
            df.to_excel(writer, index=False)
    except:
        pass

    return {
        "accuracy":accuracy,
        "precision":precision,
        "recall":recall,
        "f1":f1
    },results


if __name__ =="__main__":

    random.seed(RANDOM_SEED)

    all_classes=collect_all_images_by_class(DATASET_DIR)
    if not all_classes:
        raise SystemExit("No image classes found")

    
    full_dataset=[]
    for cls, imgs in all_classes.items():
        for img in imgs:
            full_dataset.append((img, cls))

    print(f"Total images:{len(full_dataset)}")

    try:
        _=model
    except NameError:
        raise SystemExit("Define your model first")

    metrics,results=evaluate_model(
        model,
        full_dataset,
        csv_path=CSV_PATH,
        xlsx_path=XLSX_PATH,
        pause_seconds=PAUSE_SECONDS,
        jitter_seconds=JITTER_SECONDS
    )

    print("\nFINAL RESULTS")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1 Score : {metrics['f1']:.4f}")

# IDENTIFICATION
# 


import os
import random
import re
import time
import pandas as pd
import unicodedata
from tqdm import tqdm
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support


DATASET_DIR="ood_2/banana"
PAUSE_SECONDS=1.5
JITTER_SECONDS=0.5
RANDOM_SEED=42
CSV_PATH="banana_binary_results_2.5_flash_healthy.csv"
XLSX_PATH="banana_binary_results_2.5_flash_healthyxlsx"


PROMPT = "Is this crop diseased or not? Answer only yes or no."


def clean_text(x):
    if x is None:
        return ""
    x=str(x).lower()
    x=unicodedata.normalize("NFKD", x)
    x=re.sub(r'[^a-z0-9\s]', ' ', x)
    x=re.sub(r'\s+', ' ', x)
    return x.strip()

def get_gt(label):
    label=clean_text(label)
    if "healthy" in label:
        return "healthy"
    return "disease"

def get_pred(pred):
    pred=clean_text(pred)

    if "yes" in pred:
        return "disease"
    if "no" in pred:
        return "healthy"
    return "unknown"

def collect_all_images_by_class(root_dir):
    all_classes={}
    for name in sorted(os.listdir(root_dir)):
        class_dir=os.path.join(root_dir, name)
        if not os.path.isdir(class_dir):
            continue
        imgs=[
            os.path.join(class_dir, f)
            for f in os.listdir(class_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if imgs:
            all_classes[name]=imgs
    return all_classes


def evaluate_model(model,dataset,
                   csv_path="results.csv",
                   xlsx_path="results.xlsx",
                   pause_seconds=1.5,
                   jitter_seconds=0.5):

    processed_paths=set()
    existing_df=None

    if os.path.exists(csv_path):
        try:
            existing_df=pd.read_csv(csv_path)
            processed_paths=set(existing_df["image_path"].tolist())
            print(f"Resuming:{len(processed_paths)} already done")
        except:
            print("Starting fresh")

    results=[] if existing_df is None else existing_df.to_dict("records")

    correct=sum(r.get("correct", False) for r in results)
    total=len(results)

    for img_path, gt_label in tqdm(dataset, desc="Inferring"):
        if img_path in processed_paths:
            continue

        try:
            img=Image.open(img_path).convert("RGB")

            response=model.generate_content([img, PROMPT])
            pred_raw=getattr(response, "text", "")
            gt_bin = get_gt(gt_label)
            pred_bin = get_pred(pred_raw)

            is_correct=(gt_bin==pred_bin)
            results.append({
                "image_path": img_path,
                "ground_truth": gt_label,
                "gt_binary": gt_bin,
                "prediction_raw": pred_raw,
                "pred_binary": pred_bin,
                "correct": is_correct
            })

            total+=1
            if is_correct:
                correct+=1

        except Exception as e:
            results.append({
                "image_path": img_path,
                "ground_truth": gt_label,
                "gt_binary": get_gt(gt_label),
                "prediction_raw": "",
                "pred_binary": "unknown",
                "correct": False,
                "error": str(e)
            })

        
        pd.DataFrame(results).to_csv(csv_path, index=False)
        time.sleep(pause_seconds + random.uniform(0, jitter_seconds))

    df=pd.DataFrame(results)
    accuracy=correct/total if total > 0 else 0.0

    y_true=df["gt_binary"].map({"disease": 1, "healthy": 0})
    y_pred=df["pred_binary"].map({"disease": 1, "healthy": 0})

    precision,recall,f1,_=precision_recall_fscore_support(y_true,y_pred,average="binary",zero_division=0)

    df.to_csv(csv_path,index=False)

    try:
        with pd.ExcelWriter(xlsx_path) as writer:
            df.to_excel(writer, index=False)
    except:
        pass

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }, results



if __name__=="__main__":

    random.seed(RANDOM_SEED)

    all_classes=collect_all_images_by_class(DATASET_DIR)
    if not all_classes:
        raise SystemExit("No image classes found")

    
    full_dataset=[]
    for cls,imgs in all_classes.items():
        for img in imgs:
            full_dataset.append((img,cls))

    print(f"Total images: {len(full_dataset)}")

    try:
        _=model
    except NameError:
        raise SystemExit("Define your model first")

    metrics,results=evaluate_model(
        model,
        full_dataset,
        csv_path=CSV_PATH,
        xlsx_path=XLSX_PATH,
        pause_seconds=PAUSE_SECONDS,
        jitter_seconds=JITTER_SECONDS
    )

    print("\nFINAL RESULTS")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1 Score : {metrics['f1']:.4f}")