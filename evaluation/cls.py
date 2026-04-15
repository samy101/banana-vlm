
import os
import io
import sys
import re
import time
import pandas as pd
import unicodedata
import subprocess
from types import SimpleNamespace
from datetime import datetime
from difflib import SequenceMatcher
from llava.mm_utils import get_model_name_from_path
from llava.eval.run_llava import eval_model
from transformers.models.llama.modeling_llama import LlamaForCausalLM



if not hasattr(LlamaForCausalLM,"_patched_forward"):
    original_forward=LlamaForCausalLM.forward

    def forward_wrapper(self,*args,**kwargs):
        kwargs.pop("cache_position",None)
        return original_forward(self,*args,**kwargs)
    LlamaForCausalLM.forward=forward_wrapper
    LlamaForCausalLM._patched_forward=True



PROMPT = "Identify the disease present in this crop image. Respond with only the disease name."
DATASET_DIR = "/home/user/Downloads/agrogpt-20260218T141948Z-1-001/agrogpt/LLaVA/test"
OUTPUT_DIR = "./crop_reports"
os.makedirs(OUTPUT_DIR, exist_ok=True)



def get_gpu_memory():
    try:
        result=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,nounits,noheader"]
        )
        return int(result.decode("utf-8").strip().split("\n")[0])
    except:
        return -1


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
        overlap=len(gt_tokens&pred_tokens)/len(gt_tokens|pred_tokens)
        if overlap>=overlap_thresh:
            return True


    similarity=SequenceMatcher(None,gt_clean,pred_clean).ratio()
    return similarity >= sim_thresh


def infer_single(model_path, model_base, image_path, prompt):

    args=SimpleNamespace(
        model_path=model_path,
        model_base=model_base,
        model_name=get_model_name_from_path(model_path),
        query=prompt,
        conv_mode=None,
        image_file=image_path,
        sep=",",
        temperature=0,
        top_p=None,
        num_beams=1,
        max_new_tokens=256
    )

    old_stdout=sys.stdout
    sys.stdout=io.StringIO()

    try:
        eval_model(args)
        raw_output=sys.stdout.getvalue()
    finally:
        sys.stdout=old_stdout

    lines=[l.strip() for l in raw_output.split("\n") if l.strip()]
    return lines[-1] if lines else ""



def evaluate_crop(crop_name,crop_path,model_path,model_base=None):

    print(f"\nEvaluating: {crop_name}")
    samples=[]
    for disease in sorted(os.listdir(crop_path)):
        disease_dir=os.path.join(crop_path,disease)
        if not os.path.isdir(disease_dir):
            continue
        for img in os.listdir(disease_dir):
            if img.lower().endswith((".jpg",".png",".jpeg")):
                samples.append((os.path.join(disease_dir, img),disease))

    if not samples:
        print("No valid images found.")
        return

    results=[]
    correct=0

    latencies=[]
    gpu_usage_list=[]
    start_total=time.time()

    timestamp=datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path=os.path.join(
        OUTPUT_DIR,
        f"{crop_name}_report_{timestamp}.csv"
    )

    for idx,(img_path,gt_label) in enumerate(samples,1):
        print(f"[{idx}/{len(samples)}] {os.path.basename(img_path)}")
        start_time=time.time()
        gpu_before=get_gpu_memory()
        prediction=infer_single(model_path,model_base,img_path,PROMPT)
        gpu_after=get_gpu_memory()
        end_time=time.time()
        latency=end_time-start_time
        gpu_used=max(gpu_after-gpu_before,0)
        latencies.append(latency)
        gpu_usage_list.append(gpu_used)

        is_correct = check_match(gt_label, prediction)
        if is_correct:
         correct += 1

        results.append({
            "Image": img_path,
            "Ground Truth": gt_label,
            "Prediction": prediction,
            "Result": "Correct" if is_correct else "Incorrect",
            "Latency (s)": round(latency, 3),
            "GPU Used (MB)": gpu_used
        })

        
        if idx%5==0:
            temp_acc=(correct/idx)*100
            df_temp=pd.DataFrame(results)
            df_temp["Running Accuracy (%)"]=[temp_acc]+[""]*(len(df_temp)-1)
            df_temp.to_csv(csv_path,index=False)
            print(f"Saved checkpoint at {idx} samples")


    total_time=time.time()-start_total
    total_samples=len(samples)
    accuracy=(correct/total_samples)*100
    avg_latency=sum(latencies)/len(latencies)
    throughput=total_samples/total_time
    avg_gpu=sum(gpu_usage_list)/len(gpu_usage_list)

    print("\nFinal Results")
    print(f"Accuracy: {accuracy:.2f}% ({correct}/{total_samples})")
    print(f"Avg Latency: {avg_latency:.3f} s/image")
    print(f"Throughput: {throughput:.2f} images/sec")
    print(f"Avg GPU Usage per inference: {avg_gpu:.2f} MB")

    df_final=pd.DataFrame(results)
    df_final["Final Accuracy (%)"]=[accuracy]+[""]*(len(df_final)-1)
    df_final.to_csv(csv_path,index=False)
    print(f"Report saved at: {csv_path}")



if __name__ == "__main__":

    MODEL_PATH = "/home/user/Downloads/agrogpt-20260218T141948Z-1-001/agrogpt/LLaVA/checkpoints/llava-v1.5-7b-lora-banana-vlm_new_epoch_7"
    MODEL_BASE = "liuhaotian/llava-v1.5-7b"

    for crop in sorted(os.listdir(DATASET_DIR)):
        crop_dir=os.path.join(DATASET_DIR, crop)
        if os.path.isdir(crop_dir):
            evaluate_crop(
                crop_name=crop,
                crop_path=crop_dir,
                model_path=MODEL_PATH,
                model_base=MODEL_BASE
            )
    print("\nAll evaluations completed.\n")

"""--- Final Results ---
Accuracy: 91.34% (728/797)
Avg Latency: 12.253 s/image
Throughput: 0.08 images/sec
Avg GPU Usage per inference: 29.36 MB
Report saved at: ./crop_reports/banana_report_20260412_212628.csv"""    
"""--- Final Results ---
Accuracy: 63.61% (507/797)
Avg Latency: 10.208 s/image
Throughput: 0.10 images/sec
Avg GPU Usage per inference: 45.14 MB
Report saved at: ./crop_reports/banana_report_20260413_001043.csv"""
"""
--- Final Results ---
Accuracy: 91.22% (727/797)
Avg Latency: 9.447 s/image
Throughput: 0.11 images/sec
Avg GPU Usage per inference: 24.64 MB
Report saved at: ./crop_reports/banana_report_20260413_163052.csv
"""