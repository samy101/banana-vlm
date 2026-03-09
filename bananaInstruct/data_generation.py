import os
import json
import subprocess
import time
from pathlib import Path

# =========================
# PATHS
# =========================
DATASET_DIR = Path("dataset")
ATTRIBUTES_DIR = Path("other/attribute")
EXTERNAL_DIR = Path("other/new_external")

TEMP_DESCRIPTIONS_FILE = "banana_desc.jsonl"
STAGE2_FILE = "banana_stage2.jsonl"
FINAL_OUTPUT_FILE = "banana_disease.jsonl"

OLLAMA_TIMEOUT = 300


# =========================
# UTILS
# =========================
def read_txt_file(file_path):
    path = Path(file_path)

    if not path.exists():
        print(f"File not found: {file_path}")
        return ""

    try:
        return path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        pass

    try:
        return path.read_text(encoding="latin-1").strip()
    except UnicodeDecodeError:
        pass

    try:
        with open(path, "rb") as f:
            return f.read().decode(errors="ignore").strip()
    except Exception as e:
        print(f"Failed to read file: {file_path} | {e}")
        return ""


def call_ollama(model: str, prompt: str, image_path: str = None):
    try:
        if image_path:
            result = subprocess.run(
                ["ollama", "run", model],
                input=json.dumps({
                    "model": model,
                    "prompt": prompt,
                    "images": [str(Path(image_path).resolve())],
                    "stream": False
                }).encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=OLLAMA_TIMEOUT
            )
        else:
            result = subprocess.run(
                ["ollama", "run", model],
                input=prompt.encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=OLLAMA_TIMEOUT
            )

        return result.stdout.decode(errors="ignore").strip()

    except subprocess.TimeoutExpired:
        print(f"⏰ Timeout from {model}")
        return ""
    except Exception as e:
        print(f"Ollama error: {e}")
        return ""

# =========================
# STAGE 1 — IMAGE DESCRIPTIONS
# =========================
def generate_descriptions():

    processed = set()
    if Path(TEMP_DESCRIPTIONS_FILE).exists():
        with open(TEMP_DESCRIPTIONS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                processed.add(json.loads(line)["image_path"])
        print(f"🔄 Stage 1 resume: {len(processed)} images")

    with open(TEMP_DESCRIPTIONS_FILE, "a", encoding="utf-8") as desc_out:

        for dataset_dir in DATASET_DIR.iterdir():
            if not dataset_dir.is_dir():
                continue

            dataset_name = dataset_dir.name

            for class_dir in dataset_dir.iterdir():
                if not class_dir.is_dir():
                    continue

                class_label = class_dir.name
                attr_path = ATTRIBUTES_DIR / dataset_name / f"{class_label}.txt"
                attributes = read_txt_file(attr_path)

                # 🔹 Determine health status from class name
                if "healthy" in class_label.lower():
                    health_status = "healthy (not a disease)"
                else:
                    health_status = f"diseased (plant disease: {class_label})"

                for image_path in (p for p in class_dir.iterdir()
                                   if p.suffix.lower() in [".jpg", ".jpeg"]):

                    rel_path = image_path.relative_to(DATASET_DIR).as_posix()
                    if rel_path in processed:
                        continue

                    print(f"[Stage 1] {rel_path}")

                    prompt = (
                        f"You are an agricultural assistant. "
                        f"Describe this image of a {class_label} from the {dataset_name} dataset. "
                        f"Based on the class/file name, this plant is classified as {health_status}. "
                        f"If diseased, clearly describe the visible symptoms. "
                        f"If healthy, describe the normal plant characteristics."
                    )

                    description = call_ollama("llava:13b", prompt, image_path=image_path)

                    desc_out.write(json.dumps({
                        "image_path": rel_path,
                        "dataset": dataset_name,
                        "class": class_label,
                        "attributes": attributes,
                        "health_status": health_status,
                        "description": description if description else "[FAILED]"
                    }, ensure_ascii=False) + "\n")

                    desc_out.flush()

    print("✅ Stage 1 complete")

# =========================
# STAGE 2 — MULTI-TURN QA
# =========================
def generate_multiturn_qa():

    processed = set()
    if Path(STAGE2_FILE).exists():
        with open(STAGE2_FILE, "r", encoding="utf-8") as f:
            for line in f:
                processed.add(json.loads(line)["image_path"])
        print(f"🔄 Stage 2 resume: {len(processed)} images")

    with open(TEMP_DESCRIPTIONS_FILE, "r", encoding="utf-8") as infile, \
         open(STAGE2_FILE, "a", encoding="utf-8") as stage2_out:

        for line in infile:
            data = json.loads(line)

            if data["image_path"] in processed:
                continue

            class_label = data["class"]
            dataset_name = data["dataset"]

            ext_path = EXTERNAL_DIR / dataset_name / f"{class_label}.txt"
            external_knowledge = read_txt_file(ext_path)

            print(f"[Stage 2] {data['image_path']}")

            prompt = f"""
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
Image Description: {data["description"]}
Attributes: {data["attributes"]}
External Knowledge: {external_knowledge}
"""

            multiturn = call_ollama("mistral", prompt)

            data["external_knowledge"] = external_knowledge
            data["multi_turn_conversation"] = multiturn if multiturn else "[FAILED]"

            stage2_out.write(json.dumps(data, ensure_ascii=False) + "\n")
            stage2_out.flush()

    print("✅ Stage 2 complete")


# =========================
# STAGE 3 — SIMPLE QA
# =========================
def generate_simple_qa():

    processed = set()
    if Path(FINAL_OUTPUT_FILE).exists():
        with open(FINAL_OUTPUT_FILE, "r", encoding="utf-8") as f:
            for line in f:
                processed.add(json.loads(line)["image_path"])
        print(f"🔄 Stage 3 resume: {len(processed)} images")

    with open(STAGE2_FILE, "r", encoding="utf-8") as stage2_in, \
         open(FINAL_OUTPUT_FILE, "a", encoding="utf-8") as outfile:

        for line in stage2_in:
            data = json.loads(line)

            if data["image_path"] in processed:
                continue

            print(f"[Stage 3] {data['image_path']}")

            prompt = f"""
You are a helpful agricultural tutor.

Generate 3–5 short Q&A pairs.

Rules:
- Start each question with "Q:" and answer with "A:".
- Answers must be single words only.
- No explanations.

Context:
Image Description: {data['description']}
Attributes: {data['attributes']}
External Knowledge: {data['external_knowledge']}
"""

            simple_qa = call_ollama("mistral", prompt)

            data["simple_qa"] = simple_qa if simple_qa else "[FAILED]"

            outfile.write(json.dumps(data, ensure_ascii=False) + "\n")
            outfile.flush()

    print("✅ Stage 3 complete")

def format_time(seconds):
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins}m {secs}s"
# =========================
# MAIN
# =========================
# =========================
# MAIN
# =========================
if __name__ == "__main__":

    total_start = time.time()

    print("\n🚀 Stage 1: Image Descriptions")
    stage1_start = time.time()
    generate_descriptions()
    stage1_time = time.time() - stage1_start
    print(f"⏱ Stage 1 completed in {format_time(stage1_time)}")

    print("\n🚀 Stage 2: Multi-turn QA")
    stage2_start = time.time()
    generate_multiturn_qa()
    stage2_time = time.time() - stage2_start
    print(f"⏱ Stage 2 completed in {format_time(stage2_time)}")

    print("\n🚀 Stage 3: Simple QA")
    stage3_start = time.time()
    generate_simple_qa()
    stage3_time = time.time() - stage3_start
    print(f"⏱ Stage 3 completed in {format_time(stage3_time)}")

    total_time = time.time() - total_start

    print("\n🎉 Dataset generation complete.")
    print("Final file:", FINAL_OUTPUT_FILE)
    print(f"🕒 Total runtime: {format_time(total_time)}")