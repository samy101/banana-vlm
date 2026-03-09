import json
import uuid
import re
from pathlib import Path

INPUT_FILE = "banana_disease.jsonl"     # your generated dataset
OUTPUT_FILE = "banana.json"       # LLaVA official JSON format


# -------------------------------------------------
# ROBUST Q/A PARSER (handles mixed formats safely)
# -------------------------------------------------
def parse_qa_block(text):
    """
    Parses mixed Q/A formats safely:
    Supports:
    - Q:, Q1:, Q1/A1:
    - A:, A1:
    - Answer 1:, Answer 1 (A1):
    """
    if not text or not isinstance(text, str):
        return []

    qa_pairs = []
    current_q = None

    lines = [l.strip() for l in text.split("\n") if l.strip()]

    for line in lines:
        lower = line.lower()

        # -------- QUESTION --------
        if lower.startswith("q"):
            q = re.sub(
                r"^q[\d/]*\s*[:\-]?\s*",
                "",
                line,
                flags=re.I
            ).strip()
            if q:
                current_q = q

        # -------- ANSWER --------
        elif lower.startswith("a") or lower.startswith("answer"):
            a = re.sub(
                r"^answer\s*\d*\s*(\(a\d*\))?\s*[:\-]?\s*",
                "",
                line,
                flags=re.I
            )
            a = re.sub(
                r"^a\d*\s*[:\-]?\s*",
                "",
                a,
                flags=re.I
            ).strip()

            if current_q and a:
                qa_pairs.append((current_q, a))
                current_q = None

    return qa_pairs


# -------------------------------------------------
# MAIN CONVERSION FUNCTION
# -------------------------------------------------
def convert_to_llava_format():
    output_records = []

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)
            conversations = []

            # ------------------------------
            # 1. IMAGE DESCRIPTION TURN
            # ------------------------------
            if record.get("description"):
                conversations.append({
                    "from": "human",
                    "value": "<image>\nDescribe the image."
                })
                conversations.append({
                    "from": "gpt",
                    "value": record["description"].strip()
                })

            # ------------------------------
            # 2. MULTI-TURN QA
            # ------------------------------
            if record.get("multi_turn_conversation"):
                qa_pairs = parse_qa_block(record["multi_turn_conversation"])
                for q, a in qa_pairs:
                    conversations.append({
                        "from": "human",
                        "value": q
                    })
                    conversations.append({
                        "from": "gpt",
                        "value": a
                    })

            # ------------------------------
            # 3. SIMPLE QA
            # ------------------------------
            if record.get("simple_qa"):
                qa_pairs = parse_qa_block(record["simple_qa"])
                for q, a in qa_pairs:
                    conversations.append({
                        "from": "human",
                        "value": q
                    })
                    conversations.append({
                        "from": "gpt",
                        "value": a
                    })

            # Skip empty conversations
            if not conversations:
                continue

            # ------------------------------
            # FINAL LLaVA RECORD
            # ------------------------------
            output_records.append({
                "id": str(uuid.uuid4()),
                "image": record["image_path"],
                "conversations": conversations
            })

    # Write final JSON
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output_records, f, ensure_ascii=False, indent=2)

    print(f"✅ Converted {len(output_records)} records into LLaVA format")
    print(f"📄 Output file: {OUTPUT_FILE}")


# -------------------------------------------------
# ENTRY POINT
# -------------------------------------------------
if __name__ == "__main__":
    convert_to_llava_format()
