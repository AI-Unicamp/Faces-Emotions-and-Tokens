#!/usr/bin/env python3
import os
import re
import shutil
from glob import glob

# --- CONFIGURATION ---
# Folder containing the original video files
INPUT_DIR = "videos_originais" 

# Structured destination folder (must match the one used by app.py)
OUTPUT_DIR = "samples"

# Set to True to only preview the changes in the terminal.
# Set to False to actually copy and rename the files.
DRY_RUN = False
# --------------------

SYLLABLES = [
    "ABA", "AKA", "ACHA", "ADA", "AFA", "AGA", "AJA", "APA", "ASSA", "ATA", "AVA", "AZA",
    "IBI", "IKI", "ICHI", "IDI", "IFI", "IGI", "IJI", "IPI", "ISSI", "ITI", "IVI", "IZI",
    "UBU", "UKU", "UCHU", "UDU", "UFU", "UGU", "UJU", "UPU", "USSU", "UTU", "UVU", "UZU"
]

EMOTIONS = ["happy", "sad", "angry", "alegria", "tristeza", "raiva"]

EMOTION_NORM_MAP = {
    "alegria": "happy",
    "tristeza": "sad",
    "raiva": "angry",
    "happy": "happy",
    "sad": "sad",
    "angry": "angry"
}

def parse_and_rename(filename):
    base, ext = os.path.splitext(filename)
    
    # Remove the redundant "_video" suffix if present
    cleaned_base = re.sub(r'_video$', '', base, flags=re.IGNORECASE)
    cleaned_base = re.sub(r'_video_', '_', cleaned_base, flags=re.IGNORECASE)
    
    # -----------------------------------------------------------------------
    # PRIORITY RULE FOR STAGE 3 (dynamic / constant detection)
    # If the file name contains "dynamic" or "constant", it belongs to Stage 3.
    # Example: id01_p01_e02_f29_constant_100_680.mp4 -> stage3_id01_p01_e02_f29_constant.mp4
    # -----------------------------------------------------------------------
    match_s3 = re.search(r"(?i)(.+?)_(dynamic|constant)", cleaned_base)
    if match_s3:
        s3_id = match_s3.group(1)            # Extract the identifier (e.g. id01_p01_e02_f29)
        s3_type = match_s3.group(2).lower()  # Extract whether it is dynamic or constant
        new_name = f"stage3_{s3_id}_{s3_type}{ext}"
        return "Stage 3", new_name

    # 1. Identify the syllable (stages 1 and 2)
    found_syllable = None
    for syl in SYLLABLES:
        # Look for the exact syllable delimited by underscores
        if f"_{syl}_" in f"_{cleaned_base}_".upper():
            found_syllable = syl
            break

    # 2. Identify the emotion
    found_emotion = None
    for emo in EMOTIONS:
        if emo in cleaned_base.lower():
            found_emotion = emo
            break
            
    norm_emotion = EMOTION_NORM_MAP.get(found_emotion) if found_emotion else None

    # 3. Clean the string to extract the noise level
    noise_part = cleaned_base
    if found_syllable:
        noise_part = re.sub(rf"(?i){found_syllable}", "", noise_part)
    if found_emotion:
        noise_part = re.sub(rf"(?i){found_emotion}", "", noise_part)
        
    noise_part = noise_part.strip("_")
    noise_part = re.sub(r"__+", "_", noise_part)
    
    if not noise_part or "clean" in noise_part.lower():
        noise_part = "clean"

    # 4. Classify and build the new name
    if found_syllable and not norm_emotion:
        # Stage 1
        new_name = f"stage1_{found_syllable}_{noise_part}{ext}"
        return "Stage 1", new_name
        
    elif found_syllable and norm_emotion:
        # Stage 2
        new_name = f"stage2_{found_syllable}_{norm_emotion}_{noise_part}{ext}"
        return "Stage 2", new_name
        
    elif norm_emotion and not found_syllable:
        # Legacy Stage 3 (legacy files named only with an emotion)
        digits = re.findall(r'\d+', cleaned_base)
        index = digits[0] if digits else "1"
        new_name = f"stage3_{norm_emotion}_{index}{ext}"
        return "Stage 3 (legacy)", new_name
        
    return None, None

def main():
    if not os.path.exists(INPUT_DIR):
        print(f"[ERROR] Input folder '{INPUT_DIR}' does not exist.")
        print("Create it and put the original videos inside it.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    extensions = ["*.mp4", "*.webm", "*.ogg", "*.mov"]
    files = []
    for ext in extensions:
        files.extend(glob(os.path.join(INPUT_DIR, ext)))
        
    if not files:
        print(f"No video file found in '{INPUT_DIR}'.")
        return

    print(f"Scanning: '{INPUT_DIR}'")
    if DRY_RUN:
        print("=== DRY RUN MODE ===")
        print("No file will be modified.\n")

    success_count = 0
    for filepath in sorted(files):
        filename = os.path.basename(filepath)
        stage_detected, new_name = parse_and_rename(filename)
        
        if new_name:
            success_count += 1
            print(f"Original: {filename}")
            print(f"  -> Destination ({stage_detected}): {new_name}")
            
            if not DRY_RUN:
                dest_path = os.path.join(OUTPUT_DIR, new_name)
                # Copy instead of move, to keep the original files untouched
                shutil.copy2(filepath, dest_path)
        else:
            print(f"[X] Skipped (unrecognized pattern): {filename}")
            
    print("\n------------------------------------------------")
    print(f"Scan finished. Valid files found: {success_count}/{len(files)}")
    if DRY_RUN:
        print("\nTo apply the changes, set DRY_RUN = False in this script.")

if __name__ == "__main__":
    main()