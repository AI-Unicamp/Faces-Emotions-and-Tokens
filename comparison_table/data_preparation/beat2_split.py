#!/usr/bin/env python3
"""
BEAT2 Dataset Preprocessing for FaceDiffuser
Converts BEAT2 FLAME parameters to training format using official train/test split

Cuts every BEAT2 recording into 10 s chunks of FLAME parameters (100 expression + 3 jaw)
and audio, named {split}_{utterance}_{chunk:03d}, as expected by the GRU decoders.

Usage (from comparison_table/):
    python data_preparation/beat2_split.py \
        --beat2_dir data/BEAT2/beat_english_v2.0.0 --output_dir data/beat2
"""
import numpy as np
import pickle
import os
import pandas as pd
import scipy.io.wavfile as wav
from pathlib import Path
import logging
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Output directories (FLAME parameters and audio chunks)
SEQ_SAVE_PATH = "vertices_npy"
AUDIO_SAVE_PATH = "wav"

# Optional: ARKit transformation
USE_ARKIT = True

if USE_ARKIT:
    # ARKit utilities from comparison_table/cosyvoice2_trans/utils.py
    try:
        import importlib.util
        _spec = importlib.util.spec_from_file_location(
            "utils_cosy", Path(__file__).resolve().parent.parent / "cosyvoice2_trans" / "utils.py")
        _utils = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_utils)
        load_flame_to_arkit_transform = _utils.load_flame_to_arkit_transform
        flame_to_arkit_blendshapes = _utils.flame_to_arkit_blendshapes
        apply_arkit_mask = _utils.apply_arkit_mask
        get_arkit_mask = _utils.get_arkit_mask
    except Exception:
        logging.error("ARKit utils not found (comparison_table/cosyvoice2_trans/utils.py).")
        USE_ARKIT = False


def load_split_csv(csv_path):
    """
    Load train/test/val split from CSV
    
    Expected CSV format:
        filename,split
        utterance_001,train
        utterance_002,train
        utterance_003,val
        utterance_004,test
        utterance_005,additional
        ...
    
    Returns:
        dict: {filename: split_label}
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    # Handle different possible column names
    if 'filename' not in df.columns:
        # Try to infer columns
        if len(df.columns) >= 2:
            logging.warning(f"CSV columns {df.columns.tolist()} don't match expected format. Using first two columns.")
            df.columns = ['filename', 'split'] + list(df.columns[2:])
        else:
            raise ValueError(f"CSV must have at least 2 columns. Found: {df.columns.tolist()}")
    
    if 'split' not in df.columns:
        # Check for alternative names
        for col in ['Split', 'set', 'Set', 'subset']:
            if col in df.columns:
                df.rename(columns={col: 'split'}, inplace=True)
                break
        else:
            raise ValueError(f"CSV must have 'split' column. Found: {df.columns.tolist()}")
    
    split_dict = {}
    split_counts = {}
    
    for _, row in df.iterrows():
        filename = str(row['filename']).replace('.npz', '').replace('.wav', '').strip()
        split_label = str(row['split']).lower().strip()
        
        # Normalize split labels
        if split_label in ['train', 'training']:
            split_label = 'train'
        elif split_label in ['test', 'testing']:
            split_label = 'test'
        elif split_label in ['val', 'validation', 'valid']:
            split_label = 'val'
        elif split_label in ['additional', 'extra']:
            split_label = 'additional'
        else:
            logging.warning(f"Unknown split label '{split_label}' for {filename}, skipping")
            continue
        
        split_dict[filename] = split_label
        split_counts[split_label] = split_counts.get(split_label, 0) + 1
    
    # Log statistics
    logging.info("Loaded split CSV:")
    for split_label, count in sorted(split_counts.items()):
        logging.info(f"  {split_label}: {count} files")
    
    return split_dict

def extract_flame_params(npz_path, use_arkit=False, arkit_transform=None, arkit_mask=None):
    """
    Extract FLAME parameters from BEAT2 .npz file
    
    Args:
        npz_path: Path to BEAT2 .npz file
        use_arkit: Whether to convert to ARKit blendshapes
        arkit_transform: Transformation matrix (103, 51)
        arkit_mask: Mask for ARKit blendshapes
    
    Returns:
        facial_params: (num_frames, param_dim) where param_dim is:
            - 103 if use_arkit=False (100 exp + 3 jaw)
            - 51 if use_arkit=True (ARKit blendshapes)
    """
    try:
        data = np.load(npz_path, allow_pickle=True)
    except Exception as e:
        logging.error(f"Failed to load {npz_path}: {e}")
        return None
    
    # BEAT2 structure:
    # - expressions: (num_frames, 100) - FLAME expression parameters
    # - poses: (num_frames, 165) - FLAME pose parameters (jaw at indices 66-69)
    
    if 'expressions' not in data:
        logging.error(f"'expressions' key not found in {npz_path}. Available keys: {list(data.keys())}")
        return None
    
    if 'poses' not in data:
        logging.error(f"'poses' key not found in {npz_path}. Available keys: {list(data.keys())}")
        return None
    
    expressions = data['expressions']  # (T, 100)
    poses = data['poses']  # (T, 165)
    
    # Validate shapes
    if expressions.ndim != 2 or expressions.shape[1] != 100:
        logging.error(f"Invalid expressions shape in {npz_path}: {expressions.shape}, expected (T, 100)")
        return None
    
    if poses.ndim != 2 or poses.shape[1] < 69:
        logging.error(f"Invalid poses shape in {npz_path}: {poses.shape}, expected (T, >=69)")
        return None
    
    # Extract jaw parameters (indices 66-69 in FLAME poses)
    jaw = poses[:, 66:69]  # (T, 3)
    
    # Ensure same number of frames
    min_frames = min(len(expressions), len(jaw))
    expressions = expressions[:min_frames]
    jaw = jaw[:min_frames]
    
    # Concatenate to get full FLAME facial params
    flame_params = np.concatenate([expressions, jaw], axis=1)  # (T, 103)
    
    if use_arkit:
        # Transform to ARKit blendshapes
        try:
            arkit_blendshapes = flame_to_arkit_blendshapes(flame_params, arkit_transform)
            
            # Apply mask if provided
            if arkit_mask is not None:
                arkit_blendshapes = apply_arkit_mask(arkit_blendshapes, arkit_mask)
            
            return arkit_blendshapes.astype(np.float32)
        except Exception as e:
            logging.error(f"Failed to transform to ARKit: {e}")
            return None
    else:
        return flame_params.astype(np.float32)


def process_sequence(
    npz_path,
    audio_path,
    output_name,
    split_label,
    chunk_duration=10.0,
    fps=30,
    use_arkit=False,
    arkit_transform=None,
    arkit_mask=None
):
    """
    Process a single BEAT2 sequence into chunks
    
    Args:
        npz_path: Path to .npz file
        audio_path: Path to .wav file
        output_name: Base name for output files
        split_label: 'train' or 'test'
        chunk_duration: Duration in seconds
        fps: Frame rate
        use_arkit: Convert to ARKit
        arkit_transform: ARKit transformation matrix
        arkit_mask: ARKit mask
    
    Returns:
        Number of chunks created
    """
    # Extract facial parameters
    facial_params = extract_flame_params(
        npz_path,
        use_arkit=use_arkit,
        arkit_transform=arkit_transform,
        arkit_mask=arkit_mask
    )
    
    if facial_params is None:
        return 0
    
    # Load audio
    if not os.path.exists(audio_path):
        logging.warning(f"Audio not found: {audio_path}")
        return 0
    
    try:
        fs, audio = wav.read(audio_path)
    except Exception as e:
        logging.error(f"Failed to load audio {audio_path}: {e}")
        return 0
    
    # Calculate chunk parameters
    chunk_frames = int(chunk_duration * fps)
    chunk_audio_samples = int(chunk_duration * fs)
    
    num_chunks = len(facial_params) // chunk_frames
    
    if num_chunks == 0:
        logging.warning(f"Sequence too short: {npz_path} ({len(facial_params)} frames, need {chunk_frames})")
        return 0
    
    # Save chunks
    chunks_created = 0
    for chunk_idx in range(num_chunks):
        # Extract facial parameter chunk
        start_frame = chunk_idx * chunk_frames
        end_frame = (chunk_idx + 1) * chunk_frames
        facial_chunk = facial_params[start_frame:end_frame]
        
        # Extract audio chunk
        start_audio = chunk_idx * chunk_audio_samples
        end_audio = (chunk_idx + 1) * chunk_audio_samples
        
        # Handle edge case where audio is shorter
        if end_audio > len(audio):
            end_audio = len(audio)
            if end_audio - start_audio < chunk_audio_samples * 0.9:  # Less than 90% of chunk
                logging.warning(f"Skipping incomplete audio chunk {chunk_idx} for {output_name}")
                continue
        
        audio_chunk = audio[start_audio:end_audio]
        
        # Create output name: {split}_{original_name}_{chunk_idx}
        save_name = f"{split_label}_{output_name}_{chunk_idx:03d}"
        
        # Save facial parameters
        try:
            np.save(
                os.path.join(SEQ_SAVE_PATH, f"{save_name}.npy"),
                facial_chunk
            )
        except Exception as e:
            logging.error(f"Failed to save {save_name}.npy: {e}")
            continue
        
        # Save audio
        try:
            wav.write(
                os.path.join(AUDIO_SAVE_PATH, f"{save_name}.wav"),
                fs,
                audio_chunk
            )
        except Exception as e:
            logging.error(f"Failed to save {save_name}.wav: {e}")
            continue
        
        chunks_created += 1
    
    return chunks_created


def find_file_in_dataset(beat2_dir, filename, extensions, subdirs):
    """
    Find a file in the BEAT2 dataset structure
    
    Args:
        beat2_dir: Base directory
        filename: Base filename (without extension)
        extensions: List of possible extensions
        subdirs: List of possible subdirectories
    
    Returns:
        Path to file if found, None otherwise
    """
    beat2_path = Path(beat2_dir)
    
    # Try each subdirectory and extension combination
    for subdir in subdirs:
        for ext in extensions:
            candidates = [
                beat2_path / subdir / f"{filename}{ext}",
                beat2_path / subdir / filename / f"{filename}{ext}",  # Some datasets have nested structure
            ]
            
            for candidate in candidates:
                if candidate.exists():
                    return candidate
    
    # Try root directory
    for ext in extensions:
        candidate = beat2_path / f"{filename}{ext}"
        if candidate.exists():
            return candidate
    
    return None


def process_dataset(
    beat2_dir,
    split_csv_path,
    use_arkit=False,
    arkit_transform=None,
    arkit_mask=None,
    chunk_duration=10.0,
    fps=30
):
    """
    Process entire BEAT2 dataset using CSV split
    """
    # Load split
    split_dict = load_split_csv(split_csv_path)
    
    stats = {
        'train': 0,
        'val': 0,
        'test': 0,
        'additional': 0,
        'skipped': 0,
        'total_chunks': 0,
        'files_processed': 0,
        'files_total': len(split_dict)
    }
    
    # Common BEAT2 subdirectory structures
    npz_subdirs = ['smplxflame_30', 'npz', 'flame_params', '']
    audio_subdirs = ['wave16k', 'audio', 'wav', '']
    
    # Process each file in the split
    logging.info(f"Processing {len(split_dict)} files...")
    
    for filename, split_label in tqdm(split_dict.items(), desc="Processing files"):
        # Find .npz file
        npz_path = find_file_in_dataset(
            beat2_dir,
            filename,
            ['.npz'],
            npz_subdirs
        )
        
        if npz_path is None:
            logging.debug(f"NPZ not found for: {filename}")
            stats['skipped'] += 1
            continue
        
        # Find audio file
        audio_path = find_file_in_dataset(
            beat2_dir,
            filename,
            ['.wav', '.mp3'],
            audio_subdirs
        )
        
        if audio_path is None:
            logging.debug(f"Audio not found for: {filename}")
            stats['skipped'] += 1
            continue
        
        # Process sequence
        num_chunks = process_sequence(
            npz_path=str(npz_path),
            audio_path=str(audio_path),
            output_name=filename,
            split_label=split_label,
            chunk_duration=chunk_duration,
            fps=fps,
            use_arkit=use_arkit,
            arkit_transform=arkit_transform,
            arkit_mask=arkit_mask
        )
        
        if num_chunks > 0:
            if split_label in stats:
                stats[split_label] += num_chunks
            stats['total_chunks'] += num_chunks
            stats['files_processed'] += 1
    
    return stats


def create_templates(param_dim):
    """
    Create neutral templates for BEAT2
    
    Args:
        param_dim: Parameter dimension (103 for FLAME, 51 for ARKit)
    
    Returns:
        dict: Templates dictionary
    """
    # BEAT2 uses a single neutral template (all zeros)
    templates = {
        'neutral': np.zeros((1, param_dim))
    }
    return templates


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Preprocess BEAT2 dataset for FaceDiffuser',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--beat2_dir', type=str, required=True,
                        help='Path to BEAT2 dataset (e.g., /path/to/beat_english_v2.0.0)')
    parser.add_argument('--split_csv', type=str, default=None,
                        help='Path to train_test_split.csv (default: beat2_dir/train_test_split.csv)')
    parser.add_argument('--output_dir', type=str, default='.',
                        help='Output directory for processed data')
    parser.add_argument('--use_arkit', action='store_true',
                        help='Convert FLAME to ARKit blendshapes')
    parser.add_argument('--arkit_transform', type=str, default='../arkit_to_flame.npy',
                        help='Path to ARKit transformation matrix')
    parser.add_argument('--arkit_categories', nargs='+', default=['jaw', 'mouth'],
                        help='ARKit categories to keep (e.g., jaw mouth eyebrow)')
    parser.add_argument('--chunk_duration', type=float, default=10.0,
                        help='Duration of each chunk in seconds')
    parser.add_argument('--fps', type=int, default=30,
                        help='Frame rate (BEAT2 default is 30)')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose logging')
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Update output paths
    global SEQ_SAVE_PATH, AUDIO_SAVE_PATH
    SEQ_SAVE_PATH = os.path.join(args.output_dir, SEQ_SAVE_PATH)
    AUDIO_SAVE_PATH = os.path.join(args.output_dir, AUDIO_SAVE_PATH)
    
    # Create output directories
    os.makedirs(SEQ_SAVE_PATH, exist_ok=True)
    os.makedirs(AUDIO_SAVE_PATH, exist_ok=True)
    
    logging.info("="*60)
    logging.info("BEAT2 Dataset Preprocessing")
    logging.info("="*60)
    logging.info(f"BEAT2 directory: {args.beat2_dir}")
    logging.info(f"Output directory: {args.output_dir}")
    logging.info(f"Chunk duration: {args.chunk_duration}s")
    logging.info(f"FPS: {args.fps}")
    
    # Find split CSV
    if args.split_csv is None:
        split_csv = os.path.join(args.beat2_dir, 'train_test_split.csv')
    else:
        split_csv = args.split_csv
    
    if not os.path.exists(split_csv):
        raise FileNotFoundError(
            f"Split CSV not found: {split_csv}\n"
            f"Please ensure train_test_split.csv exists in the BEAT2 dataset directory."
        )
    
    logging.info(f"Split CSV: {split_csv}")
    
    arkit_transform = None
    arkit_mask = None
    param_dim = 103  # FLAME (100 exp + 3 jaw)
    
    if args.use_arkit:
        logging.info("Loading ARKit transformation...")
        try:
            arkit_transform = load_flame_to_arkit_transform(args.arkit_transform)
            
            # Only create mask if categories are specified
            if args.arkit_categories and len(args.arkit_categories) > 0:
                arkit_mask = get_arkit_mask(args.arkit_categories)
                active_blendshapes = arkit_mask.sum()
                logging.info(f"  Using masked ARKit: {active_blendshapes}/51 blendshapes")
                logging.info(f"  Categories: {args.arkit_categories}")
            else:
                arkit_mask = None
                logging.info(f"  Using full ARKit: 51/51 blendshapes (no masking)")
            
            param_dim = 51  # ARKit
            
        except Exception as e:
            logging.error(f"Failed to load ARKit transformation: {e}")
            logging.error("Falling back to FLAME parameters")
            args.use_arkit = False
            param_dim = 103
    
    logging.info(f"Parameter dimension: {param_dim}")
    logging.info("="*60)
    
    # Process dataset
    logging.info("\nProcessing dataset...")
    stats = process_dataset(
        beat2_dir=args.beat2_dir,
        split_csv_path=split_csv,
        use_arkit=args.use_arkit,
        arkit_transform=arkit_transform,
        arkit_mask=arkit_mask,
        chunk_duration=args.chunk_duration,
        fps=args.fps
    )
    
    # Create templates
    logging.info("\nCreating templates...")
    templates = create_templates(param_dim)
    
    template_path = os.path.join(args.output_dir, "templates.pkl")
    with open(template_path, 'wb') as f:
        pickle.dump(templates, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    # Print summary
    logging.info("\n" + "="*60)
    logging.info("✅ Preprocessing Complete!")
    logging.info("="*60)
    logging.info(f"Files processed: {stats['files_processed']}/{stats['files_total']}")
    logging.info(f"Files skipped: {stats['skipped']}")
    logging.info(f"Train chunks: {stats['train']}")
    logging.info(f"Val chunks: {stats['val']}")
    logging.info(f"Test chunks: {stats['test']}")
    logging.info(f"Additional chunks: {stats['additional']}")
    logging.info(f"Total chunks: {stats['total_chunks']}")
    logging.info(f"Output directories:")
    logging.info(f"  Sequences: {SEQ_SAVE_PATH}/")
    logging.info(f"  Audio: {AUDIO_SAVE_PATH}/")
    logging.info(f"  Templates: {template_path}")
    logging.info(f"Parameter dimension: {param_dim} ({'ARKit' if args.use_arkit else 'FLAME'})")
    logging.info("="*60)
    
    # Warning if many files were skipped
    if stats['skipped'] > stats['files_processed'] * 0.1:
        logging.warning(f"\n⚠️  Many files were skipped ({stats['skipped']}/{stats['files_total']})")
        logging.warning("   This might indicate:")
        logging.warning("   - Incorrect BEAT2 directory structure")
        logging.warning("   - Missing .npz or .wav files")
        logging.warning("   - CSV contains files not present in the dataset")
        logging.warning("   Run with --verbose flag for more details")


if __name__ == '__main__':
    main()