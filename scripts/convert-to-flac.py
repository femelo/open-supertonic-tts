#!/usr/bin/env python3

import pathlib
import subprocess
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

def convert_single_file(file_info):
    """Worker function to convert a single file."""
    wav_file, dest_file, relative_path = file_info
    try:
        dest_file.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "ffmpeg", "-i", str(wav_file), 
            str(dest_file), "-loglevel", "error", "-n"
        ], check=True)
        return f"✅ Done: {relative_path}"
    except subprocess.CalledProcessError:
        return f"❌ Error converting: {relative_path}"

def main():
    parser = argparse.ArgumentParser(description="Convert WAV files to FLAC in parallel.")
    parser.add_argument("source", type=str, help="Path to the source WAV folder")
    parser.add_argument("-w", "--workers", type=int, default=None, 
                        help="Number of parallel processes (defaults to CPU count)")
    
    args = parser.parse_args()
    source_path = pathlib.Path(args.source).resolve()
    
    if not source_path.is_dir():
        print(f"Error: {args.source} is not a valid directory.")
        return

    target_path = source_path.parent / f"{source_path.name}_flac"
    wav_files = list(source_path.rglob("*.wav"))
    
    if not wav_files:
        print("No .wav files found.")
        return

    tasks = [
        (f, target_path / f.relative_to(source_path).with_suffix(".flac"), f.relative_to(source_path))
        for f in wav_files
    ]

    print(f"🚀 Starting conversion of {len(tasks)} files using {args.workers or 'all'} workers...")

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(convert_single_file, t) for t in tasks]
        for future in as_completed(futures):
            print(future.result())

    print(f"\n✨ Done! Files saved to: {target_path}")

if __name__ == '__main__':
    main()

