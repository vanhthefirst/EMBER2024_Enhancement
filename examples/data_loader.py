from huggingface_hub import hf_hub_download
import zipfile
import os
import pandas as pd
import glob
import json


def download_apk_dataset(path: str | None = None) -> str:
    """
    Download the EMBER2024 APK dataset from HuggingFace and extract it locally.

    Downloads the APK training set, APK test set, and challenge set from the
    joyce8/EMBER2024 HuggingFace repository. For the challenge set, only APK
    files are extracted and saved (the challenge zip contains all file formats).

    Note: The downloaded jsonl files contain duplicate entries (each file appears
    twice with the same sha256 hash and label). Use dedupe_dataset() after this
    function to remove duplicates before vectorization.

    Args:
        path: Directory to download zip files and extract dataset into.
              Defaults to './testing' if not provided.

    Returns:
        Path to the extracted dataset directory (path/APK_dataset/).

    Example:
        >>> extract_path = download_apk_dataset("./data")
        >>> # Files will be in ./data/APK_dataset/
    """

    if path is None:
        path = "./testing"

    if not os.path.exists(path):
        os.makedirs(path)

    # Download the zip files from Hugging Face Hub
    train_zip_path = hf_hub_download(
        repo_id="joyce8/EMBER2024",
        filename="APK_train.zip",
        repo_type="dataset",
        local_dir=path,
    )

    test_zip_path = hf_hub_download(
        repo_id="joyce8/EMBER2024",
        filename="APK_test.zip",
        repo_type="dataset",
        local_dir=path,
    )

    challenge_zip_path = hf_hub_download(
        repo_id="joyce8/EMBER2024",
        filename="challenge.zip",
        repo_type="dataset",
        local_dir=path,
    )

    extract_path = path + "/APK_dataset/"
    zip_paths = [train_zip_path, test_zip_path]

    for zip_path in zip_paths:
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_path)

    with zipfile.ZipFile(challenge_zip_path, "r") as z:
        for filename in sorted(z.namelist()):
            with z.open(filename) as f:
                lines = f.read().decode("utf-8").strip().split("\n")

                apk_lines = []
                for line in lines:
                    record = json.loads(line)
                    if record.get("file_type") == "APK":
                        apk_lines.append(line)

                if apk_lines:
                    output_filename = filename.replace(
                        "challenge_malicious", "APK_challenge_malicious"
                    )
                    output_path = os.path.join(extract_path, output_filename)
                    with open(output_path, "w") as f:
                        f.write("\n".join(apk_lines))

    # Verify
    all_files = sorted(os.listdir(extract_path))
    train_files = [f for f in all_files if "train" in f]
    test_files = [f for f in all_files if "test" in f]
    challenge_files = [f for f in all_files if "challenge" in f]

    print(f"\nFiles in clean directory:")
    print(f"  Train jsonl files: {len(train_files)}")
    print(f"  Test jsonl files:  {len(test_files)}")
    print(f"  Challenge jsonl files:  {len(challenge_files)}")
    print(f"  Total:             {len(all_files)}")
    print(f"JSONL files downloaded into {extract_path}")

    return extract_path


def dedupe_dataset(
    path_to_extracted_files: str | None = None, output_dir: str | None = None
) -> str:
    """
    Remove duplicate entries from EMBER2024 APK jsonl files.

    The EMBER2024 dataset contains a known duplication issue where each file
    appears twice in every weekly jsonl file with identical sha256 hashes and
    labels. This function deduplicates all jsonl files by keeping only the first
    occurrence of each unique sha256 hash.

    This function should be called after download_apk_dataset() and before
    thrember.create_vectorized_features() to ensure clean training data.

    Args:
        path_to_extracted_files: Path to the directory containing the raw
                                 (duplicated) jsonl files. Defaults to
                                 './testing/APK_dataset' if not provided.
        output_dir: Path to save the deduplicated jsonl files. Defaults to
                    './testing/deduped_APK_dataset' if not provided.

    Returns:
        Path to the output directory containing deduplicated jsonl files.

    Raises:
        ValueError: If no jsonl files are found in path_to_extracted_files.

    Example:
        >>> extract_path = download_apk_dataset("./data")
        >>> deduped_path = dedupe_dataset(extract_path, "./data/deduped")
        >>> thrember.create_vectorized_features(deduped_path)
    """

    if path_to_extracted_files is None:
        path_to_extracted_files = "./testing/APK_dataset"

    if output_dir is None:
        output_dir = "./testing/deduped_APK_dataset"

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    jsonl_files = sorted(glob.glob(os.path.join(path_to_extracted_files, "*.jsonl")))

    if not jsonl_files:
        raise ValueError(f"No jsonl files found in {path_to_extracted_files}")

    print(f"Found {len(jsonl_files)} jsonl files to deduplicate")

    total_before = 0
    total_after = 0

    for f in jsonl_files:
        df = pd.read_json(f, lines=True)
        before = len(df)
        df_deduped = df.drop_duplicates(subset=["sha256"])
        after = len(df_deduped)

        total_before += before
        total_after += after

        output_path = os.path.join(output_dir, os.path.basename(f))
        df_deduped.to_json(output_path, orient="records", lines=True)

        if before != after:
            print(f"  {os.path.basename(f)}: {before} → {after} rows")

    print(f"\nDeduplication complete:")
    print(f"  Total before: {total_before}")
    print(f"  Total after:  {total_after}")
    print(f"  Duplicates removed: {total_before - total_after}")
    print(f"  Output saved to: {output_dir}")

    return output_dir
