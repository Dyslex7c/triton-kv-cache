"""Select reproducible, article-disjoint calibration and evaluation windows for Qwen."""

from run_events import emit

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer


DATASET = "Salesforce/wikitext"
CONFIG = "wikitext-2-raw-v1"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DIGESTS = {
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}


def fetch_split(directory, split):
    emit("phase", "Loading WikiText split", split=split)
    filename = f"{split}-00000-of-00001.parquet"
    path = directory / filename
    if not path.exists():
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{CONFIG}/{filename}"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != DIGESTS[split]:
            raise ValueError(f"Unexpected download digest for {split}")
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[split]:
        raise ValueError(f"Cached {split} parquet does not match its pinned digest")
    return path


def articles(path):
    rows = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    starts = [i for i, row in enumerate(rows) if re.fullmatch(r"= [^=].* =", row.strip())]
    if not starts:
        raise ValueError("No WikiText article headings found")
    return [(rows[start].strip()[2:-2], "\n".join(rows[start:end]))
            for start, end in zip(starts, [*starts[1:], len(rows)])]


def sample(split, directory, tokenizer, count, length, seed):
    corpus = articles(fetch_split(directory, split))
    rng = random.Random(seed)
    order = list(range(len(corpus)))
    rng.shuffle(order)
    emit("phase", "Selecting token windows", split=split, windows=count)
    windows, selection = [], []
    for i in order:
        title, text = corpus[i]
        tokens = tokenizer.encode(text, add_special_tokens=False).ids
        if len(tokens) < length:
            continue
        start = rng.randrange(len(tokens) - length + 1)
        windows.append(tokens[start:start + length])
        selection.append({"article_index": i, "title": title, "token_start": start})
        if len(windows) == count:
            return windows, selection
    raise ValueError(f"Requested {count} articles, found only {len(windows)} eligible in {split}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(".models/wikitext"))
    parser.add_argument("--tokenizer", type=Path, default=Path(".models/qwen-fp16/tokenizer.json"))
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    calibration, train_articles = sample("train", args.directory, tokenizer, 24, 128, 419)
    test, test_articles = sample("test", args.directory, tokenizer, 48, 128, 420)
    if {a["title"] for a in train_articles} & {a["title"] for a in test_articles}:
        raise ValueError("Calibration and evaluation article titles overlap")
    dataset = {
        "name": DATASET, "config": CONFIG, "revision": REVISION, "parquet_sha256": DIGESTS,
        "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "selection": "Shuffle articles per split and draw one uniform 128-token window per "
                     "eligible article. Join original within-article rows with a newline, "
                     "tokenize without added special tokens, preserve case and punctuation.",
        "seeds": {"train": 419, "test": 420}, "window_length": 128,
        "calibration_articles": train_articles, "test_articles": test_articles,
    }
    path = args.directory / "windows.json"
    path.write_text(json.dumps({"dataset": dataset, "calibration": calibration, "test": test},
                               ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{path}: {len(calibration)} training windows, {len(test)} held-out test windows")


if __name__ == "__main__":
    main()
