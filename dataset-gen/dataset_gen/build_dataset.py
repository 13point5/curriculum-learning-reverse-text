from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset

SOURCE_DATASET = "roneneldan/TinyStories"
TRAIN_SOURCE_SPLIT = "train"
TEST_SOURCE_SPLIT = "validation"
DEFAULT_OUTPUT_DIR = Path("data/processed/reverse-text-tinystories")
DEFAULT_TRAIN_SIZE = 4000
DEFAULT_TEST_SIZE = 500
DEFAULT_PREFIX_WORDS = 5
DEFAULT_WINDOW_WORDS = {
    "easy": 8,
    "medium": 14,
    "hard": 22,
}
SMOKE_TRAIN_SIZE = 12
SMOKE_TEST_SIZE = 4
SMOKE_MAX_STORIES = 200
DIFFICULTY_BINS = {
    "easy": (20, 74),
    "medium": (75, 98),
    "hard": (99, 160),
}
TEXT_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a reverse-text curriculum dataset from TinyStories."
    )
    parser.add_argument("--train-size", type=int, default=DEFAULT_TRAIN_SIZE)
    parser.add_argument("--test-size", type=int, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--easy-words", type=int, default=DEFAULT_WINDOW_WORDS["easy"])
    parser.add_argument(
        "--medium-words", type=int, default=DEFAULT_WINDOW_WORDS["medium"]
    )
    parser.add_argument("--hard-words", type=int, default=DEFAULT_WINDOW_WORDS["hard"])
    parser.add_argument("--max-stories", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--hf-repo-id", default=None)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        if args.train_size == DEFAULT_TRAIN_SIZE:
            args.train_size = SMOKE_TRAIN_SIZE
        if args.test_size == DEFAULT_TEST_SIZE:
            args.test_size = SMOKE_TEST_SIZE
        if args.max_stories is None:
            args.max_stories = SMOKE_MAX_STORIES
        if args.output_dir == DEFAULT_OUTPUT_DIR:
            args.output_dir = Path("data/processed/reverse-text-tinystories-smoke")

    if args.push_to_hub and not args.hf_repo_id:
        parser.error("--hf-repo-id is required when --push-to-hub is set")
    if min(args.easy_words, args.medium_words, args.hard_words) <= 0:
        parser.error("word counts must be positive integers")
    return args


def normalize_text(text: str) -> str:
    normalized = text.translate(TEXT_TRANSLATION)
    normalized = "".join(
        character if character.isprintable() else " " for character in normalized
    )
    return " ".join(normalized.split())


def difficulty_for_char_count(char_count: int) -> str | None:
    for difficulty, (minimum, maximum) in DIFFICULTY_BINS.items():
        if minimum <= char_count <= maximum:
            return difficulty
    return None


def build_targets(train_size: int, test_size: int) -> dict[str, int]:
    return {
        f"{difficulty}_{split_name}": (
            train_size if split_name == "train" else test_size
        )
        for difficulty in DIFFICULTY_BINS
        for split_name in ("train", "test")
    }


def summarize_numeric(values: list[int]) -> dict[str, float | int]:
    return {
        "min": min(values),
        "max": max(values),
        "mean": round(statistics.fmean(values), 2),
        "median": statistics.median(values),
    }


def print_summary(summary: dict) -> None:
    print()
    print("Built reverse-text dataset")
    print(f"Source dataset: {summary['source_dataset']}")
    print(f"Stories scanned: {summary['stories_scanned']}")
    print(f"Unique prompts kept: {summary['unique_prompts']}")
    print("Split sizes:")
    for split_name, split_summary in summary["splits"].items():
        print(
            f"  - {split_name}: {split_summary['rows']} rows "
            f"(chars {split_summary['char_count']['min']}-{split_summary['char_count']['max']}, "
            f"words {split_summary['word_count']['min']}-{split_summary['word_count']['max']})"
        )
    print("Top rejection reasons:")
    for reason, count in summary["rejections"].items():
        print(f"  - {reason}: {count}")
    print(f"Artifacts written to: {summary['output_dir']}")
    if summary.get("hf_repo_id"):
        print(f"Pushed to Hugging Face: {summary['hf_repo_id']}")


def build_prompt(words: list[str], start: int, window_words: int) -> tuple[int, list[str]] | None:
    end = start + window_words
    if end > len(words):
        return None
    return end, words[start:end]


def prompt_key(prompt: str) -> str:
    return prompt.lower()


def prompt_prefix_key(prompt_words: list[str], prefix_words: int) -> str:
    return " ".join(prompt_words[:prefix_words]).lower()


def prompt_prefixes(prompt_words: list[str]):
    for end in range(1, len(prompt_words)):
        yield " ".join(prompt_words[:end]).lower()


def collect_split_rows(
    *,
    source_split: str,
    target_split: str,
    source_dataset: str,
    max_stories: int | None,
    prefix_words: int,
    targets: dict[str, int],
    window_words_by_difficulty: dict[str, int],
    rows_by_split: dict[str, list[dict]],
    seen_prompts: set[str],
    seen_prompt_prefixes: set[str],
    seen_prefix_keys: set[str],
    rejections: Counter[str],
) -> int:
    stories_scanned = 0
    stream = load_dataset(source_dataset, split=source_split, streaming=True)

    for story_index, row in enumerate(stream):
        stories_scanned += 1
        if max_stories is not None and stories_scanned > max_stories:
            break

        words = normalize_text(row["text"]).split()
        if not words:
            rejections["empty_story"] += 1
            continue

        window_index = 0
        cursor = 0
        while cursor < len(words):
            accepted_prompt = False

            for difficulty in ("hard", "medium", "easy"):
                split_key = f"{difficulty}_{target_split}"
                if len(rows_by_split[split_key]) >= targets[split_key]:
                    continue

                candidate = build_prompt(words, cursor, window_words_by_difficulty[difficulty])
                if candidate is None:
                    continue

                next_cursor, prompt_words = candidate
                prompt = " ".join(prompt_words)
                dedupe_key = prompt_key(prompt)
                if dedupe_key in seen_prompts:
                    rejections["duplicate_prompt"] += 1
                    continue
                if dedupe_key in seen_prompt_prefixes:
                    rejections["prefix_of_existing_prompt"] += 1
                    continue
                if any(prefix in seen_prompts for prefix in prompt_prefixes(prompt_words)):
                    rejections["extends_existing_prompt"] += 1
                    continue
                prefix_key = prompt_prefix_key(prompt_words, prefix_words)
                if prefix_key in seen_prefix_keys:
                    rejections["shared_prefix"] += 1
                    continue

                char_count = len(prompt)
                actual_difficulty = difficulty_for_char_count(char_count)
                if actual_difficulty != difficulty:
                    rejections[f"{difficulty}_char_mismatch"] += 1
                    continue

                seen_prompts.add(dedupe_key)
                seen_prompt_prefixes.update(prompt_prefixes(prompt_words))
                seen_prefix_keys.add(prefix_key)
                rows_by_split[split_key].append(
                    {
                        "prompt": prompt,
                        "char_count": char_count,
                        "word_count": len(prompt_words),
                        "source": f"tinystories:{source_split}:{story_index}",
                    }
                )
                cursor = next_cursor
                window_index += 1
                accepted_prompt = True
                break

            if not accepted_prompt:
                cursor += 1

        if all(
            len(rows_by_split[f"{difficulty}_{target_split}"])
            >= targets[f"{difficulty}_{target_split}"]
            for difficulty in DIFFICULTY_BINS
        ):
            break

    return stories_scanned


def build_dataset(args: argparse.Namespace) -> tuple[DatasetDict, dict]:
    targets = build_targets(args.train_size, args.test_size)
    rows_by_split: dict[str, list[dict]] = defaultdict(list)
    seen_prompts: set[str] = set()
    seen_prompt_prefixes: set[str] = set()
    seen_prefix_keys: set[str] = set()
    rejections: Counter[str] = Counter()
    window_words_by_difficulty = {
        "easy": args.easy_words,
        "medium": args.medium_words,
        "hard": args.hard_words,
    }

    train_stories_scanned = collect_split_rows(
        source_split=TRAIN_SOURCE_SPLIT,
        target_split="train",
        source_dataset=SOURCE_DATASET,
        max_stories=args.max_stories,
        prefix_words=DEFAULT_PREFIX_WORDS,
        targets=targets,
        window_words_by_difficulty=window_words_by_difficulty,
        rows_by_split=rows_by_split,
        seen_prompts=seen_prompts,
        seen_prompt_prefixes=seen_prompt_prefixes,
        seen_prefix_keys=seen_prefix_keys,
        rejections=rejections,
    )
    test_stories_scanned = collect_split_rows(
        source_split=TEST_SOURCE_SPLIT,
        target_split="test",
        source_dataset=SOURCE_DATASET,
        max_stories=args.max_stories,
        prefix_words=DEFAULT_PREFIX_WORDS,
        targets=targets,
        window_words_by_difficulty=window_words_by_difficulty,
        rows_by_split=rows_by_split,
        seen_prompts=seen_prompts,
        seen_prompt_prefixes=seen_prompt_prefixes,
        seen_prefix_keys=seen_prefix_keys,
        rejections=rejections,
    )

    missing = {
        split: targets[split] - len(rows_by_split[split])
        for split in targets
        if len(rows_by_split[split]) < targets[split]
    }
    if missing:
        missing_text = ", ".join(f"{split}: {count}" for split, count in missing.items())
        raise RuntimeError(
            "Could not fill every requested split. "
            "Try increasing --max-stories or adjusting the per-difficulty word counts. "
            f"Missing: {missing_text}"
        )

    dataset_dict = DatasetDict(
        {split_name: Dataset.from_list(rows_by_split[split_name]) for split_name in targets}
    )

    summary = {
        "source_dataset": SOURCE_DATASET,
        "source_splits": {
            "train": TRAIN_SOURCE_SPLIT,
            "test": TEST_SOURCE_SPLIT,
        },
        "window_words": window_words_by_difficulty,
        "prefix_words": DEFAULT_PREFIX_WORDS,
        "stories_scanned": {
            "train": train_stories_scanned,
            "test": test_stories_scanned,
        },
        "unique_prompts": len(seen_prompts),
        "output_dir": str(args.output_dir),
        "splits": {},
        "rejections": dict(rejections.most_common(10)),
    }

    for split_name, dataset in dataset_dict.items():
        char_counts = dataset["char_count"]
        word_counts = dataset["word_count"]
        summary["splits"][split_name] = {
            "rows": len(dataset),
            "char_count": summarize_numeric(char_counts),
            "word_count": summarize_numeric(word_counts),
        }

    if args.hf_repo_id:
        summary["hf_repo_id"] = args.hf_repo_id

    return dataset_dict, summary


def write_outputs(dataset_dict: DatasetDict, summary: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, dataset in dataset_dict.items():
        dataset.to_parquet(str(output_dir / f"{split_name}.parquet"))
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    dataset_dict, summary = build_dataset(args)
    write_outputs(dataset_dict, summary, args.output_dir)

    if args.push_to_hub:
        push_kwargs = {"private": True} if args.private else {}
        dataset_dict.push_to_hub(args.hf_repo_id, **push_kwargs)

    print_summary(summary)


if __name__ == "__main__":
    main()
