# reverse-text

<a href="https://github.com/PrimeIntellect-ai/verifiers/tree/main/environments/reverse_text">
<img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="Source Code">
</a>

### Overview

- **Environment ID**: `reverse-text`
- **Short description**: Reverse a given text; evaluated by LCS similarity between the parsed answer and ground-truth reversal.
- **Tags**: text, transformation, single-turn, xml

### Datasets

- **Primary dataset(s)**: difficulty-specific TinyStories datasets under `13point5/reverse-text-tinystories-{difficulty}`
- **Source links**:
  - [13point5/reverse-text-tinystories-easy](https://huggingface.co/datasets/13point5/reverse-text-tinystories-easy)
  - [13point5/reverse-text-tinystories-medium](https://huggingface.co/datasets/13point5/reverse-text-tinystories-medium)
  - [13point5/reverse-text-tinystories-hard](https://huggingface.co/datasets/13point5/reverse-text-tinystories-hard)
- **Split sizes**: Uses `train` for training and `test` for eval automatically

### Task

- **Type**: single-turn
- **Rubric overview**: LCS ratio between parsed answer and target reversed text

### Quickstart

Run an evaluation with default settings:

```bash
prime eval run reverse-text
```

Choose a difficulty explicitly:

```bash
prime eval run reverse-text \
  -a '{"difficulty": "easy"}' \
  -m openai/gpt-4o-mini \
  -n 20 -r 3 -t 1024
```

Notes:

- Use `-a` / `--env-args` to pass environment-specific configuration as a JSON object.

### Environment Arguments

| Arg          | Type | Default  | Description                                            |
| ------------ | ---- | -------- | ------------------------------------------------------ |
| `difficulty` | str  | `"easy"` | Difficulty bucket to load: `easy`, `medium`, or `hard` |

The dataset owner, repo prefix, train/test split mapping, and system prompt are hardcoded in the local environment so `difficulty` is the only dataset-selection argument.

### Metrics

| Metric   | Meaning                                                |
| -------- | ------------------------------------------------------ |
| `reward` | LCS similarity between reversed text and parsed answer |
