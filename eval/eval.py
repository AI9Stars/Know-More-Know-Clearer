"""Offline accuracy evaluation of a checkpoint on a QA test set.

Generates one answer per question with vLLM and scores it with the same
normalized-containment accuracy used as the RL reward, so an offline number and
an in-loop validation number mean the same thing.

Input is JSON-Lines, one object per line::

    {"question": "who wrote the book the origin of species", "answer": "Charles Darwin"}

``answer`` may also be a list of acceptable strings, in which case a prediction
matching any one of them counts as correct.

Usage::

    python eval/eval.py \
        --model_path /path/to/merged_checkpoint \
        --input_file /path/to/NQ.jsonl \
        --output_dir /path/to/runs/eval

Writes ``<output_dir>/<task>.jsonl`` -- every input record plus the generated
``output`` and its ``accuracy`` -- and ``<output_dir>/<task>.summary.json``.
``run_eval.sh`` drives this script over several test sets and collects those
summaries into one table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent

try:
    from knowmore.metrics import compute_accuracy
except ImportError as exc:  # evaluation runs in the vLLM env, not the knowmore one
    # ``knowmore.metrics`` imports nothing but the standard library, so the
    # in-repo copy can be used directly without installing the package.
    sys.path.insert(0, str(REPO_ROOT / "Know-More"))
    try:
        from knowmore.metrics import compute_accuracy
    except ImportError:
        raise ImportError(
            "cannot import knowmore.metrics -- run this script from a clone of the "
            "repository, or `pip install -e Know-More` into the current environment"
        ) from exc

# The concise evaluation prompt. Note this is deliberately *not* the prompt the
# checkpoint was trained under -- training uses the longer
# "Please think about the reasoning process in the mind and then ..." string in
# Know-Clearer/verl/data/data_format.py and Know-More/sft/train_sft.py. Change
# this only together with a decision about which prompt the reported numbers
# should be measured at.
QA_PROMPT = "Please provide the user with the answer directly. "
QA_TEMPLATE = "Question: {}\nAnswer:"


def load_records(path: str) -> List[Dict[str, Any]]:
    """Read a ``.jsonl`` file (or a ``.json`` file holding a list) into dicts."""
    file_path = Path(path)
    if file_path.suffix == ".json":
        with file_path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, list):
            raise ValueError(f"{path}: expected a JSON list, got {type(data).__name__}")
        return data

    records: List[Dict[str, Any]] = []
    with file_path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: not valid JSON") from exc
    return records


def gold_answers(record: Dict[str, Any]) -> List[str]:
    """Normalize the ``answer`` field into a list of acceptable strings."""
    answer = record.get("answer")
    if answer is None:
        raise KeyError("record has no 'answer' field")
    if isinstance(answer, (list, tuple)):
        golds = [str(a) for a in answer if a is not None]
        if not golds:
            raise ValueError("record has an empty 'answer' list")
        return golds
    return [str(answer)]


def score(prediction: str, record: Dict[str, Any]) -> float:
    """1.0 if the prediction matches any acceptable answer for ``record``."""
    return max(compute_accuracy(prediction, gold) for gold in gold_answers(record))


def build_prompt(question: str) -> str:
    """The user-turn text for one question."""
    return QA_PROMPT + QA_TEMPLATE.format(question)


def render(tokenizer, prompt: str) -> str:
    """Wrap ``prompt`` in the model's chat template, if it has one."""
    if getattr(tokenizer, "chat_template", None) is None:
        return prompt
    messages = [{"role": "user", "content": prompt}]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model_path", required=True, help="HuggingFace-format checkpoint to evaluate.")
    parser.add_argument(
        "--tokenizer_path",
        default=None,
        help="Where to load the tokenizer and chat template from. Defaults to --model_path; "
        "point it at the backbone when a merged checkpoint ships no tokenizer files.",
    )
    parser.add_argument("--input_file", required=True, help="Test set, one JSON object per line.")
    parser.add_argument("--output_dir", required=True, help="Directory for predictions and the summary.")
    parser.add_argument("--task", default=None, help="Name used for the output files. Defaults to the input file stem.")
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=32,
        help="Generation budget per question. The default matches the response length the policy was trained with.",
    )
    parser.add_argument("--batch_size", type=int, default=200, help="Questions per generate() call.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N questions (for smoke tests).")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--dtype", default="bfloat16")
    # Decoding. top_k=1 makes generation greedy, which leaves temperature and
    # top_p inert; the presence penalty still shapes the logits it picks from.
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--presence_penalty", type=float, default=1.0)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()

    from tqdm import tqdm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    task = args.task or Path(args.input_file).stem
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / f"{task}.jsonl"
    summary_path = output_dir / f"{task}.summary.json"

    print("configuration:")
    for name, value in vars(args).items():
        print(f"  {name}: {value}")
    print(f"  task: {task}")

    records = load_records(args.input_file)
    if args.limit is not None:
        records = records[: args.limit]
    if not records:
        raise SystemExit(f"{args.input_file} contains no records")
    # Fail before loading the model if the test set is malformed.
    for index, record in enumerate(records):
        if "question" not in record:
            raise SystemExit(f"{args.input_file}: record {index} has no 'question' field")
        gold_answers(record)

    # Only used to apply the chat template; vLLM tokenizes the rendered text itself.
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path or args.model_path, trust_remote_code=True
    )
    if getattr(tokenizer, "chat_template", None) is None:
        print(
            "WARNING: the tokenizer has no chat template, so questions are sent as raw text. "
            "Pass --tokenizer_path pointing at the instruct backbone if that is not what you want."
        )

    model = LLM(
        model=args.model_path,
        tokenizer=args.tokenizer_path or args.model_path,
        trust_remote_code=True,
        dtype=args.dtype,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    sampling_params = SamplingParams(
        n=1,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        presence_penalty=args.presence_penalty,
        max_tokens=args.max_tokens,
    )

    scores: List[float] = []
    with predictions_path.open("w", encoding="utf-8") as out:
        for start in tqdm(range(0, len(records), args.batch_size), desc=task):
            batch = records[start : start + args.batch_size]
            prompts = [render(tokenizer, build_prompt(record["question"])) for record in batch]
            outputs = model.generate(prompts, sampling_params, use_tqdm=False)

            for record, output in zip(batch, outputs):
                prediction = output.outputs[0].text.lstrip()
                accuracy = score(prediction, record)
                scores.append(accuracy)

                # Retrieved passages, when the test file carries them, are not
                # used by this prompt and would dominate the output file.
                record.pop("passages", None)
                record["output"] = prediction
                record["accuracy"] = accuracy
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()

    accuracy = sum(scores) / len(scores)
    summary = {
        "task": task,
        "model_path": args.model_path,
        "input_file": args.input_file,
        "num_examples": len(scores),
        "num_correct": int(sum(scores)),
        "accuracy": accuracy,
        "max_tokens": args.max_tokens,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"predictions: {predictions_path}")
    print(f"summary:     {summary_path}")
    print(f"{task}: accuracy {accuracy:.4f} ({int(sum(scores))}/{len(scores)})")


if __name__ == "__main__":
    main()
