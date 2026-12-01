"""QA loaders and row schema for training export + eval.

Graph-R1 bundles (preferred)::

  ``datasets/graph_r1/<name>/{train,dev,test,corpus}.json``
  via ``python -m src.data.prepare_graph_r1``

Parquet for verl (co-located)::

  ``python -m src.data.export_graph_r1_parquet --dataset <name>``

Classic official-style pools may still live under ``datasets/<name>/``; prepared
Graph-R1 rows are detected by schema (``golden_answers`` / ``evidence_joined``).
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, TypedDict

DatasetId = Literal[
    "hotpotqa",
    "2wikimultihopqa",
    "musique",
    "graphrag_medical",
    "nq",
    "popqa",
    "triviaqa",
    # Legacy tags still accepted when reading old JSON/parquet.
    "graph_r1_hotpotqa",
    "graph_r1_2wikimultihopqa",
    "graph_r1_musique",
    "graph_r1_nq",
    "graph_r1_popqa",
    "graph_r1_triviaqa",
]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DATASETS_DIR = _REPO_ROOT / "datasets"

# Flat legacy QA/corpus files (now under datasets/_legacy/).
_LEGACY_DATASET_FILES: dict[str, tuple[str, str]] = {
    "hotpotqa": ("hotpotqa.json", "hotpotqa_corpus.json"),
    "2wikimultihopqa": ("2wikimultihopqa.json", "2wikimultihopqa_corpus.json"),
    "musique": ("musique.json", "musique_corpus.json"),
    "graphrag_medical": ("graphrag_medical.json", "graphrag_medical_corpus.json"),
}

_STEM_TO_DATASET: dict[str, DatasetId] = {
    "hotpotqa": "hotpotqa",
    "2wikimultihopqa": "2wikimultihopqa",
    "musique": "musique",
    "graphrag_medical": "graphrag_medical",
    "nq": "nq",
    "popqa": "popqa",
    "triviaqa": "triviaqa",
    # Legacy prefixed stems → same short DatasetId for new rows; keep old ids too.
    "graph_r1_hotpotqa": "graph_r1_hotpotqa",
    "graph_r1_2wikimultihopqa": "graph_r1_2wikimultihopqa",
    "graph_r1_musique": "graph_r1_musique",
    "graph_r1_nq": "graph_r1_nq",
    "graph_r1_popqa": "graph_r1_popqa",
    "graph_r1_triviaqa": "graph_r1_triviaqa",
}

_GRAPH_R1_ONLY: frozenset[str] = frozenset({"nq", "popqa", "triviaqa"})
_GRAPH_R1_LEGACY: frozenset[str] = frozenset(
    {
        "graph_r1_hotpotqa",
        "graph_r1_2wikimultihopqa",
        "graph_r1_musique",
        "graph_r1_nq",
        "graph_r1_popqa",
        "graph_r1_triviaqa",
    }
)
_GRAPH_R1_DATASETS: frozenset[str] = _GRAPH_R1_ONLY | _GRAPH_R1_LEGACY


def _is_prepared_graph_r1_row(raw: Mapping[str, Any]) -> bool:
    """Prepared Graph-R1 JSON (vs classic Hotpot/MuSiQue official schema)."""
    if "evidence_joined" in raw:
        return True
    if "golden_answers" in raw:
        return True
    return False


class EvalQARow(TypedDict, total=False):
    """One evaluation question (for metrics / RAG runners)."""

    id: str
    question: str
    ground_truth: str | list[str]
    evidence: list[str]


def resolve_data_path(path: str | Path) -> Path:
    """Resolve absolute path, or path relative to the repo root."""
    p = Path(path)
    if p.is_absolute():
        return p.resolve()
    return (_REPO_ROOT / p).resolve()


def infer_dataset_from_path(path: str | Path) -> DatasetId | None:
    """Guess ``DatasetId`` from stem or parent dir (e.g. ``…/musique/test.parquet``)."""
    p = Path(path)
    stem = p.stem.lower()
    if stem in _STEM_TO_DATASET:
        return _STEM_TO_DATASET[stem]
    for ds in _STEM_TO_DATASET:
        if stem in (f"{ds}_train", f"{ds}_test", f"{ds}_val", f"{ds}_dev"):
            return _STEM_TO_DATASET[ds]
    parent = p.parent.name.lower()
    if parent in _STEM_TO_DATASET:
        return _STEM_TO_DATASET[parent]
    # Strip legacy graph_r1_ prefix from parent / stem.
    for name in (parent, stem):
        if name.startswith("graph_r1_") and name[len("graph_r1_") :] in _STEM_TO_DATASET:
            return _STEM_TO_DATASET[name[len("graph_r1_") :]]
    return None


def _require_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def read_json_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Expected top-level JSON array in {path}")
    out: list[dict[str, Any]] = []
    for i, item in enumerate(data):
        if not isinstance(item, Mapping):
            raise ValueError(f"Record {i} in {path} must be an object, got {type(item).__name__}")
        out.append(dict(item))
    return out


def load_corpus_docs(corpus_path: str | Path) -> list[str]:
    """Load ``*_corpus.json`` into document strings: ``title + "\\n" + text`` per row when title is set."""
    path = Path(corpus_path)
    raw = read_json_records(path)
    docs: list[str] = []
    for i, item in enumerate(raw):
        t = item.get("text")
        if not isinstance(t, str) or not t.strip():
            raise ValueError(f"{path}: corpus entry {i} needs non-empty string field 'text'")
        text_body = t.strip()
        title_raw = item.get("title", "")
        if isinstance(title_raw, str):
            title_str = title_raw.strip()
        elif title_raw is None:
            title_str = ""
        else:
            title_str = str(title_raw).strip()
        if title_str:
            docs.append(title_str + "\n" + text_body)
        else:
            docs.append(text_body)
    return docs


def _title_to_sentences_from_context(sample: Mapping[str, Any]) -> dict[str, list[str]]:
    """Hotpot / 2Wiki ``context``: list of [title, [sentences]]."""
    ctx = sample.get("context", [])
    if not isinstance(ctx, list):
        raise ValueError("context must be a list")
    title_to_sents: dict[str, list[str]] = {}
    for idx, block in enumerate(ctx):
        if not isinstance(block, (list, tuple)) or len(block) != 2:
            raise ValueError(f"context[{idx}] must be [title, [sentences]]")
        title, sentences = block
        title = _require_str(title, f"context[{idx}].title")
        if not isinstance(sentences, list):
            raise ValueError(f"context[{idx}].sentences must be a list")
        sents: list[str] = []
        for j, s in enumerate(sentences):
            if not isinstance(s, str):
                raise ValueError(f"context[{idx}] sentence {j} must be a string")
            sents.append(s.strip())
        title_to_sents[title] = sents
    return title_to_sents


def _evidence_hotpot_style(sample: Mapping[str, Any]) -> list[str]:
    """Gold evidence sentences from ``supporting_facts`` + ``context``."""
    title_to_sents = _title_to_sentences_from_context(sample)
    facts = sample.get("supporting_facts", [])
    if not isinstance(facts, list):
        raise ValueError("supporting_facts must be a list")
    out: list[str] = []
    for fi, fact in enumerate(facts):
        if not isinstance(fact, (list, tuple)) or len(fact) != 2:
            raise ValueError(f"supporting_facts[{fi}] must be [title, sentence_idx]")
        title, sidx = fact
        title = _require_str(title, f"supporting_facts[{fi}].title")
        if isinstance(sidx, bool) or not isinstance(sidx, int):
            raise ValueError(f"supporting_facts[{fi}].sentence_idx must be int")
        sents = title_to_sents.get(title)
        if sents is None or sidx < 0 or sidx >= len(sents):
            raise ValueError(
                f"supporting_facts[{fi}] references unknown or out-of-range sentence: "
                f"title={title!r} idx={sidx}"
            )
        out.append(sents[sidx])
    return out


def _eval_row_hotpot_style(sample: Mapping[str, Any]) -> EvalQARow:
    q = _require_str(sample.get("question"), "question")
    a = _require_str(sample.get("answer"), "answer")
    ev = _evidence_hotpot_style(sample)
    oid = sample.get("_id")
    if oid is None:
        oid = sample.get("id")
    sid = str(oid).strip() if oid is not None else ""
    row: EvalQARow = {"question": q, "ground_truth": a, "evidence": ev}
    if sid:
        row["id"] = sid
    return row


def _eval_row_musique(sample: Mapping[str, Any]) -> EvalQARow:
    q = _require_str(sample.get("question"), "question")
    a = _require_str(sample.get("answer"), "answer")
    paras = sample.get("paragraphs", [])
    if not isinstance(paras, list):
        raise ValueError("paragraphs must be a list")
    ev: list[str] = []
    for pi, p in enumerate(paras):
        if not isinstance(p, Mapping):
            raise ValueError(f"paragraphs[{pi}] must be an object")
        if p.get("is_supporting") is True:
            ev.append(_require_str(p.get("paragraph_text"), f"paragraphs[{pi}].paragraph_text"))
    oid = sample.get("id")
    sid = str(oid).strip() if oid is not None else ""
    row: EvalQARow = {"question": q, "ground_truth": a, "evidence": ev}
    if sid:
        row["id"] = sid
    return row


def _eval_row_graphrag_medical(sample: Mapping[str, Any]) -> EvalQARow:
    q = _require_str(sample.get("question"), "question")
    a = _require_str(sample.get("gold_answer"), "gold_answer")
    gold_docs = sample.get("gold_docs", [])
    if not isinstance(gold_docs, list):
        raise ValueError("gold_docs must be a list")
    ev = [_require_str(x, f"gold_docs[{i}]") for i, x in enumerate(gold_docs)]
    oid = sample.get("id")
    sid = str(oid).strip() if oid is not None else ""
    row: EvalQARow = {"question": q, "ground_truth": a, "evidence": ev}
    if sid:
        row["id"] = sid
    return row


def _normalize_answer_list(raw: Any, *, field: str) -> list[str]:
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError(f"{field} must be non-empty")
        return [text]
    if isinstance(raw, list):
        out: list[str] = []
        for i, item in enumerate(raw):
            s = _require_str(item, f"{field}[{i}]")
            if s not in out:
                out.append(s)
        if not out:
            raise ValueError(f"{field} must be non-empty")
        return out
    raise ValueError(f"{field} must be a string or list of strings")


def _eval_row_graph_r1(sample: Mapping[str, Any]) -> EvalQARow:
    """Graph-R1 converted bundles: ``golden_answers`` list + optional ``evidence``."""
    q = _require_str(sample.get("question"), "question")
    if "golden_answers" in sample:
        answers = _normalize_answer_list(sample.get("golden_answers"), field="golden_answers")
    else:
        answers = _normalize_answer_list(sample.get("answer"), field="answer")
    evidence_raw = sample.get("evidence", [])
    if evidence_raw is None:
        evidence_raw = []
    if not isinstance(evidence_raw, list):
        raise ValueError("evidence must be a list")
    ev = [_require_str(x, f"evidence[{i}]") for i, x in enumerate(evidence_raw)]
    oid = sample.get("id")
    sid = str(oid).strip() if oid is not None else ""
    ground_truth: str | list[str] = answers[0] if len(answers) == 1 else answers
    row: EvalQARow = {"question": q, "ground_truth": ground_truth, "evidence": ev}
    if sid:
        row["id"] = sid
    return row


def _dataset_from_raw(raw: Mapping[str, Any], dataset: DatasetId | None) -> DatasetId:
    if dataset is not None:
        return dataset
    tag = raw.get("dataset")
    if isinstance(tag, str) and tag in _STEM_TO_DATASET:
        return _STEM_TO_DATASET[tag]
    raise ValueError("raw row missing 'dataset' tag and no dataset argument provided")


def _raw_to_eval_row(raw: Mapping[str, Any], dataset: DatasetId | None = None) -> EvalQARow:
    ds = _dataset_from_raw(raw, dataset)
    # Prepared Graph-R1 short names collide with classic hotpotqa/musique/2wiki;
    # prefer schema when present so export/eval work under datasets/graph_r1/.
    if ds in _GRAPH_R1_DATASETS or _is_prepared_graph_r1_row(raw):
        return _eval_row_graph_r1(raw)
    if ds in ("hotpotqa", "2wikimultihopqa"):
        return _eval_row_hotpot_style(raw)
    if ds == "musique":
        return _eval_row_musique(raw)
    if ds == "graphrag_medical":
        return _eval_row_graphrag_medical(raw)
    raise ValueError(f"Unknown dataset: {ds!r}")


def eval_row_from_raw(raw: Mapping[str, Any], dataset: DatasetId | None = None) -> EvalQARow:
    """Public alias used by RL export and mixture rows."""
    return _raw_to_eval_row(raw, dataset)


def _resolve_qa_path(dataset: DatasetId, root: Path, *, split: str = "test") -> Path:
    short = dataset[len("graph_r1_") :] if str(dataset).startswith("graph_r1_") else dataset
    candidates = (
        root / "graph_r1" / short / f"{split}.json",
        root / "graph_r1" / f"graph_r1_{short}" / f"{split}.json",
        root / dataset / f"{split}.json",
        root / short / f"{split}.json",
    )
    for bundle_qa in candidates:
        if bundle_qa.is_file():
            return bundle_qa
    if short not in _LEGACY_DATASET_FILES and dataset not in _LEGACY_DATASET_FILES:
        raise FileNotFoundError(
            f"Missing QA split for {dataset!r}. Tried: "
            + ", ".join(str(c) for c in candidates)
        )
    key = short if short in _LEGACY_DATASET_FILES else str(dataset)
    qa_name, _ = _LEGACY_DATASET_FILES[key]
    for base in (root / "_legacy", root):
        path = base / qa_name
        if path.is_file():
            return path
    return root / "_legacy" / qa_name


def resolve_mixture_dir(output_dir: str | Path | None = None) -> Path:
    """Resolve mixture bundle directory (paths relative to repo root)."""
    if output_dir is None or (isinstance(output_dir, str) and not str(output_dir).strip()):
        return (_REPO_ROOT / "datasets" / "mixtures").resolve()
    path = Path(output_dir)
    if path.is_absolute():
        return path.resolve()
    return (_REPO_ROOT / path).resolve()


def mixture_bundle_dir(root: Path, mixture_name: str) -> Path:
    """Backward compat: ``mixture_name`` is a repo-root-relative dir (e.g. ``datasets/mixtures``)."""
    _ = root
    return resolve_mixture_dir(mixture_name)


def _resolve_corpus_path(
    dataset: DatasetId,
    root: Path,
    *,
    mixture_dir: Path | None = None,
) -> Path:
    if mixture_dir is not None:
        mix_corpus = mixture_dir / "corpus.json"
        if mix_corpus.is_file():
            return mix_corpus
        raise FileNotFoundError(f"Mixture corpus not found: {mix_corpus}")
    short = dataset[len("graph_r1_") :] if str(dataset).startswith("graph_r1_") else dataset
    candidates = (
        root / "graph_r1" / short / "corpus.json",
        root / "graph_r1" / f"graph_r1_{short}" / "corpus.json",
        root / dataset / "corpus.json",
        root / short / "corpus.json",
    )
    for bundle_corpus in candidates:
        if bundle_corpus.is_file():
            return bundle_corpus
    if short not in _LEGACY_DATASET_FILES and dataset not in _LEGACY_DATASET_FILES:
        raise FileNotFoundError(
            f"Missing corpus for {dataset!r}. Tried: "
            + ", ".join(str(c) for c in candidates)
        )
    key = short if short in _LEGACY_DATASET_FILES else str(dataset)
    _, corpus_name = _LEGACY_DATASET_FILES[key]
    for base in (root / "_legacy", root):
        path = base / corpus_name
        if path.is_file():
            return path
    return root / "_legacy" / corpus_name


def _resolve_mixture_test_path(mixture_dir: Path, dataset: DatasetId) -> Path:
    path = mixture_dir / dataset / "test.json"
    if path.is_file():
        return path
    raise FileNotFoundError(f"Mixture test split not found: {path}")


def load_dataset(
    dataset: DatasetId,
    *,
    datasets_dir: Path | None = None,
    max_samples: int | None = None,
    shuffle_seed: int | None = None,
    eval_split: str = "test",
) -> tuple[list[str], list[EvalQARow]]:
    """Load QA JSON + corpus JSON for ``dataset`` from ``datasets_dir`` (default: repo ``datasets/``).

    Eval QA: ``datasets/<dataset>/test.json`` when present. Corpus: bundle ``corpus.json``
    when present, else legacy ``*_corpus.json``.

    When ``shuffle_seed`` is set, the QA list is shuffled **before** ``max_samples`` truncation.

    Returns:
        ``(corpus, rows)`` — ``corpus`` is a list of document strings; ``rows`` are eval samples.
    """
    root = Path(datasets_dir) if datasets_dir is not None else _DEFAULT_DATASETS_DIR
    qa_path = _resolve_qa_path(dataset, root, split=eval_split)
    corpus_path = _resolve_corpus_path(dataset, root)
    if not qa_path.is_file():
        raise FileNotFoundError(f"QA file not found: {qa_path}")
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    corpus = load_corpus_docs(corpus_path)
    raw_rows = read_json_records(qa_path)
    if shuffle_seed is not None:
        raw_rows = list(raw_rows)
        random.Random(int(shuffle_seed)).shuffle(raw_rows)
    if max_samples is not None:
        raw_rows = raw_rows[: max(0, max_samples)]
    rows = [_raw_to_eval_row(r, dataset) for r in raw_rows]
    return corpus, rows


def load_eval(
    corpus_path: str | Path,
    testset_path: str | Path,
    *,
    max_samples: int | None = None,
    shuffle_seed: int | None = None,
    dataset: DatasetId | None = None,
    prefix_id_with_dataset: bool = True,
) -> tuple[list[str], list[EvalQARow]]:
    """Load corpus JSON + testset JSON by explicit paths (eval entry point).

    ``dataset`` is only used to pick the row parser when rows lack a ``dataset``
    field; otherwise it is inferred from the testset path or each row's tag.
    """
    corpus_file = resolve_data_path(corpus_path)
    qa_file = resolve_data_path(testset_path)
    if not corpus_file.is_file():
        raise FileNotFoundError(f"Corpus file not found: {corpus_file}")
    if not qa_file.is_file():
        raise FileNotFoundError(f"Testset file not found: {qa_file}")

    inferred = dataset or infer_dataset_from_path(qa_file)
    corpus = load_corpus_docs(corpus_file)
    raw_rows = read_json_records(qa_file)
    if shuffle_seed is not None:
        raw_rows = list(raw_rows)
        random.Random(int(shuffle_seed)).shuffle(raw_rows)
    if max_samples is not None:
        raw_rows = raw_rows[: max(0, max_samples)]

    rows: list[EvalQARow] = []
    for r in raw_rows:
        row = _raw_to_eval_row(r, inferred)
        if prefix_id_with_dataset:
            ds_tag = r.get("dataset") or inferred
            base_id = row.get("id") or ""
            if base_id and ds_tag:
                row["id"] = f"{ds_tag}:{base_id}"
        rows.append(row)
    return corpus, rows


def load_testset_rows(
    testset_path: str | Path,
    *,
    max_samples: int | None = None,
    shuffle_seed: int | None = None,
    dataset: DatasetId | None = None,
    prefix_id_with_dataset: bool = True,
) -> list[EvalQARow]:
    """Load QA rows from ``test.parquet`` (preferred) or legacy JSON."""
    qa_file = resolve_data_path(testset_path)
    if not qa_file.is_file():
        raise FileNotFoundError(f"Testset file not found: {qa_file}")

    if qa_file.suffix.lower() == ".parquet":
        rows = _load_eval_rows_from_parquet(qa_file)
        if shuffle_seed is not None:
            rows = list(rows)
            random.Random(int(shuffle_seed)).shuffle(rows)
        if max_samples is not None:
            rows = rows[: max(0, max_samples)]
        return rows

    inferred = dataset or infer_dataset_from_path(qa_file)
    raw_rows = read_json_records(qa_file)
    if shuffle_seed is not None:
        raw_rows = list(raw_rows)
        random.Random(int(shuffle_seed)).shuffle(raw_rows)
    if max_samples is not None:
        raw_rows = raw_rows[: max(0, max_samples)]
    rows_json: list[EvalQARow] = []
    for r in raw_rows:
        row = _raw_to_eval_row(r, inferred)
        if prefix_id_with_dataset:
            ds_tag = r.get("dataset") or inferred
            base_id = row.get("id") or ""
            if base_id and ds_tag:
                row["id"] = f"{ds_tag}:{base_id}"
        rows_json.append(row)
    return rows_json


def _as_answer_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        s = value.strip()
        return [s] if s else []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            s = str(item).strip()
            if s:
                out.append(s)
        return out
    try:
        return _as_answer_list(list(value))
    except TypeError:
        s = str(value).strip()
        return [s] if s else []


def _load_eval_rows_from_parquet(path: Path) -> list[EvalQARow]:
    """Read verl RL parquet (``extra_info`` + ``reward_model``) as eval rows."""
    import pandas as pd

    df = pd.read_parquet(path)
    rows: list[EvalQARow] = []
    for i in range(len(df)):
        row = df.iloc[i]
        extra = row.get("extra_info")
        if not isinstance(extra, dict):
            extra = dict(extra) if extra is not None else {}
        question = str(extra.get("question") or "").strip()
        if not question:
            prompt = row.get("prompt")
            if hasattr(prompt, "tolist"):
                prompt = prompt.tolist()
            if isinstance(prompt, (list, tuple)) and prompt:
                first = prompt[0]
                if isinstance(first, dict):
                    question = str(first.get("content") or "").strip()
        if not question:
            raise ValueError(f"{path}: row {i} missing question")

        reward = row.get("reward_model")
        if not isinstance(reward, dict):
            reward = dict(reward) if reward is not None else {}
        gold_list = _as_answer_list(reward.get("ground_truth"))
        if not gold_list:
            gold_list = _as_answer_list(extra.get("golden_answers") or extra.get("answer"))
        if not gold_list:
            raise ValueError(f"{path}: row {i} missing ground_truth")
        ground_truth: str | list[str] = gold_list[0] if len(gold_list) == 1 else gold_list

        evidence = _as_answer_list(extra.get("evidence"))

        qid = str(extra.get("question_id") or extra.get("id") or f"row_{i}").strip()
        ev_row: EvalQARow = {
            "id": qid,
            "question": question,
            "ground_truth": ground_truth,
            "evidence": evidence,
        }
        rows.append(ev_row)
    return rows


def load_mixture_eval(
    mixture_dir: str | Path | None,
    dataset: DatasetId,
    *,
    datasets_dir: Path | None = None,
    max_samples: int | None = None,
    shuffle_seed: int | None = None,
) -> tuple[list[str], list[EvalQARow]]:
    """Load shared mixture corpus + one benchmark's ``test.json``.

    Prefer :func:`load_eval` with explicit paths for new call sites.
    """
    _ = datasets_dir
    bundle = resolve_mixture_dir(mixture_dir)
    return load_eval(
        bundle / "corpus.json",
        bundle / dataset / "test.json",
        max_samples=max_samples,
        shuffle_seed=shuffle_seed,
        dataset=dataset,
    )
