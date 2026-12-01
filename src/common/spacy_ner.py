"""spaCy NER for passages and questions (optional disk cache; GPU-safe multi-thread use)."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional, TypeVar

import spacy

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


def _print_transformer_backbone_device(nlp: Any) -> None:
    try:
        import torch.nn as nn
    except ImportError:
        print("[SpacyNER] torch not installed; skip backbone device check", flush=True)
        return
    if "transformer" not in nlp.pipe_names:
        print("[SpacyNER] no `transformer` pipe; skip backbone device check", flush=True)
        return
    try:
        pipe = nlp.get_pipe("transformer")
        thinc_model = getattr(pipe, "model", None)
        hf = getattr(thinc_model, "transformer", None) if thinc_model is not None else None
        target = hf if isinstance(hf, nn.Module) else thinc_model
        if target is not None and isinstance(target, nn.Module):
            for p in target.parameters():
                print(f"[SpacyNER] transformer backbone first-param device: {p.device}", flush=True)
                return
        print("[SpacyNER] transformer backbone device: unknown (no parameters)", flush=True)
    except Exception as e:
        print(f"[SpacyNER] transformer backbone device check failed: {e}", flush=True)


class SpacyNER:
    """One spaCy model per instance.

    When ``use_gpu=True``, the model is loaded and used only on a dedicated background thread so
    other threads (e.g. pipeline ``run_batch``) can call ``batch_ner`` / ``question_ner`` safely.
    """

    def __init__(
        self,
        spacy_model: str,
        passage_ner_cache_path: Optional[str] = None,
        *,
        use_gpu: bool = True,
        gpu_id: int = 0,
    ):
        self._spacy_model_name = spacy_model
        self._use_gpu = use_gpu
        self._gpu_id = gpu_id
        self.passage_ner_cache_path = passage_ner_cache_path
        self._passage_ner_cache: dict[str, dict[str, Any]] = {}
        self._ner_timing = {
            "batch_ner_calls": 0,
            "passages_total": 0,
            "passages_miss": 0,
            "disk_save_count": 0,
            "disk_save_total_s": 0.0,
            "ner_compute_total_s": 0.0,
        }
        self._lock = threading.Lock()
        self._gpu_executor: ThreadPoolExecutor | None = None
        self.spacy_model: Any = None

        if self._use_gpu:
            self._gpu_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="spacy-gpu",
            )
        else:
            self._load_model()
        self._load_disk_cache()

    def _load_model(self) -> None:
        if self.spacy_model is not None:
            return
        print(
            f"[SpacyNER] loading {self._spacy_model_name!r} use_gpu={self._use_gpu} gpu_id={self._gpu_id}",
            flush=True,
        )
        if self._use_gpu:
            try:
                spacy.require_gpu(self._gpu_id)
            except Exception as e:
                raise RuntimeError(
                    "SpacyNER: use_gpu=True but spacy.require_gpu failed. "
                    "Install CuPy for your CUDA version (e.g. pip install cupy-cuda12x), "
                    "set spacy_use_gpu=False for CPU-only, or fix CUDA_VISIBLE_DEVICES / gpu id. "
                    f"Original error: {e}"
                ) from e
            print(f"[SpacyNER] spacy.require_gpu({self._gpu_id}) OK", flush=True)
            try:
                import cupy

                print(f"[SpacyNER] cupy {cupy.__version__}", flush=True)
            except ImportError:
                print("[SpacyNER] warning: cupy not importable after require_gpu", flush=True)
        self.spacy_model = spacy.load(self._spacy_model_name)
        _print_transformer_backbone_device(self.spacy_model)

    def _run_on_gpu_thread(self, work: Callable[[], _T]) -> _T:
        if self._gpu_executor is None:
            raise RuntimeError("SpacyNER GPU executor not initialized")
        return self._gpu_executor.submit(work).result()

    def shutdown(self) -> None:
        if self._gpu_executor is not None:
            self._gpu_executor.shutdown(wait=True)
            self._gpu_executor = None
        self.spacy_model = None
        if self._use_gpu:
            try:
                import cupy

                cupy.get_default_memory_pool().free_all_blocks()
                cupy.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass

    def _load_disk_cache(self) -> None:
        if not self.passage_ner_cache_path or not os.path.isfile(self.passage_ner_cache_path):
            return
        try:
            with open(self.passage_ner_cache_path, encoding="utf-8") as f:
                data = json.load(f)
            by_hash = data.get("by_hash")
            if isinstance(by_hash, dict):
                self._passage_ner_cache = by_hash
                logger.info(
                    "Loaded %d passage NER entries from %s",
                    len(self._passage_ner_cache),
                    self.passage_ner_cache_path,
                )
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Could not load passage NER cache %s: %s", self.passage_ner_cache_path, e)

    def get_timing_stats(self) -> dict[str, float | int]:
        stats = dict(self._ner_timing)
        passages_total = int(stats["passages_total"])
        stats["passages_miss_rate"] = (
            float(stats["passages_miss"]) / passages_total if passages_total else 0.0
        )
        return stats

    def reset_timing_stats(self) -> None:
        self._ner_timing = {
            "batch_ner_calls": 0,
            "passages_total": 0,
            "passages_miss": 0,
            "disk_save_count": 0,
            "disk_save_total_s": 0.0,
            "ner_compute_total_s": 0.0,
        }

    def _save_disk_cache_if_configured(self) -> None:
        if not self.passage_ner_cache_path:
            return
        parent = os.path.dirname(self.passage_ner_cache_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        # Unique tmp avoids ENOENT when another process/thread replaces the same *.tmp.
        tmp_path = (
            f"{self.passage_ner_cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        t0 = time.perf_counter()
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump({"by_hash": self._passage_ner_cache}, f, ensure_ascii=False)
            os.replace(tmp_path, self.passage_ner_cache_path)
            self._ner_timing["disk_save_count"] += 1
            self._ner_timing["disk_save_total_s"] += time.perf_counter() - t0
        except OSError as e:
            logger.warning("Could not save passage NER cache %s: %s", self.passage_ner_cache_path, e)
            if os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    @staticmethod
    def _merge_one_passage_into_aggregate(
        passage_hash_id: str,
        entities: list,
        sentence_to_entities_map: dict,
        passage_hash_id_to_entities: dict,
        sentence_to_entities: defaultdict,
    ) -> None:
        passage_hash_id_to_entities[passage_hash_id] = list(entities)
        for sent, ents in sentence_to_entities_map.items():
            if not isinstance(ents, list):
                continue
            for e in ents:
                if e not in sentence_to_entities[sent]:
                    sentence_to_entities[sent].append(e)

    def _store_passage_in_memory_cache(
        self,
        passage_hash_id: str,
        single_passage_hash_id_to_entities: dict,
        single_sentence_to_entities: defaultdict,
    ) -> None:
        entities = single_passage_hash_id_to_entities.get(passage_hash_id, [])
        sent_map = {s: list(ents) for s, ents in single_sentence_to_entities.items()}
        self._passage_ner_cache[passage_hash_id] = {
            "entities": list(entities),
            "sentence_to_entities": sent_map,
        }

    def batch_ner(self, hash_id_to_passage: dict[str, str], pipe_batch_size: int):
        entities, sentences, _ = self.batch_ner_with_sentences(hash_id_to_passage, pipe_batch_size)
        return entities, sentences

    def batch_ner_with_sentences(
        self, hash_id_to_passage: dict[str, str], pipe_batch_size: int
    ) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, dict[str, list[str]]]]:
        """Keep sentence ownership on both cache hits and freshly parsed passages."""
        if self._use_gpu:
            return self._run_on_gpu_thread(
                lambda: self._batch_ner_under_lock(hash_id_to_passage, pipe_batch_size)
            )
        return self._batch_ner_under_lock(hash_id_to_passage, pipe_batch_size)

    def _batch_ner_under_lock(self, hash_id_to_passage: dict[str, str], pipe_batch_size: int):
        with self._lock:
            self._load_model()
            return self._batch_ner_locked(hash_id_to_passage, pipe_batch_size)

    def _batch_ner_locked(self, hash_id_to_passage: dict[str, str], pipe_batch_size: int):
        passage_keys = list(hash_id_to_passage.keys())
        passage_hash_id_to_entities: dict = {}
        sentence_to_entities: defaultdict = defaultdict(list)
        self._ner_timing["batch_ner_calls"] += 1
        self._ner_timing["passages_total"] += len(passage_keys)

        misses: list[str] = []
        for passage_hash_id in passage_keys:
            block = self._passage_ner_cache.get(passage_hash_id)
            if isinstance(block, dict) and "entities" in block and "sentence_to_entities" in block:
                self._merge_one_passage_into_aggregate(
                    passage_hash_id,
                    block["entities"],
                    block["sentence_to_entities"],
                    passage_hash_id_to_entities,
                    sentence_to_entities,
                )
            else:
                misses.append(passage_hash_id)

        self._ner_timing["passages_miss"] += len(misses)

        if misses:
            miss_dict = {k: hash_id_to_passage[k] for k in misses}
            passage_list = list(miss_dict.values())
            n = len(passage_list)
            batch_size = max(1, min(int(pipe_batch_size), n))
            t0 = time.perf_counter()
            docs_iter = self.spacy_model.pipe(passage_list, batch_size=batch_size)
            miss_keys = list(miss_dict.keys())
            cache_dirty = False
            for idx, doc in enumerate(docs_iter):
                passage_hash_id = miss_keys[idx]
                single_passage_hash_id_to_entities, single_sentence_to_entities = (
                    self.extract_entities_sentences(doc, passage_hash_id)
                )
                self._store_passage_in_memory_cache(
                    passage_hash_id, single_passage_hash_id_to_entities, single_sentence_to_entities
                )
                cache_dirty = True
                passage_hash_id_to_entities.update(single_passage_hash_id_to_entities)
                for sent, ents in single_sentence_to_entities.items():
                    for e in ents:
                        if e not in sentence_to_entities[sent]:
                            sentence_to_entities[sent].append(e)
            self._ner_timing["ner_compute_total_s"] += time.perf_counter() - t0
            if cache_dirty and self.passage_ner_cache_path:
                self._save_disk_cache_if_configured()

        passage_sentence_to_entities = {
            h: {s: list(ents) for s, ents in self._passage_ner_cache[h]["sentence_to_entities"].items()}
            for h in passage_keys
        }
        return passage_hash_id_to_entities, dict(sentence_to_entities), passage_sentence_to_entities

    def extract_entities_sentences(self, doc, passage_hash_id: str):
        sentence_to_entities = defaultdict(list)
        unique_entities = set()
        passage_hash_id_to_entities = {}
        for ent in doc.ents:
            if ent.label_ in ("ORDINAL", "CARDINAL"):
                continue
            sent_text = ent.sent.text
            ent_text = ent.text
            # Remove entities that contain line breaks
            if "\n" in ent_text or "\r" in ent_text:
                continue
            if ent_text not in sentence_to_entities[sent_text]:
                sentence_to_entities[sent_text].append(ent_text)
            unique_entities.add(ent_text)
        passage_hash_id_to_entities[passage_hash_id] = list(unique_entities)
        return passage_hash_id_to_entities, sentence_to_entities

    def question_ner(self, question: str):
        if self._use_gpu:
            return self._run_on_gpu_thread(lambda: self._question_ner_under_lock(question))
        return self._question_ner_under_lock(question)

    def questions_ner(self, questions: list[str], pipe_batch_size: int) -> dict[str, set[str]]:
        """Batch NER for distinct questions (preserves ``question_ner`` entity normalization)."""
        if self._use_gpu:
            return self._run_on_gpu_thread(
                lambda: self._questions_ner_under_lock(questions, pipe_batch_size)
            )
        return self._questions_ner_under_lock(questions, pipe_batch_size)

    def _question_ner_under_lock(self, question: str):
        with self._lock:
            self._load_model()
            return self._extract_question_entities(self.spacy_model(question))

    def _questions_ner_under_lock(self, questions: list[str], pipe_batch_size: int) -> dict[str, set[str]]:
        with self._lock:
            self._load_model()
            return self._questions_ner_locked(questions, pipe_batch_size)

    @staticmethod
    def _extract_question_entities(doc) -> set[str]:
        question_entities: set[str] = set()
        for ent in doc.ents:
            if ent.label_ in ("ORDINAL", "CARDINAL"):
                continue
            question_entities.add(ent.text.lower())
        return question_entities

    def _questions_ner_locked(self, questions: list[str], pipe_batch_size: int) -> dict[str, set[str]]:
        unique_questions: list[str] = []
        seen: set[str] = set()
        for question in questions:
            key = str(question).strip()
            if not key or key in seen:
                continue
            seen.add(key)
            unique_questions.append(key)
        if not unique_questions:
            return {}

        batch_size = max(1, min(int(pipe_batch_size), len(unique_questions)))
        docs = list(self.spacy_model.pipe(unique_questions, batch_size=batch_size))
        if len(docs) != len(unique_questions):
            raise RuntimeError(
                f"spacy pipe length mismatch: {len(docs)} docs vs {len(unique_questions)} questions"
            )
        return {
            question: self._extract_question_entities(doc)
            for question, doc in zip(unique_questions, docs)
        }
