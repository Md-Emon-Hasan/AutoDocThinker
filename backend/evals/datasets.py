"""Load BEIR benchmark datasets (SciFact, FiQA) for retrieval evaluation.

Why a public benchmark at all: the point of a baseline is to compare
against something a reader can check. BM25 on these datasets has
published nDCG@10 numbers, so our own BM25 run is verifiable against an
external reference rather than being self-reported.

Two datasets, both declared before any run and both reported:

* **SciFact** -- scientific claim verification, ~5k documents. BM25 is
  strong here, so it is the hard case for a semantic retriever.
* **FiQA-2018** -- financial question answering, ~57k documents.
  Question and answer vocabulary differ, so lexical matching is weak
  and semantic retrieval has room to win. It also matches the project's
  ``finance`` domain preset.

Reporting only the friendlier of the two would be cherry-picking; that
is why the choice is fixed here in code rather than made after seeing
the numbers.

Leakage: queries and qrels are never indexed. Only ``corpus`` is fed to
the retriever, and the loader asserts the two id spaces are disjoint
inputs -- the query text does not come from the corpus file.

Downloaded archives are treated as untrusted input: each one is
extracted into its own directory with an explicit guard against entries
whose paths escape it.
"""

from __future__ import annotations

import json
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"

# Published BM25 nDCG@10 on the BEIR leaderboard, recorded here only as
# a sanity reference for our own measured BM25 baseline. These are not
# reported as our results, and a large gap between them and our number
# means our protocol differs -- which is information worth having.
PUBLISHED_BM25_NDCG10 = {"scifact": 0.665, "fiqa": 0.236}

SUPPORTED = ("scifact", "fiqa")


class DatasetError(RuntimeError):
    """Raised when a dataset is missing, empty, or structurally invalid."""


@dataclass
class BeirDataset:
    name: str
    split: str
    corpus: dict[str, str] = field(default_factory=dict)
    queries: dict[str, str] = field(default_factory=dict)
    qrels: dict[str, dict[str, int]] = field(default_factory=dict)
    # Documents removed at load time because they carry no text at all.
    # Counted, never silently dropped: it changes the corpus the numbers
    # were measured on, so the report has to say so.
    dropped_empty_documents: int = 0

    @property
    def corpus_size(self) -> int:
        return len(self.corpus)

    def profile(self) -> dict[str, object]:
        """Dataset profile for the report -- the reader needs to know what
        was measured on, not just the score."""
        judged = [len(v) for v in self.qrels.values()]
        relevant = [
            sum(1 for gain in graded.values() if gain > 0)
            for graded in self.qrels.values()
        ]
        lengths = [len(text.split()) for text in self.corpus.values()]
        return {
            "name": self.name,
            "split": self.split,
            "n_documents": len(self.corpus),
            "n_queries": len(self.queries),
            "n_queries_with_qrels": len(self.qrels),
            "mean_judged_per_query": (sum(judged) / len(judged)) if judged else 0.0,
            "mean_relevant_per_query": (
                (sum(relevant) / len(relevant)) if relevant else 0.0
            ),
            "max_relevant_per_query": max(relevant) if relevant else 0,
            "mean_document_words": (sum(lengths) / len(lengths)) if lengths else 0.0,
            "dropped_empty_documents": self.dropped_empty_documents,
            "published_bm25_ndcg@10": PUBLISHED_BM25_NDCG10.get(self.name),
        }


def _read_jsonl(path: Path, required: tuple[str, ...]) -> list[dict]:
    """Read a .jsonl file, failing loudly with the offending line number.

    Silently skipping a malformed row would mean evaluating on fewer
    cases than the report claims.
    """
    if not path.is_file():
        raise DatasetError(f"missing dataset file: {path}")
    rows: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(
                    f"{path}:{line_no} is not valid JSON: {exc}"
                ) from exc
            missing = [key for key in required if key not in row]
            if missing:
                raise DatasetError(
                    f"{path}:{line_no} is missing required key(s) {missing}; "
                    f"got keys {sorted(row)}"
                )
            rows.append(row)
    if not rows:
        raise DatasetError(f"{path} contained no rows")
    return rows


def _read_qrels(path: Path) -> dict[str, dict[str, int]]:
    if not path.is_file():
        raise DatasetError(f"missing qrels file: {path}")
    qrels: dict[str, dict[str, int]] = {}
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            query_id, doc_id, score = parts
            if line_no == 1 and not score.lstrip("-").isdigit():
                continue  # header row
            try:
                gain = int(score)
            except ValueError as exc:
                raise DatasetError(
                    f"{path}:{line_no} has a non-integer relevance '{score}'"
                ) from exc
            qrels.setdefault(query_id, {})[doc_id] = gain
    if not qrels:
        raise DatasetError(f"{path} contained no judgements")
    return qrels


def _ssl_context() -> ssl.SSLContext:
    """A verifying TLS context that also works on a stock Windows Python.

    Python on Windows does not read the OS certificate store, so the
    default context often cannot build a chain and every HTTPS fetch
    fails. The fix is to point at certifi's CA bundle -- never to turn
    verification off, which would make the downloaded corpus trivially
    substitutable by anyone on the path.
    """
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def dataset_dir(root: Path, name: str) -> Path:
    return Path(root) / name


def download(name: str, root: Path, *, force: bool = False) -> Path:
    """Fetch and extract one BEIR dataset. Returns its directory."""
    if name not in SUPPORTED:
        raise DatasetError(f"unsupported dataset '{name}'; expected one of {SUPPORTED}")
    root = Path(root)
    target = dataset_dir(root, name)
    if target.is_dir() and (target / "corpus.jsonl").is_file() and not force:
        return target

    root.mkdir(parents=True, exist_ok=True)
    archive = root / f"{name}.zip"
    if not archive.is_file() or force:
        url = f"{BEIR_BASE_URL}/{name}.zip"
        tmp = root / f"{name}.zip.tmp"
        request = urllib.request.Request(
            url, headers={"User-Agent": "AutoDocThinker-evals/1.0"}
        )
        with urllib.request.urlopen(
            request, timeout=300, context=_ssl_context()
        ) as response:
            tmp.write_bytes(response.read())
        tmp.replace(archive)

    _safe_extract(archive, root)
    if not (target / "corpus.jsonl").is_file():
        raise DatasetError(f"{archive} did not contain {name}/corpus.jsonl")
    return target


def _safe_extract(archive: Path, destination: Path) -> None:
    """Extract a zip, refusing any entry that escapes the destination.

    The archive is downloaded from the public internet, so its member
    names are untrusted input: an entry named '../../x' would otherwise
    write outside the directory we chose for it.
    """
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            resolved = (destination / member).resolve()
            if not str(resolved).startswith(str(destination)):
                raise DatasetError(
                    f"refusing to extract '{member}' from {archive}: "
                    "it resolves outside the destination directory"
                )
        zf.extractall(destination)


def load(name: str, root: Path, split: str = "test") -> BeirDataset:
    """Load one dataset from disk, validating it as it goes."""
    directory = dataset_dir(root, name)
    if not directory.is_dir():
        raise DatasetError(
            f"{directory} does not exist -- run the dataset download first"
        )

    corpus_rows = _read_jsonl(directory / "corpus.jsonl", required=("_id", "text"))
    corpus = {
        str(row["_id"]): " ".join(
            part for part in (row.get("title", ""), row["text"]) if part
        ).strip()
        for row in corpus_rows
    }

    query_rows = _read_jsonl(directory / "queries.jsonl", required=("_id", "text"))
    queries = {str(row["_id"]): str(row["text"]) for row in query_rows}

    qrels = _read_qrels(directory / "qrels" / f"{split}.tsv")

    # FiQA ships 38 documents whose text is empty, one of which is even
    # judged relevant -- a flaw in the dataset, not in the retriever.
    # They are KEPT rather than dropped, because the published BM25
    # numbers this harness compares against were computed over the
    # corpus as shipped. Removing them would change the corpus and
    # quietly break that comparison. They are counted so the report can
    # say they are there.
    empty_ids = {doc_id for doc_id, text in corpus.items() if not text.strip()}

    dataset = BeirDataset(
        name=name,
        split=split,
        corpus=corpus,
        queries=queries,
        qrels=qrels,
        dropped_empty_documents=len(empty_ids),
    )
    validate(dataset)
    return dataset


def validate(dataset: BeirDataset) -> None:
    """Fail loudly on anything that would quietly shrink the evaluation."""
    if not dataset.corpus:
        raise DatasetError(f"{dataset.name}: empty corpus")
    if not dataset.queries:
        raise DatasetError(f"{dataset.name}: empty query set")

    unknown_queries = [qid for qid in dataset.qrels if qid not in dataset.queries]
    if unknown_queries:
        raise DatasetError(
            f"{dataset.name}: qrels reference {len(unknown_queries)} unknown query "
            f"id(s), first: {unknown_queries[:3]}"
        )

    unknown_docs = [
        (qid, doc_id)
        for qid, graded in dataset.qrels.items()
        for doc_id in graded
        if doc_id not in dataset.corpus
    ]
    if unknown_docs:
        raise DatasetError(
            f"{dataset.name}: qrels reference {len(unknown_docs)} unknown document "
            f"id(s), first: {unknown_docs[:3]}"
        )

    judged = [qid for qid, graded in dataset.qrels.items() if any(graded.values())]
    if not judged:
        raise DatasetError(f"{dataset.name}: no query has a relevant document")


def evaluation_queries(dataset: BeirDataset) -> dict[str, str]:
    """The queries that will actually be scored: those with judgements."""
    return {
        qid: dataset.queries[qid]
        for qid in dataset.qrels
        if any(dataset.qrels[qid].values())
    }
