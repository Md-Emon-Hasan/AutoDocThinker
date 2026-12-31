"""Unit tests for evals.datasets.

No network and no real corpora: each test builds a miniature BEIR
directory on disk, so the loader's validation is exercised against
exactly the malformations it exists to catch.
"""

import json
import zipfile

import pytest

from evals.datasets import (
    BeirDataset,
    DatasetError,
    download,
    evaluation_queries,
    load,
    validate,
)


def write_beir(
    root,
    name="toy",
    corpus=(("d1", "alpha beta"), ("d2", "gamma delta")),
    queries=(("q1", "alpha"),),
    qrels=(("q1", "d1", 1),),
    split="test",
    corpus_lines=None,
):
    directory = root / name
    (directory / "qrels").mkdir(parents=True, exist_ok=True)

    if corpus_lines is None:
        corpus_lines = [
            json.dumps({"_id": doc_id, "title": "", "text": text})
            for doc_id, text in corpus
        ]
    (directory / "corpus.jsonl").write_text(
        "\n".join(corpus_lines) + "\n", encoding="utf-8"
    )
    (directory / "queries.jsonl").write_text(
        "\n".join(json.dumps({"_id": q, "text": t}) for q, t in queries) + "\n",
        encoding="utf-8",
    )
    rows = ["query-id\tcorpus-id\tscore"]
    rows += [f"{q}\t{d}\t{s}" for q, d, s in qrels]
    (directory / "qrels" / f"{split}.tsv").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )
    return directory


class TestLoad:
    def test_loads_a_well_formed_dataset(self, tmp_path):
        write_beir(tmp_path)
        dataset = load("toy", tmp_path)
        assert dataset.corpus == {"d1": "alpha beta", "d2": "gamma delta"}
        assert dataset.queries == {"q1": "alpha"}
        assert dataset.qrels == {"q1": {"d1": 1}}

    def test_title_is_prepended_to_text(self, tmp_path):
        write_beir(
            tmp_path,
            corpus_lines=[json.dumps({"_id": "d1", "title": "Head", "text": "Body"})],
            qrels=(("q1", "d1", 1),),
        )
        assert load("toy", tmp_path).corpus["d1"] == "Head Body"

    def test_qrels_header_row_is_skipped(self, tmp_path):
        write_beir(tmp_path)
        assert "query-id" not in load("toy", tmp_path).qrels

    def test_missing_directory_is_reported(self, tmp_path):
        with pytest.raises(DatasetError, match="does not exist"):
            load("absent", tmp_path)

    def test_missing_corpus_file_is_reported(self, tmp_path):
        directory = write_beir(tmp_path)
        (directory / "corpus.jsonl").unlink()
        with pytest.raises(DatasetError, match="missing dataset file"):
            load("toy", tmp_path)

    def test_missing_qrels_split_is_reported(self, tmp_path):
        write_beir(tmp_path)
        with pytest.raises(DatasetError, match="missing qrels file"):
            load("toy", tmp_path, split="dev")

    def test_malformed_json_names_the_line(self, tmp_path):
        write_beir(tmp_path, corpus_lines=['{"_id": "d1", "text": "ok"}', "{broken"])
        with pytest.raises(DatasetError, match="corpus.jsonl:2"):
            load("toy", tmp_path)

    def test_row_missing_a_required_key_names_the_line(self, tmp_path):
        write_beir(tmp_path, corpus_lines=['{"_id": "d1"}'])
        with pytest.raises(DatasetError, match="missing required key"):
            load("toy", tmp_path)

    def test_empty_corpus_file_is_reported(self, tmp_path):
        write_beir(tmp_path, corpus_lines=[])
        with pytest.raises(DatasetError, match="no rows"):
            load("toy", tmp_path)

    def test_empty_documents_are_counted_not_dropped(self, tmp_path):
        """Keeping them preserves comparability with published numbers,
        which were computed over the corpus as shipped."""
        write_beir(
            tmp_path,
            corpus_lines=[
                json.dumps({"_id": "d1", "text": "alpha"}),
                json.dumps({"_id": "d2", "text": "   "}),
            ],
        )
        dataset = load("toy", tmp_path)
        assert dataset.dropped_empty_documents == 1
        assert "d2" in dataset.corpus
        assert dataset.profile()["dropped_empty_documents"] == 1


class TestValidate:
    def test_qrels_referencing_an_unknown_query_fails(self, tmp_path):
        write_beir(tmp_path, qrels=(("q1", "d1", 1), ("q_ghost", "d1", 1)))
        with pytest.raises(DatasetError, match="unknown query"):
            load("toy", tmp_path)

    def test_qrels_referencing_an_unknown_document_fails(self, tmp_path):
        write_beir(tmp_path, qrels=(("q1", "d_ghost", 1),))
        with pytest.raises(DatasetError, match="unknown document"):
            load("toy", tmp_path)

    def test_no_relevant_document_anywhere_fails(self, tmp_path):
        write_beir(tmp_path, qrels=(("q1", "d1", 0),))
        with pytest.raises(DatasetError, match="no query has a relevant"):
            load("toy", tmp_path)

    def test_empty_corpus_fails(self):
        with pytest.raises(DatasetError, match="empty corpus"):
            validate(BeirDataset("x", "test", {}, {"q": "t"}, {"q": {"d": 1}}))

    def test_empty_query_set_fails(self):
        with pytest.raises(DatasetError, match="empty query set"):
            validate(BeirDataset("x", "test", {"d": "t"}, {}, {}))


class TestProfile:
    def test_counts_and_averages(self, tmp_path):
        write_beir(
            tmp_path,
            corpus=(("d1", "a b c"), ("d2", "d e f"), ("d3", "g h i")),
            queries=(("q1", "x"), ("q2", "y")),
            qrels=(("q1", "d1", 1), ("q1", "d2", 1), ("q2", "d3", 1)),
        )
        profile = load("toy", tmp_path).profile()
        assert profile["n_documents"] == 3
        assert profile["n_queries"] == 2
        assert profile["mean_relevant_per_query"] == pytest.approx(1.5)
        assert profile["max_relevant_per_query"] == 2
        assert profile["mean_document_words"] == pytest.approx(3.0)


class TestEvaluationQueries:
    def test_only_judged_queries_are_returned(self, tmp_path):
        write_beir(
            tmp_path,
            queries=(("q1", "x"), ("q2", "y")),
            qrels=(("q1", "d1", 1), ("q2", "d2", 0)),
        )
        dataset = load("toy", tmp_path)
        assert list(evaluation_queries(dataset)) == ["q1"]


class TestDownloadSafety:
    def test_zip_entry_escaping_the_destination_is_refused(self, tmp_path, monkeypatch):
        """A downloaded archive is untrusted input: an entry named
        '../evil' must not be able to write outside its directory."""
        archive = tmp_path / "toy.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("../escaped.txt", "nope")

        monkeypatch.setattr("evals.datasets.SUPPORTED", ("toy",))
        with pytest.raises(DatasetError, match="outside the destination"):
            download("toy", tmp_path)
        assert not (tmp_path.parent / "escaped.txt").exists()

    def test_unsupported_dataset_name_is_refused(self, tmp_path):
        with pytest.raises(DatasetError, match="unsupported dataset"):
            download("not-a-dataset", tmp_path)

    def test_existing_dataset_is_not_redownloaded(self, tmp_path, monkeypatch):
        write_beir(tmp_path, name="scifact")

        def explode(*args, **kwargs):
            raise AssertionError("should not hit the network")

        monkeypatch.setattr("urllib.request.urlopen", explode)
        assert download("scifact", tmp_path).name == "scifact"
