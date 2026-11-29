import argparse
import os

import pytest

from src.cli.classification import ClassificationArgs, classification_cli


def parse(argv):
    parser = argparse.ArgumentParser(parents=[ClassificationArgs.get_parser()])
    return parser.parse_args(argv)


class TestGetParser:
    def test_parses_data_flags(self):
        args = parse(["--datadir", "data", "--resultdir", "results"])
        assert args.datadir == "data"
        assert args.resultdir == "results"

    def test_field_without_default_is_required(self):
        with pytest.raises(SystemExit):
            parse([])
        with pytest.raises(SystemExit):
            parse(["--datadir", "data"])


class TestFromNamespace:
    def test_ignores_extra_attributes(self):
        args = parse(["--datadir", "data", "--resultdir", "results"])
        args.command = "cls"
        assert ClassificationArgs.from_namespace(args) == ClassificationArgs(datadir="data", resultdir="results")


class TestClassificationCli:
    def test_creates_manifest_in_resultdir(self, make_image_folder, tmp_path):
        root = make_image_folder({"Happy": [(255, 0, 0)], "Sad": [(0, 0, 255)]})
        resultdir = tmp_path / "results"
        dataset = classification_cli(parse(["--datadir", root, "--resultdir", str(resultdir)]))
        assert os.path.exists(resultdir / "manifest.csv")
        assert len(dataset) == 2

    def test_restart_clears_previous_results(self, make_image_folder, tmp_path):
        root = make_image_folder({"Happy": [(255, 0, 0), (255, 0, 0)]})
        argv = ["--datadir", root, "--resultdir", str(tmp_path / "results")]
        dataset = classification_cli(parse(argv))
        dataset.group([[0, 1]])
        dataset.keep_first_in_group("exact_duplicate")
        assert (dataset._manifest["action"] == "drop").any()

        dataset = classification_cli(parse(argv + ["--restart"]))
        assert (dataset._manifest["action"] == "").all()
        assert dataset._manifest["group_id"].is_unique

    def test_without_restart_keeps_previous_results(self, make_image_folder, tmp_path):
        root = make_image_folder({"Happy": [(255, 0, 0), (255, 0, 0)]})
        argv = ["--datadir", root, "--resultdir", str(tmp_path / "results")]
        dataset = classification_cli(parse(argv))
        dataset.group([[0, 1]])
        dataset.keep_first_in_group("exact_duplicate")

        dataset = classification_cli(parse(argv))
        assert list(dataset._manifest["action"]) == ["keep", "drop"]
