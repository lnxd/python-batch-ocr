from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from batch_ocr.config import (
    is_supported_extension,
    load_yaml_config,
    merged_settings,
    parse_args,
    parse_extension_filter,
    resolve_input_path,
    validate_supported_extension,
)
from batch_ocr.constants import DEFAULT_SUPPORTED_EXTENSIONS


class TestParseArgs:
    def test_positional_input(self):
        args, provided = parse_args(["myfile.pdf"])
        assert args.input == Path("myfile.pdf")

    def test_input_flag_short(self):
        args, provided = parse_args(["-i", "myfile.pdf"])
        assert args.input_opt == Path("myfile.pdf")
        assert "input_opt" in provided

    def test_input_flag_long(self):
        args, provided = parse_args(["--input", "myfile.pdf"])
        assert args.input_opt == Path("myfile.pdf")
        assert "input_opt" in provided

    def test_model_flag(self):
        args, provided = parse_args(["--model", "gpt-4o", "file.pdf"])
        assert args.model == "gpt-4o"
        assert "model" in provided

    def test_verbose_short_flag(self):
        args, provided = parse_args(["-v", "file.pdf"])
        assert args.verbose is True
        assert "verbose" in provided

    def test_recurse_verbose_combined_flags(self):
        args, provided = parse_args(["-rv", "somedir"])
        assert args.recurse is True
        assert args.verbose is True
        assert "recurse" in provided
        assert "verbose" in provided

    def test_provided_excludes_none_values(self):
        args, provided = parse_args(["file.pdf"])
        assert "model" not in provided
        assert "verbose" not in provided

    def test_provided_excludes_input_and_config(self):
        args, provided = parse_args(["file.pdf"])
        assert "input" not in provided
        assert "config" not in provided


class TestResolveInputPath:
    def test_happy_path_positional(self, tmp_path: Path):
        ns = argparse.Namespace(input=tmp_path / "a.pdf", input_opt=None)
        result = resolve_input_path(ns)
        assert result == (tmp_path / "a.pdf").resolve()

    def test_happy_path_flag(self, tmp_path: Path):
        ns = argparse.Namespace(input=None, input_opt=tmp_path / "b.pdf")
        result = resolve_input_path(ns)
        assert result == (tmp_path / "b.pdf").resolve()

    def test_both_inputs_raises(self, tmp_path: Path):
        ns = argparse.Namespace(
            input=tmp_path / "a.pdf", input_opt=tmp_path / "b.pdf"
        )
        with pytest.raises(ValueError, match="not both"):
            resolve_input_path(ns)

    def test_no_input_raises(self):
        ns = argparse.Namespace(input=None, input_opt=None)
        with pytest.raises(ValueError, match="No input provided"):
            resolve_input_path(ns)


class TestIsSupportedExtension:
    def test_pdf_is_supported(self):
        assert is_supported_extension(Path("doc.pdf"), DEFAULT_SUPPORTED_EXTENSIONS) is True

    def test_xyz_is_not_supported(self):
        assert is_supported_extension(Path("doc.xyz"), DEFAULT_SUPPORTED_EXTENSIONS) is False

    def test_case_insensitive(self):
        assert is_supported_extension(Path("doc.PDF"), DEFAULT_SUPPORTED_EXTENSIONS) is True


class TestValidateSupportedExtension:
    def test_valid_extension_passes(self):
        validate_supported_extension(Path("photo.png"), DEFAULT_SUPPORTED_EXTENSIONS)

    def test_invalid_extension_raises(self):
        with pytest.raises(ValueError, match="Unsupported input extension"):
            validate_supported_extension(Path("data.xyz"), DEFAULT_SUPPORTED_EXTENSIONS)


class TestParseExtensionFilter:
    def test_normalises_csv(self):
        result = parse_extension_filter("pdf,png", DEFAULT_SUPPORTED_EXTENSIONS)
        assert result == {".pdf", ".png"}

    def test_handles_dot_prefix(self):
        result = parse_extension_filter(".pdf,.png", DEFAULT_SUPPORTED_EXTENSIONS)
        assert result == {".pdf", ".png"}

    def test_invalid_extension_raises(self):
        with pytest.raises(ValueError, match="Unsupported value"):
            parse_extension_filter("pdf,xyz", DEFAULT_SUPPORTED_EXTENSIONS)

    def test_none_returns_none(self):
        assert parse_extension_filter(None, DEFAULT_SUPPORTED_EXTENSIONS) is None

    def test_empty_after_strip_raises(self):
        with pytest.raises(ValueError, match="did not include any usable"):
            parse_extension_filter(",,,", DEFAULT_SUPPORTED_EXTENSIONS)


class TestLoadYamlConfig:
    def test_real_file(self, tmp_path: Path):
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("model: custom-model\ntimeout: 60\n", encoding="utf-8")
        result = load_yaml_config(cfg_file)
        assert result == {"model": "custom-model", "timeout": 60}

    def test_missing_file_returns_empty(self, tmp_path: Path):
        result = load_yaml_config(tmp_path / "nonexistent.yaml")
        assert result == {}

    def test_empty_file_returns_empty(self, tmp_path: Path):
        cfg_file = tmp_path / "empty.yaml"
        cfg_file.write_text("", encoding="utf-8")
        result = load_yaml_config(cfg_file)
        assert result == {}

    def test_non_dict_raises(self, tmp_path: Path):
        cfg_file = tmp_path / "bad.yaml"
        cfg_file.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="YAML mapping"):
            load_yaml_config(cfg_file)


class TestMergedSettings:
    def test_defaults_apply(self, mocker):
        mocker.patch("batch_ocr.config.load_yaml_config", return_value={})
        args = argparse.Namespace(config=Path("fake.yaml"))
        settings = merged_settings(args, provided=set())
        assert settings["model"] == "glm-ocr:bf16"
        assert settings["timeout"] == 240
        assert settings["mode"] == "text"
        assert settings["verbose"] is False
        assert settings["supported_extensions"] == DEFAULT_SUPPORTED_EXTENSIONS

    def test_config_file_overrides_defaults(self, mocker):
        mocker.patch(
            "batch_ocr.config.load_yaml_config",
            return_value={"model": "from-yaml", "timeout": 120},
        )
        args = argparse.Namespace(config=Path("fake.yaml"))
        settings = merged_settings(args, provided=set())
        assert settings["model"] == "from-yaml"
        assert settings["timeout"] == 120
        # Unset keys still get defaults
        assert settings["mode"] == "text"

    def test_cli_args_override_config(self, mocker):
        mocker.patch(
            "batch_ocr.config.load_yaml_config",
            return_value={"model": "from-yaml", "timeout": 120},
        )
        args = argparse.Namespace(
            config=Path("fake.yaml"),
            model="from-cli",
            timeout=30,
        )
        settings = merged_settings(args, provided={"model", "timeout"})
        assert settings["model"] == "from-cli"
        assert settings["timeout"] == 30

    def test_supported_extensions_from_yaml_list(self, mocker):
        mocker.patch(
            "batch_ocr.config.load_yaml_config",
            return_value={"supported_extensions": ["pdf", ".PNG"]},
        )
        args = argparse.Namespace(config=Path("fake.yaml"))
        settings = merged_settings(args, provided=set())
        assert settings["supported_extensions"] == {".pdf", ".png"}
