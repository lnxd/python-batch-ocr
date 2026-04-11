from __future__ import annotations

import base64
from pathlib import Path

import pytest
import requests

from batch_ocr.client import encode_png_base64, ocr_one_page
from batch_ocr.models import OcrResult


class TestEncodePngBase64:
    def test_roundtrip(self, tmp_png):
        original_bytes = tmp_png.read_bytes()
        encoded = encode_png_base64(tmp_png)
        decoded = base64.b64decode(encoded)
        assert decoded == original_bytes

    def test_returns_str(self, tmp_png):
        result = encode_png_base64(tmp_png)
        assert isinstance(result, str)


class TestOcrOnePageHappyPath:
    def test_returns_correct_ocr_result(self, mocker, tmp_png):
        session = mocker.MagicMock(spec=requests.Session)
        mock_response = mocker.MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "message": {"content": "recognized text"},
            "prompt_eval_count": 100,
            "eval_count": 50,
        }
        session.post.return_value = mock_response

        mocker.patch("batch_ocr.client.encode_png_base64", return_value="base64data")

        result = ocr_one_page(
            endpoint="http://localhost:11434",
            api_path="/api/chat",
            api_token=None,
            token_header="Authorization",
            model="llava",
            prompt="OCR this",
            system_prompt=None,
            page_png=tmp_png,
            timeout_seconds=60,
            session=session,
        )

        assert isinstance(result, OcrResult)
        assert result.content == "recognized text"
        assert result.input_tokens == 100
        assert result.output_tokens == 50

        session.post.assert_called_once()
        call_args = session.post.call_args
        assert call_args[0][0] == "http://localhost:11434/api/chat"
        payload = call_args[1]["json"]
        assert payload["model"] == "llava"
        assert payload["stream"] is False
        assert len(payload["messages"]) == 1
        assert payload["messages"][0]["role"] == "user"
        assert payload["messages"][0]["content"] == "OCR this"
        assert payload["messages"][0]["images"] == ["base64data"]


class TestOcrOnePageSystemPrompt:
    def test_system_message_appears_in_messages(self, mocker, tmp_png):
        session = mocker.MagicMock(spec=requests.Session)
        mock_response = mocker.MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "message": {"content": "output"},
            "prompt_eval_count": 10,
            "eval_count": 5,
        }
        session.post.return_value = mock_response

        mocker.patch("batch_ocr.client.encode_png_base64", return_value="base64data")

        ocr_one_page(
            endpoint="http://localhost:11434",
            api_path="/api/chat",
            api_token=None,
            token_header="Authorization",
            model="llava",
            prompt="OCR this",
            system_prompt="You are an OCR assistant.",
            page_png=tmp_png,
            timeout_seconds=60,
            session=session,
        )

        payload = session.post.call_args[1]["json"]
        assert len(payload["messages"]) == 2
        assert payload["messages"][0]["role"] == "system"
        assert payload["messages"][0]["content"] == "You are an OCR assistant."
        assert payload["messages"][1]["role"] == "user"


class TestOcrOnePageAuthToken:
    def test_authorization_header_has_bearer_prefix(self, mocker, tmp_png):
        session = mocker.MagicMock(spec=requests.Session)
        mock_response = mocker.MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "message": {"content": "text"},
            "prompt_eval_count": 10,
            "eval_count": 5,
        }
        session.post.return_value = mock_response

        mocker.patch("batch_ocr.client.encode_png_base64", return_value="base64data")

        ocr_one_page(
            endpoint="http://localhost:11434",
            api_path="/api/chat",
            api_token="my-secret-token",
            token_header="Authorization",
            model="llava",
            prompt="OCR",
            system_prompt=None,
            page_png=tmp_png,
            timeout_seconds=60,
            session=session,
        )

        headers = session.post.call_args[1]["headers"]
        assert headers["Authorization"] == "Bearer my-secret-token"

    def test_custom_token_header(self, mocker, tmp_png):
        session = mocker.MagicMock(spec=requests.Session)
        mock_response = mocker.MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "message": {"content": "text"},
            "prompt_eval_count": 10,
            "eval_count": 5,
        }
        session.post.return_value = mock_response

        mocker.patch("batch_ocr.client.encode_png_base64", return_value="base64data")

        ocr_one_page(
            endpoint="http://localhost:11434",
            api_path="/api/chat",
            api_token="my-key",
            token_header="X-Api-Key",
            model="llava",
            prompt="OCR",
            system_prompt=None,
            page_png=tmp_png,
            timeout_seconds=60,
            session=session,
        )

        headers = session.post.call_args[1]["headers"]
        assert headers["X-Api-Key"] == "my-key"
        assert "Authorization" not in headers


class TestOcrOnePageBadResponse:
    def test_empty_message_raises_runtime_error(self, mocker, tmp_png):
        session = mocker.MagicMock(spec=requests.Session)
        mock_response = mocker.MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {"message": {}}
        session.post.return_value = mock_response

        mocker.patch("batch_ocr.client.encode_png_base64", return_value="base64data")

        with pytest.raises(RuntimeError, match="Unexpected API response shape"):
            ocr_one_page(
                endpoint="http://localhost:11434",
                api_path="/api/chat",
                api_token=None,
                token_header="Authorization",
                model="llava",
                prompt="OCR",
                system_prompt=None,
                page_png=tmp_png,
                timeout_seconds=60,
                session=session,
            )


class TestOcrOnePageOpenAIUsageFormat:
    def test_extracts_tokens_from_usage_dict(self, mocker, tmp_png):
        session = mocker.MagicMock(spec=requests.Session)
        mock_response = mocker.MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "message": {"content": "text"},
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
        }
        session.post.return_value = mock_response

        mocker.patch("batch_ocr.client.encode_png_base64", return_value="base64data")

        result = ocr_one_page(
            endpoint="http://localhost:11434",
            api_path="/api/chat",
            api_token=None,
            token_header="Authorization",
            model="llava",
            prompt="OCR",
            system_prompt=None,
            page_png=tmp_png,
            timeout_seconds=60,
            session=session,
        )

        assert result.input_tokens == 10
        assert result.output_tokens == 20


class TestOcrOnePageNonIntTokens:
    def test_non_int_tokens_become_none(self, mocker, tmp_png):
        session = mocker.MagicMock(spec=requests.Session)
        mock_response = mocker.MagicMock()
        mock_response.raise_for_status.return_value = None
        mock_response.json.return_value = {
            "message": {"content": "text"},
            "prompt_eval_count": "not-an-int",
            "eval_count": "also-not-int",
        }
        session.post.return_value = mock_response
        mocker.patch("batch_ocr.client.encode_png_base64", return_value="base64data")

        result = ocr_one_page(
            endpoint="http://localhost:11434",
            api_path="/api/chat",
            api_token=None,
            token_header="Authorization",
            model="llava",
            prompt="OCR",
            system_prompt=None,
            page_png=tmp_png,
            timeout_seconds=60,
            session=session,
        )
        assert result.input_tokens is None
        assert result.output_tokens is None
