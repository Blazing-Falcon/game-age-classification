"""Read the Predict form directly into size-limited memory buffers."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from fastapi import Request
from python_multipart import MultipartParser
from python_multipart.exceptions import FormParserError
from python_multipart.multipart import parse_options_header
from starlette.requests import ClientDisconnect

from app.config import PredictConfig

_HEADER_BYTES = 8 * 1024
_FIELD_BYTES = 64
_FIELDS = (b"model", b"method")
# Parser diagnostics can contain bytes from a malformed request.
_PARSER_LOG = logging.Logger(__name__)
_PARSER_LOG.disabled = True


@dataclass(frozen=True)
class Upload:
    name: str
    data: bytearray


@dataclass(frozen=True)
class PredictForm:
    uploads: list[Upload]
    fields: dict[str, str]


class UploadError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


async def read_form(request: Request, config: PredictConfig, max_files: int) -> PredictForm:
    media_type, options = parse_options_header(request.headers.get("content-type"))
    boundary = options.get(b"boundary")
    if media_type != b"multipart/form-data" or not boundary:
        raise UploadError("invalid_form")

    body_limit = (
        max_files * (config.max_file_bytes + _HEADER_BYTES)
        + len(_FIELDS) * (_FIELD_BYTES + _HEADER_BYTES)
        + _HEADER_BYTES
    )
    try:
        declared = int(request.headers.get("content-length", "0"))
    except ValueError:
        raise UploadError("invalid_form") from None
    if declared > body_limit:
        raise UploadError("body_size")

    uploads: list[Upload] = []
    fields: dict[bytes, bytearray] = {}
    part_count = 0
    complete = False
    current: bytearray | None = None
    current_limit = 0
    limit_reason = "invalid_form"
    header_name = bytearray()
    header_value = bytearray()
    disposition: bytes | None = None

    def part_begin() -> None:
        nonlocal current, disposition
        current = None
        disposition = None

    def header_field(data: bytes, start: int, end: int) -> None:
        header_name.extend(memoryview(data)[start:end])

    def header_value_data(data: bytes, start: int, end: int) -> None:
        header_value.extend(memoryview(data)[start:end])

    def header_end() -> None:
        nonlocal disposition
        if header_name.lower() == b"content-disposition":
            if disposition is not None:
                raise UploadError("invalid_form")
            disposition = bytes(header_value)
        header_name.clear()
        header_value.clear()

    def headers_finished() -> None:
        nonlocal part_count, current, current_limit, limit_reason
        kind, params = parse_options_header(disposition)
        field = params.get(b"name")
        if kind != b"form-data":
            raise UploadError("invalid_form")
        if field in _FIELDS and field not in fields and b"filename" not in params:
            current = fields[field] = bytearray()
            current_limit, limit_reason = _FIELD_BYTES, "invalid_form"
            return
        if field != b"screenshots" or b"filename" not in params:
            raise UploadError("invalid_form")
        part_count += 1
        if part_count > max_files:
            raise UploadError("file_count")
        name = params[b"filename"].decode("utf-8", errors="replace")
        if name:
            current = bytearray()
            current_limit, limit_reason = config.max_file_bytes, "file_size"
            uploads.append(Upload(name.replace("\\", "/").rsplit("/", 1)[-1], current))

    def part_data(data: bytes, start: int, end: int) -> None:
        if start == end:
            return
        if current is None:
            raise UploadError("invalid_form")
        if len(current) + end - start > current_limit:
            raise UploadError(limit_reason)
        current.extend(memoryview(data)[start:end])

    def end_message() -> None:
        nonlocal complete
        complete = True

    try:
        parser = MultipartParser(
            boundary,
            callbacks={
                "on_part_begin": part_begin,
                "on_header_field": header_field,
                "on_header_value": header_value_data,
                "on_header_end": header_end,
                "on_headers_finished": headers_finished,
                "on_part_data": part_data,
                "on_end": end_message,
            },
            max_header_size=_HEADER_BYTES,
        )
        parser.logger = _PARSER_LOG
        received = 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > body_limit:
                raise UploadError("body_size")
            parser.write(chunk)
        parser.finalize()
    except (FormParserError, ClientDisconnect):
        raise UploadError("invalid_form") from None

    if not complete:
        raise UploadError("invalid_form")
    if not uploads:
        raise UploadError("no_files")
    return PredictForm(
        uploads,
        {
            name.decode("ascii"): value.decode("utf-8", errors="replace")
            for name, value in fields.items()
        },
    )
