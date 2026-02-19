from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from fsspec import AbstractFileSystem
from llama_index.core.readers.base import BaseReader
from llama_index.core.schema import Document


class AntiwordDocReader(BaseReader):
    """Read legacy .doc files via antiword."""

    def load_data(
        self,
        file: Path,
        extra_info: Optional[Dict] = None,
        fs: Optional[AbstractFileSystem] = None,
    ) -> List[Document]:
        if not isinstance(file, Path):
            file = Path(file)

        temp_path: Path | None = None
        try:
            if fs:
                with fs.open(str(file), "rb") as handle:
                    data = handle.read()
                temp = tempfile.NamedTemporaryFile(delete=False, suffix=".doc")
                temp.write(data)
                temp.close()
                temp_path = Path(temp.name)
                source_path = temp_path
            else:
                source_path = file

            try:
                result = subprocess.run(
                    ["antiword", str(source_path)],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            except FileNotFoundError as exc:
                raise ImportError(
                    "antiword is required to read .doc files. Install it with `apt-get install antiword`."
                ) from exc
            except subprocess.CalledProcessError as exc:
                error = exc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"antiword failed: {error}") from exc

            text = result.stdout.decode("utf-8", errors="replace")
            metadata = {"file_name": file.name}
            if extra_info is not None:
                metadata.update(extra_info)
            return [Document(text=text, metadata=metadata)]
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink()


class DocxReader(BaseReader):
    """Read .docx files via docx2txt."""

    def load_data(
        self,
        file: Path,
        extra_info: Optional[Dict] = None,
        fs: Optional[AbstractFileSystem] = None,
    ) -> List[Document]:
        try:
            import docx2txt
        except Exception as exc:  # pragma: no cover - dependency import guard
            raise ImportError(
                "docx2txt is required to read .docx files. Install it with `pip install docx2txt`."
            ) from exc

        if not isinstance(file, Path):
            file = Path(file)

        temp_path: Path | None = None
        try:
            if fs:
                with fs.open(str(file), "rb") as handle:
                    data = handle.read()
                temp = tempfile.NamedTemporaryFile(delete=False, suffix=".docx")
                temp.write(data)
                temp.close()
                temp_path = Path(temp.name)
                source_path = temp_path
            else:
                source_path = file

            text = docx2txt.process(str(source_path)) or ""
            metadata = {"file_name": file.name}
            if extra_info is not None:
                metadata.update(extra_info)
            return [Document(text=text, metadata=metadata)]
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink()


__all__ = ["AntiwordDocReader", "DocxReader"]
