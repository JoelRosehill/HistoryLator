"""Download the model weights the pipeline needs.

Without this the project had no documented way to obtain any model, and the
consequence was not an error message. Both engines failed to load, every line
came back empty, and the run reported the pages as transcribed. Someone could
photograph a whole book and get a blank book back.

Only the Kraken recogniser is fetched here. It is 16 MB, has a published
checksum, and nothing works without it. The vision model is several gigabytes
and is pulled by vLLM itself the first time it serves, so duplicating that
download would only waste disk.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .config import PROJECT_ROOT


@dataclass(frozen=True)
class Model:
    """One downloadable file, with enough to check it arrived intact."""

    name: str
    url: str
    destination: str
    md5: str
    size: int
    note: str

    @property
    def path(self) -> Path:
        return PROJECT_ROOT / self.destination


#: McCATMuS is the base recogniser: handwriting from the 16th century to the
#: 21st, trained across many hands. It is what Stage 6 fine-tunes from.
MODELS: list[Model] = [
    Model(
        name="mccatmus",
        url="https://zenodo.org/api/records/13788177/files/"
            "McCATMuS_nfd_nofix_V1.mlmodel/content",
        destination="models/mccatmus.mlmodel",
        md5="e531463f631303c700750784b4f9ed63",
        size=16173802,
        note="Kraken recogniser, Zenodo 13788177",
    ),
]


def file_md5(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.md5()      # noqa: S324 - matching Zenodo's published sum
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def is_present(model: Model) -> bool:
    """Whether the file is already here and intact.

    Checked by content rather than by existence, because a download cut off
    part way leaves a file of the right name and the wrong length, and the
    failure that causes appears much later as a model that will not load.
    """
    return model.path.exists() and file_md5(model.path) == model.md5


def fetch(model: Model, on_progress=None) -> Path:
    """Download one model, verify it, and move it into place.

    Downloaded beside the destination and renamed only once the checksum
    matches, so an interrupted run never leaves something that looks valid.
    """
    model.path.parent.mkdir(parents=True, exist_ok=True)
    partial = model.path.with_suffix(model.path.suffix + ".part")

    with urllib.request.urlopen(model.url, timeout=120) as response:
        total = int(response.headers.get("Content-Length") or model.size)
        got = 0
        with partial.open("wb") as handle:
            while block := response.read(1 << 16):
                handle.write(block)
                got += len(block)
                if on_progress is not None:
                    on_progress(got, total)

    actual = file_md5(partial)
    if actual != model.md5:
        partial.unlink(missing_ok=True)
        raise OSError(
            f"{model.name} downloaded but its checksum is wrong "
            f"(got {actual}, expected {model.md5}). The file was discarded."
        )

    shutil.move(str(partial), str(model.path))
    return model.path


def fetch_all(on_progress=None, on_message=None) -> list[str]:
    """Fetch every missing model. Returns what failed, empty when all are here."""
    failures: list[str] = []
    for model in MODELS:
        if is_present(model):
            if on_message:
                on_message(f"{model.name}: already here")
            continue
        if on_message:
            on_message(f"{model.name}: downloading {model.size / 1e6:.0f} MB "
                       f"({model.note})")
        try:
            fetch(model, on_progress=on_progress)
        except Exception as exc:
            failures.append(f"{model.name}: {type(exc).__name__}: {exc}")
            continue
        if on_message:
            on_message(f"{model.name}: ready at {model.destination}")
    return failures
