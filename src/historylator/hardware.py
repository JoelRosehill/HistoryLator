"""Check the machine before it wastes an hour telling you itself.

Every failure this catches is one that otherwise surfaces part-way through a
long run, as an out-of-memory error on page 90 or an unsupported-dtype crash
after the model has finished loading. Both are cheap to predict and expensive
to discover.

The bf16 check is the one that matters most in practice. Turing cards, the
RTX 2080 Ti among them, have plenty of memory for a quantized 8B model and no
bfloat16 support at all. vLLM defaults to bf16 for most modern checkpoints, so
the run dies after the weights are already on the card, with an error that does
not obviously point at the fix.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field

#: Peak VRAM each stage needs, in GB, running one model at a time. These are
#: the numbers the profiles are chosen against.
STAGE_VRAM = {
    "layout (kraken segmentation)": 1.0,
    "htr kraken": 3.0,
    "htr vision model": None,   # profile-dependent
    "translation": None,        # profile-dependent, or 0 when using the API
}


@dataclass
class Gpu:
    name: str = ""
    total_vram_gb: float = 0.0
    compute_capability: tuple[int, int] | None = None

    @property
    def supports_bf16(self) -> bool:
        """bfloat16 needs Ampere or newer, compute capability 8.0 and above.

        Turing (7.5) and Pascal (6.1) do not have it. Assumed present when the
        capability is unknown, since guessing 'unsupported' would push a capable
        card onto a slower path for no reason.
        """
        if self.compute_capability is None:
            return True
        return self.compute_capability >= (8, 0)

    @property
    def supports_int4_tensor_cores(self) -> bool:
        """AWQ and other int4 kernels want Turing or newer."""
        if self.compute_capability is None:
            return True
        return self.compute_capability >= (7, 5)


@dataclass
class Report:
    gpu: Gpu | None = None
    ram_gb: float = 0.0
    notes: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def detect_gpu() -> Gpu | None:
    """Read the card's name, memory and compute capability from nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,memory.total,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        ).stdout.strip().splitlines()
    except Exception:
        return None
    if not out:
        return None

    parts = [p.strip() for p in out[0].split(",")]
    gpu = Gpu(name=parts[0])
    if len(parts) > 1:
        try:
            gpu.total_vram_gb = round(float(parts[1]) / 1024, 1)
        except ValueError:
            pass
    if len(parts) > 2 and "." in parts[2]:
        try:
            major, minor = parts[2].split(".")
            gpu.compute_capability = (int(major), int(minor))
        except ValueError:
            pass
    return gpu


def detect_ram_gb() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    return 0.0


def largest_model_gb(cfg: dict) -> float:
    """Peak VRAM the configured profile needs, since stages run one at a time."""
    declared = [
        float(section.get("vram_gb", 0))
        for section in _model_sections(cfg)
    ]
    return max(declared) if declared else 0.0


def _model_sections(cfg: dict) -> list[dict]:
    sections: list[dict] = []
    htr = cfg.get("htr", {}) or {}
    for name in htr.get("engines", []):
        entry = htr.get(name)
        if isinstance(entry, dict):
            sections.append(entry)
    translate = cfg.get("translate", {}) or {}
    for key in ("draft", "check"):
        entry = translate.get(key)
        if isinstance(entry, dict):
            sections.append(entry)
    return sections


def _importable(module: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _endpoint_is_up(base_url: str, timeout: float = 2.0) -> bool:
    """Whether something answers at this endpoint's /models."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(
                f"{base_url.rstrip('/')}/models", timeout=timeout) as response:
            return 200 <= response.status < 500
    except urllib.error.HTTPError as exc:
        return exc.code < 500      # answered, even if it refused
    except Exception:
        return False


def readiness(cfg: dict) -> tuple[list[str], list[str]]:
    """Whether the software and weights each configured engine needs are here.

    Separate from the hardware check because these fail differently. A card
    too small refuses at load, loudly. A missing model file or an unstarted
    server produces *nothing*, page after page, and until the transcription
    stage learned to treat an all-blank reading as a failure, those pages were
    reported as transcribed.

    This is the check to run before photographing a book, because it is the
    one that answers "will tomorrow's run produce anything at all".
    """
    import os

    from .config import PROJECT_ROOT

    notes: list[str] = []
    problems: list[str] = []

    htr = cfg.get("htr", {}) or {}
    for name in htr.get("engines", []) or []:
        settings = htr.get(name, {}) or {}
        kind = settings.get("type", name)

        if kind == "replay":
            # The trap this check exists for. A replay engine returns a
            # recorded file regardless of what is on the page, so a book
            # configured this way "transcribes" every page as the fixture and
            # looks perfect doing it.
            problems.append(
                f"engine {name!r} is set to replay {settings.get('source')!r}. "
                "That returns recorded text whatever the photograph shows. It "
                "is for testing without a GPU, never for a real book."
            )
            continue

        if kind == "kraken":
            if not _importable("kraken"):
                problems.append(
                    "engine 'kraken' needs the kraken package, which is not "
                    "installed. Run: pip install -e '.[htr]'"
                )
            base = settings.get("base_model")
            found = [path for path in (settings.get("finetuned_model"), base)
                     if path and (PROJECT_ROOT / path).exists()]
            if found:
                notes.append(f"kraken model present: {found[0]}")
            else:
                problems.append(
                    f"no kraken model on disk (expected {base}). "
                    "Run `make fetch-models` to download it."
                )

        elif kind == "vlm":
            if not _importable("openai"):
                problems.append(
                    "engine 'vlm' needs the openai package to reach the vision "
                    "server, and it is not installed. Run: pip install -e '.[htr]'"
                )
            base_url = settings.get("base_url", "")
            if base_url and not _endpoint_is_up(base_url):
                problems.append(
                    f"nothing is answering at {base_url}, so engine 'vlm' would "
                    "read no lines. Start the vision server before a run."
                )
            elif base_url:
                notes.append(f"vision server answering at {base_url}")

        elif kind == "api":
            key_env = settings.get("api_key_env", "")
            if key_env and not os.environ.get(key_env):
                notes.append(
                    f"{key_env} is not set, so the remote tiebreak engine is "
                    "off. Lines the two local engines dispute stay unresolved "
                    "for you rather than being decided."
                )

    for stage in ("draft", "check"):
        settings = (cfg.get("translate", {}) or {}).get(stage, {}) or {}
        key_env = settings.get("api_key_env", "")
        if key_env and not os.environ.get(key_env):
            problems.append(
                f"translation stage {stage!r} needs {key_env}, which is not set. "
                "Export it before running `make translate`."
            )

    return notes, problems


def check(cfg: dict) -> Report:
    """Compare the configured profile against the machine it will run on."""
    report = Report(gpu=detect_gpu(), ram_gb=detect_ram_gb())
    needed = largest_model_gb(cfg)

    if report.gpu is None:
        report.notes.append(
            "No NVIDIA GPU detected. Everything through adjudication still runs "
            "on CPU, slowly; the vision engine and local translation do not."
        )
    else:
        gpu = report.gpu
        report.notes.append(
            f"{gpu.name}, {gpu.total_vram_gb} GB"
            + (f", compute {gpu.compute_capability[0]}.{gpu.compute_capability[1]}"
               if gpu.compute_capability else "")
        )

        # Leave room for the CUDA context, activations and KV cache.
        usable = gpu.total_vram_gb * 0.85
        if needed and needed > usable:
            report.problems.append(
                f"the largest configured model needs about {needed} GB but only "
                f"~{usable:.1f} GB is usable on this card. Switch to "
                f"config/lite.yaml or pick smaller models."
            )
        elif needed:
            report.notes.append(
                f"largest model {needed} GB against ~{usable:.1f} GB usable: fits"
            )

        if not gpu.supports_bf16:
            # Only a problem if the config has not already handled it. The lite
            # profile sets float16 for exactly this case, so flagging it there
            # would be telling the user to fix something already fixed.
            # Only models served over an endpoint go through vLLM and pick a
            # dtype. Kraken loads its own weights in-process and has no such
            # setting, so demanding one of it would be a permanent false alarm.
            unhandled = [
                section for section in _model_sections(cfg)
                if section.get("base_url")
                and float(section.get("vram_gb", 0)) > 0
                and section.get("dtype") not in ("float16", "fp16", "half")
            ]
            if unhandled:
                report.problems.append(
                    "this card has no bfloat16 (needs compute 8.0+) and "
                    f"{len(unhandled)} model(s) do not set dtype. vLLM defaults "
                    "to bf16 and crashes *after* loading the weights. Add "
                    "dtype: float16, as config/lite.yaml does."
                )
            else:
                report.notes.append(
                    "no bfloat16 on this card, and the profile already sets "
                    "dtype: float16. Nothing to do."
                )
        if not gpu.supports_int4_tensor_cores:
            report.notes.append(
                "no int4 tensor cores (needs compute 7.5+), so AWQ will be slow. "
                "Prefer GGUF via llama.cpp on this card."
            )

    if report.ram_gb and report.ram_gb < 15:
        report.problems.append(
            f"{report.ram_gb} GB of system RAM is not enough to load a quantized "
            "model alongside the image pipeline. 16 GB is the working minimum."
        )
    elif 15 <= report.ram_gb < 24:
        report.notes.append(
            f"{report.ram_gb} GB RAM is enough for the lite profile. More would "
            "only matter for running a 30B model split across GPU and CPU."
        )

    return report


def format_report(report: Report) -> str:
    lines = ["Hardware check", "=" * 14]
    lines.extend(f"  {note}" for note in report.notes)
    if report.problems:
        lines.append("")
        lines.extend(f"  PROBLEM: {problem}" for problem in report.problems)
    else:
        lines.append("")
        lines.append("  No problems found.")
    return "\n".join(lines)


def format_readiness(notes: list[str], problems: list[str]) -> str:
    """Kept separate from the hardware report because they answer different
    questions. A card too small is a permanent fact about this machine; a
    model not downloaded is a thing to go and do."""
    lines = ["", "Models and services", "=" * 19]
    lines.extend(f"  {note}" for note in notes)
    if problems:
        lines.append("")
        lines.extend(f"  MISSING: {problem}" for problem in problems)
        lines.append("")
        lines.append("  Until these are resolved a run produces no text. "
                     "Nothing will be written and nothing will be lost.")
    else:
        lines.append("")
        lines.append("  Everything the configured engines need is here.")
    return "\n".join(lines)
