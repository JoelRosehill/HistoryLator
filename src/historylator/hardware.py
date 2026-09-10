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
