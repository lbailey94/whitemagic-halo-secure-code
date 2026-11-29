#!/usr/bin/env python3
"""CPU-safe loader for real `whitecircle/halo` environment, scorer, and config modules.

When running inside the full Halo training image (where `torch`, `trl`, `ray`, etc. are installed),
this simply adds the Halo repository to `sys.path` if needed and imports `halo` directly.

When running on a local CPU workstation for contract tests, YAML schema checks, and environment
benchmarks without GPU wheels installed, it imports `transformers` first (so Hugging Face cleanly
records `torch` as unavailable) and registers a narrow `MetaPathFinder` for GPU-only packages
before exposing `halo` as a package rooted at the real clone.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any


def resolve_halo_repo(halo_repo: Path | str | None = None) -> Path:
    """Locate the local `whitecircle/halo` checkout without hardcoded user home paths."""
    candidates: list[Path] = []
    if halo_repo is not None:
        candidates.append(Path(halo_repo).expanduser())
    env_path = os.environ.get("HALO_REPO_PATH")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    here = Path(__file__).resolve()
    # Standard WhiteMagic SharedWorkspace layout + sibling checkout fallback
    if len(here.parents) > 3:
        candidates.append(here.parents[3] / "external_benchmarks" / "repos" / "halo")
    candidates.extend(
        [
            here.parent / "halo",
            Path.cwd() / "halo",
        ]
    )
    for cand in candidates:
        if (cand / "halo" / "environments" / "registry.py").is_file():
            return cand.resolve()
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate whitecircle/halo checkout. Set HALO_REPO_PATH. Checked: {searched}"
    )


def _noop_decorator(*args: Any, **kwargs: Any) -> Any:
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn


class _AutoType(type):
    def __getattr__(cls, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _AutoType(name, (), {"__call__": lambda *a, **k: _noop_decorator(*a, **k)})


class _AutoModule(types.ModuleType):
    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _AutoType(name, (), {})


class _CpuOnlyDependencyStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Lightweight import stub ONLY for heavy GPU/cloud packages absent on a CPU host."""

    STUB_TOP_PACKAGES = frozenset(
        {
            "torch",
            "openai",
            "ddgs",
            "truss",
            "modal",
            "trl",
            "ray",
            "triton",
            "datasets",
            "accelerate",
            "peft",
            "ruamel",
            "mcp",
            "backoff",
        }
    )
    STUB_EXACT_PREFIXES = ("transformers.models.inkling2",)

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        top = fullname.split(".", 1)[0]
        if top in self.STUB_TOP_PACKAGES or any(
            fullname == prefix or fullname.startswith(prefix + ".") for prefix in self.STUB_EXACT_PREFIXES
        ):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        mod = _AutoModule(spec.name)
        mod.__path__ = []
        if spec.name == "openai.types.chat":
            from pydantic import BaseModel

            class ChatCompletionMessageToolCall(BaseModel):
                id: str = ""
                type: str = "function"
                function: dict[str, Any] = {}

            mod.ChatCompletionMessageToolCall = ChatCompletionMessageToolCall
        elif spec.name == "torch.distributed":
            mod.is_available = lambda: False
            mod.is_initialized = lambda: False
        elif spec.name == "torch":
            mod.__version__ = "2.7.0+cpu-contract"
            mod.set_num_threads = lambda n: None
            mod.bfloat16 = "bfloat16"
            mod.float16 = "float16"
            mod.float32 = "float32"
            mod.float8_e4m3fn = "float8_e4m3fn"
            mod.finfo = lambda dt: types.SimpleNamespace(
                tiny=1.17549435e-38,
                max=448.0 if dt == "float8_e4m3fn" else 3.4028235e38,
                eps=1.1920929e-07,
            )
            mod.autograd = types.SimpleNamespace(Function=object)
            mod.nn = types.SimpleNamespace(Module=object)
            mod.library = types.SimpleNamespace(custom_op=_noop_decorator, register_fake=_noop_decorator)
        elif spec.name == "triton":
            mod.jit = _noop_decorator
            mod.autotune = _noop_decorator
            mod.heuristics = _noop_decorator
            mod.cdiv = lambda a, b: (a + b - 1) // b
        return mod

    def exec_module(self, module: types.ModuleType) -> None:
        return None


def ensure_halo_importable(halo_repo: Path | str | None = None, *, force_cpu_stub: bool = False) -> Path:
    """Ensure `halo.*` resolves to the real Halo repository cleanly on GPU or CPU hosts."""
    repo = resolve_halo_repo(halo_repo)
    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    if "halo" in sys.modules:
        return repo

    has_torch = (not force_cpu_stub) and (importlib.util.find_spec("torch") is not None)
    if has_torch and importlib.util.find_spec("trl") is not None:
        import halo  # noqa: F401

        return repo

    # Import transformers BEFORE installing torch stubs so transformers records torch as absent cleanly.
    import transformers  # noqa: F401
    from transformers import AutoTokenizer  # noqa: F401

    if not any(isinstance(f, _CpuOnlyDependencyStubFinder) for f in sys.meta_path):
        sys.meta_path.append(_CpuOnlyDependencyStubFinder())

    halo_pkg = types.ModuleType("halo")
    halo_pkg.__path__ = [str(repo / "halo")]
    halo_pkg.__package__ = "halo"
    halo_pkg.__spec__ = importlib.machinery.ModuleSpec("halo", None, is_package=True)
    sys.modules["halo"] = halo_pkg

    # Pre-register GPU/transformers-5.23 modeling module imported at config module load time.
    attn_stub = types.ModuleType("halo.models.attention.inkling2_relative_flex")
    attn_stub.INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"
    sys.modules["halo.models.attention.inkling2_relative_flex"] = attn_stub
    return repo
