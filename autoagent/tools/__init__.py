"""Plugin tool framework: @tool decorator, automatic JSON schema generation, registry, and dynamic loading."""

from __future__ import annotations

import importlib.util
import inspect
import logging
import re
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Union, get_args, get_origin, get_type_hints

from autoagent.config import AppConfig
from autoagent.safety import AuditLogger, SafetyPolicy
from autoagent.schemas import ToolResult

logger = logging.getLogger(__name__)


@dataclass
class ToolContext:
    """Runtime execution context injected into tools that declare a `ctx: ToolContext` parameter."""

    config: AppConfig
    safety: SafetyPolicy
    workspace_root: Path
    task_id: str = "interactive"
    audit_logger: AuditLogger | None = None
    approval_callback: Callable[[str, str, str], bool] | None = None
    router: Any = None
    files_changed: list[str] = field(default_factory=list)
    non_interactive: bool = False
    task_prompt: str = ""
    initial_checksum_manifest: dict[str, str] = field(default_factory=dict)
    last_approval_status: str = ""
    last_approval_decided_by: str = ""
    denied_pkg_install: bool = False

    def request_approval(self, action_type: str, action_detail: str, reason: str) -> bool:
        """Request approval for a sensitive action. Fails safe (returns False) if no handler is configured."""
        self.last_approval_status = ""
        self.last_approval_decided_by = ""
        if self.audit_logger:
            self.audit_logger.log(
                {
                    "event": "approval_requested",
                    "action_type": action_type,
                    "action_detail": action_detail,
                    "reason": reason,
                }
            )
        if self.approval_callback is None:
            approved = False
            status = "denied"
            decided_by = "no_handler"
        else:
            approved = bool(self.approval_callback(action_type, action_detail, reason))
            status = str(getattr(self.approval_callback, "last_status", "") or ("approved" if approved else "denied"))
            decided_by = str(getattr(self.approval_callback, "last_decided_by", "") or "")
        self.last_approval_status = status
        self.last_approval_decided_by = decided_by
        if self.audit_logger:
            self.audit_logger.log(
                {
                    "event": "approval_resolved",
                    "action_type": action_type,
                    "action_detail": action_detail,
                    "approved": approved,
                    "status": status,
                    "decided_by": decided_by,
                }
            )
        return approved

    def record_file_changed(self, path: Path) -> None:
        try:
            rel = str(path.resolve().relative_to(self.workspace_root.resolve()))
        except ValueError:
            rel = str(path)
        if rel not in self.files_changed:
            self.files_changed.append(rel)


@dataclass
class ToolSpec:
    name: str
    description: str
    func: Callable[..., Any]
    parameters_schema: dict[str, Any]
    accepts_context: bool = False
    requires_approval: bool = False
    source: str = "builtin"

    def to_ollama_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


def _parse_docstring_args(docstring: str) -> tuple[str, dict[str, str]]:
    """Extract summary and Google-style Args descriptions from a function docstring."""
    if not docstring:
        return "", {}
    lines = inspect.cleandoc(docstring).splitlines()
    summary_lines: list[str] = []
    arg_docs: dict[str, str] = {}
    in_args = False
    current_arg: str | None = None

    for line in lines:
        stripped = line.strip()
        if stripped in ("Args:", "Arguments:", "Parameters:"):
            in_args = True
            current_arg = None
            continue
        if stripped in ("Returns:", "Raises:", "Example:", "Examples:", "Note:", "Notes:"):
            in_args = False
            current_arg = None
            continue
        if not in_args:
            summary_lines.append(line)
        else:
            m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\([^)]*\))?:\s*(.*)$", stripped)
            if m:
                current_arg = m.group(1)
                arg_docs[current_arg] = m.group(2).strip()
            elif current_arg and stripped:
                arg_docs[current_arg] = (arg_docs[current_arg] + " " + stripped).strip()

    summary = "\n".join(summary_lines).strip()
    return summary, arg_docs


def _python_type_to_json_schema(annotation: Any) -> dict[str, Any]:
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {"type": "string"}
    if annotation is str:
        return {"type": "string"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is dict:
        return {"type": "object"}
    if annotation is list:
        return {"type": "array", "items": {"type": "string"}}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Literal:
        values = list(args)
        schema: dict[str, Any] = {"enum": values}
        if values and all(isinstance(v, str) for v in values):
            schema["type"] = "string"
        return schema

    if origin in (Union, types.UnionType):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _python_type_to_json_schema(non_none[0])
        return {"anyOf": [_python_type_to_json_schema(a) for a in non_none]}

    if origin in (list, tuple, set):
        item_type = args[0] if args else str
        return {"type": "array", "items": _python_type_to_json_schema(item_type)}

    if origin is dict:
        return {"type": "object"}

    return {"type": "string"}


def build_tool_spec(
    func: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
    source: str = "builtin",
) -> ToolSpec:
    sig = inspect.signature(func)
    try:
        hints = get_type_hints(func)
    except Exception:
        hints = {}

    doc_summary, arg_docs = _parse_docstring_args(func.__doc__ or "")
    tool_name = name or func.__name__
    tool_desc = description or doc_summary or f"Tool {tool_name}"

    properties: dict[str, Any] = {}
    required: list[str] = []
    accepts_context = False

    for param_name, param in sig.parameters.items():
        hint = hints.get(param_name, param.annotation)
        if param_name == "ctx" or hint is ToolContext:
            accepts_context = True
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue

        prop = _python_type_to_json_schema(hint)
        if param_name in arg_docs:
            prop["description"] = arg_docs[param_name]
        if param.default is not inspect.Parameter.empty and param.default is not None:
            prop["default"] = param.default
        properties[param_name] = prop

        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "required": required,
    }
    return ToolSpec(
        name=tool_name,
        description=tool_desc,
        func=func,
        parameters_schema=parameters_schema,
        accepts_context=accepts_context,
        requires_approval=requires_approval,
        source=source,
    )


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
) -> Any:
    """Decorator marking a function as an autoagent tool with auto-generated JSON schema."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        spec = build_tool_spec(
            fn,
            name=name,
            description=description,
            requires_approval=requires_approval,
        )
        setattr(fn, "__autoagent_tool__", spec)
        return fn

    if func is not None:
        return decorator(func)
    return decorator


class ToolRegistry:
    """Holds registered tools, converts them to Ollama tool schemas, and executes them safely."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, func: Callable[..., Any], *, source: str | None = None) -> ToolSpec:
        spec: ToolSpec | None = getattr(func, "__autoagent_tool__", None)
        if spec is None:
            spec = build_tool_spec(func, source=source or "builtin")
        elif source is not None:
            spec = ToolSpec(
                name=spec.name,
                description=spec.description,
                func=spec.func,
                parameters_schema=spec.parameters_schema,
                accepts_context=spec.accepts_context,
                requires_approval=spec.requires_approval,
                source=source,
            )
        self._tools[spec.name] = spec
        return spec

    def register_spec(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools.keys())

    def all_specs(self) -> list[ToolSpec]:
        return [self._tools[k] for k in self.names()]

    def to_ollama_tools(self) -> list[dict[str, Any]]:
        return [spec.to_ollama_schema() for spec in self.all_specs()]

    def load_module_tools(self, module: Any, source: str = "builtin") -> list[str]:
        loaded: list[str] = []
        for _, obj in inspect.getmembers(module):
            if callable(obj) and hasattr(obj, "__autoagent_tool__"):
                spec = self.register(obj, source=source)
                loaded.append(spec.name)
        return loaded

    def load_from_directory(self, directory: Path) -> list[str]:
        """Dynamically discover and register @tool functions from Python files in a directory."""
        loaded: list[str] = []
        if not directory.exists() or not directory.is_dir():
            return loaded
        for py_file in sorted(directory.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            mod_name = f"autoagent_dynamic_tool_{py_file.stem}"
            try:
                spec = importlib.util.spec_from_file_location(mod_name, py_file)
                if spec is None or spec.loader is None:
                    continue
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                names = self.load_module_tools(module, source=f"dynamic:{py_file.name}")
                loaded.extend(names)
            except Exception as exc:
                logger.warning("Failed to load dynamic tool module %s: %s", py_file, exc)
        return loaded

    def execute(self, name: str, arguments: dict[str, Any], ctx: ToolContext) -> ToolResult:
        spec = self._tools.get(name)
        if spec is None:
            res = ToolResult(tool_name=name, success=False, error=f"Unknown tool: '{name}'")
            if ctx.audit_logger:
                ctx.audit_logger.log(
                    {"event": "tool_call", "tool": name, "arguments": arguments, "success": False, "error": res.error}
                )
            return res

        if spec.requires_approval:
            approved = ctx.request_approval(
                action_type=f"tool:{name}",
                action_detail=f"{name}({arguments})",
                reason=f"Tool '{name}' is marked as requiring approval",
            )
            if not approved:
                res = ToolResult(
                    tool_name=name,
                    success=False,
                    error=f"Approval denied or timed out for tool '{name}'",
                )
                if ctx.audit_logger:
                    ctx.audit_logger.log(
                        {
                            "event": "tool_call",
                            "tool": name,
                            "arguments": arguments,
                            "success": False,
                            "error": res.error,
                        }
                    )
                return res

        kwargs = dict(arguments or {})
        if spec.accepts_context:
            kwargs["ctx"] = ctx

        # Drop unknown keys only if tool does not accept **kwargs? Better: return clear validation error.
        before_files = list(ctx.files_changed)
        try:
            raw_result = spec.func(**kwargs)
            if isinstance(raw_result, ToolResult):
                result = raw_result
            else:
                result = ToolResult(
                    tool_name=name,
                    success=True,
                    output=str(raw_result) if raw_result is not None else "",
                )
        except Exception as exc:
            result = ToolResult(
                tool_name=name,
                success=False,
                error=f"{type(exc).__name__}: {exc}",
            )

        new_files = [f for f in ctx.files_changed if f not in before_files]
        for f in new_files:
            if f not in result.files_changed:
                result.files_changed.append(f)

        if ctx.audit_logger:
            audit_entry: dict[str, Any] = {
                "event": "tool_call",
                "tool": name,
                "arguments": arguments,
                "success": result.success,
                "output_preview": result.output[:500],
                "error": result.error,
                "files_changed": result.files_changed,
            }
            if result.metadata:
                if "urls" in result.metadata:
                    audit_entry["urls"] = result.metadata["urls"]
                if "requested_url" in result.metadata:
                    audit_entry["requested_url"] = result.metadata["requested_url"]
                if "final_url" in result.metadata:
                    audit_entry["final_url"] = result.metadata["final_url"]
                if "source_summary" in result.metadata:
                    audit_entry["source_summary"] = result.metadata["source_summary"]
                if name == "fetch_url" and result.success:
                    full_text = str(result.metadata.get("full_text") or result.output or "")
                    if full_text:
                        pages_dir = ctx.audit_logger.log_path.parent / "fetched_pages"
                        pages_dir.mkdir(parents=True, exist_ok=True)
                        existing = list(pages_dir.glob("fetch_*.txt"))
                        page_path = pages_dir / f"fetch_{len(existing) + 1:03d}.txt"
                        page_path.write_text(full_text, encoding="utf-8")
                        audit_entry["fetched_text_path"] = str(page_path)
            ctx.audit_logger.log(audit_entry)
        return result


def build_default_registry(config: AppConfig | None = None, include_extended: bool = True) -> ToolRegistry:
    """Create a ToolRegistry preloaded with built-in tools and any dynamic tools from tools/."""
    from autoagent.tools import files as files_mod
    from autoagent.tools import python_exec as pyexec_mod
    from autoagent.tools import shell as shell_mod

    registry = ToolRegistry()
    registry.load_module_tools(shell_mod, source="builtin:shell")
    registry.load_module_tools(files_mod, source="builtin:files")
    registry.load_module_tools(pyexec_mod, source="builtin:python_exec")

    if include_extended:
        extended_mods = ["web", "browser"]
        if config is None or config.tools.enable_delegate_to_coder:
            extended_mods.append("coder")
        for mod_name in extended_mods:
            try:
                mod = importlib.import_module(f"autoagent.tools.{mod_name}")
                registry.load_module_tools(mod, source=f"builtin:{mod_name}")
            except ModuleNotFoundError:
                pass

    if config is not None:
        registry.load_from_directory(config.custom_tools_path)

    return registry
