"""Configuration loading and validation for autoagent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator


class OllamaConfig(BaseModel):
    base_url: str = "http://127.0.0.1:11434"
    max_loaded_models: int = 1
    request_timeout_seconds: float = 180.0
    connect_timeout_seconds: float = 10.0
    max_retries: int = 3
    retry_backoff_seconds: float = 2.0
    keep_alive: str = "5m"
    embedding_model: str = "nomic-embed-text"

    @field_validator("base_url")
    @classmethod
    def normalize_base_url(cls, v: str) -> str:
        # Enforce 127.0.0.1 instead of localhost on Windows
        v = v.strip().rstrip("/")
        if "://localhost" in v:
            v = v.replace("://localhost", "://127.0.0.1")
        return v


class ModelsConfig(BaseModel):
    roles: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "planner": ["gpt-oss:120b-cloud", "nemotron-3-super:cloud", "qwen3:8b"],
            "critic": ["gpt-oss:120b-cloud", "nemotron-3-super:cloud", "qwen3:8b"],
            "executor": ["qwen3:8b", "gpt-oss:20b-cloud"],
            "coder": ["qwen2.5-coder:7b", "gpt-oss:120b-cloud"],
            "summarizer": ["gemma3:1b-it-qat"],
            "router": ["gemma3:1b-it-qat"],
        }
    )
    avoid_models: list[str] = Field(default_factory=lambda: ["gpt-oss:20b"])


class WorkspaceConfig(BaseModel):
    root: str = "./workspace"
    data_dir: str = "./data"
    custom_tools_dir: str = "./tools"
    isolate_per_task: bool = True


class BudgetsConfig(BaseModel):
    max_steps: int = 25
    max_time_seconds: float = 1200.0
    research_max_time_seconds: float = 1800.0
    max_tokens: int = 120_000
    research_max_tokens: int = 240_000
    max_replans: int = 3
    loop_detection_threshold: int = 3


class ContextConfig(BaseModel):
    max_history_tokens: int = 12_000
    keep_recent_messages: int = 6
    max_tool_output_chars: int = 4000


class SafetyConfig(BaseModel):
    shell_timeout_seconds: float = 60.0
    python_timeout_seconds: float = 60.0
    shell_allowlist: list[str] = Field(default_factory=list)
    shell_denylist_patterns: list[str] = Field(default_factory=list)
    approval_timeout_seconds: float = 300.0


class SchedulerConfig(BaseModel):
    poll_interval_seconds: float = 2.0
    concurrency: int = 1
    max_task_retries: int = 2


class ApprovalsConfig(BaseModel):
    mode: str = "auto"  # auto | cli | telegram | queue
    telegram_poll_interval_seconds: float = 2.0
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None


class DashboardConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765


class ToolsConfig(BaseModel):
    enable_delegate_to_coder: bool = True


class MCPServerConfig(BaseModel):
    transport: str = "stdio"  # stdio | sse
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    enabled: bool = True


class AppConfig(BaseModel):
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    budgets: BudgetsConfig = Field(default_factory=BudgetsConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    approvals: ApprovalsConfig = Field(default_factory=ApprovalsConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    mcp_servers: dict[str, MCPServerConfig] = Field(default_factory=dict)

    # Non-serialized runtime metadata
    base_dir: Path = Field(default_factory=Path.cwd, exclude=True)

    @property
    def workspace_path(self) -> Path:
        p = Path(self.workspace.root)
        return (p if p.is_absolute() else (self.base_dir / p)).resolve()

    def task_workspace_path(self, task_id: str) -> Path:
        """Return the sandbox directory for a given task (workspace/<task_id>/ when isolated)."""
        if self.workspace.isolate_per_task and task_id:
            return (self.workspace_path / task_id).resolve()
        return self.workspace_path

    @property
    def data_path(self) -> Path:
        p = Path(self.workspace.data_dir)
        return (p if p.is_absolute() else (self.base_dir / p)).resolve()

    @property
    def custom_tools_path(self) -> Path:
        p = Path(self.workspace.custom_tools_dir)
        return (p if p.is_absolute() else (self.base_dir / p)).resolve()

    @property
    def db_path(self) -> Path:
        return self.data_path / "autoagent.db"

    def ensure_dirs(self) -> None:
        self.workspace_path.mkdir(parents=True, exist_ok=True)
        self.data_path.mkdir(parents=True, exist_ok=True)
        (self.data_path / "tasks").mkdir(parents=True, exist_ok=True)


def find_config_file(explicit_path: str | Path | None = None) -> Path | None:
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        return p.resolve()

    env_path = os.environ.get("AUTOAGENT_CONFIG")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p.resolve()

    candidates = [
        Path.cwd() / "config.yaml",
        Path(__file__).resolve().parent.parent / "config.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg_path = find_config_file(path)
    raw_data: dict[str, Any] = {}
    base_dir = Path.cwd().resolve()

    if cfg_path is not None:
        base_dir = cfg_path.parent.resolve()
        with cfg_path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"Invalid YAML root in {cfg_path}: expected mapping")
            raw_data = loaded

    cfg = AppConfig.model_validate(raw_data)
    cfg.base_dir = base_dir

    # Environment variable overrides
    if env_url := os.environ.get("OLLAMA_BASE_URL"):
        cfg.ollama.base_url = OllamaConfig.normalize_base_url(env_url)
    if env_ws := os.environ.get("AUTOAGENT_WORKSPACE"):
        cfg.workspace.root = env_ws
    if env_data := os.environ.get("AUTOAGENT_DATA_DIR"):
        cfg.workspace.data_dir = env_data
    if env_tg_token := os.environ.get("TELEGRAM_BOT_TOKEN"):
        cfg.approvals.telegram_bot_token = env_tg_token
    if env_tg_chat := os.environ.get("TELEGRAM_CHAT_ID"):
        cfg.approvals.telegram_chat_id = env_tg_chat

    # Enforce single loaded local model setting in process environment
    os.environ["OLLAMA_MAX_LOADED_MODELS"] = str(cfg.ollama.max_loaded_models)
    return cfg
