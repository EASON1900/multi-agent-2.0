import os
import re
import yaml
from utils.path_tool import get_abs_path


def _resolve_env(raw: str) -> str:
    for var in re.findall(r'\$\{(\w+)\}', raw):
        raw = raw.replace(f'${{{var}}}', os.getenv(var, ''))
    return raw


def _load_yaml(filepath: str) -> dict:
    if not os.path.exists(filepath):
        return {}
    with open(filepath, "r", encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.FullLoader) or {}


def log_rag_config(config_path: str | None = None) -> dict:
    path = config_path or get_abs_path("config/rag.yml")
    return _load_yaml(path)


def log_chroma_config(config_path: str | None = None) -> dict:
    path = config_path or get_abs_path("config/chroma.yml")
    return _load_yaml(path)


def log_prompts_config(config_path: str | None = None) -> dict:
    path = config_path or get_abs_path("config/prompts.yml")
    return _load_yaml(path)


def log_agent_config(config_path: str | None = None) -> dict:
    path = config_path or get_abs_path("config/agent.yml")
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        raw = _resolve_env(f.read())
        return yaml.load(raw, Loader=yaml.FullLoader) or {}


rag_conf = log_rag_config()
chroma_conf = log_chroma_config()
prompts_conf = log_prompts_config()
agent_conf = log_agent_config()
