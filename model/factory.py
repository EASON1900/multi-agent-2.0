"""
模型工厂 — 通义千问 + DashScope Embeddings
"""
from __future__ import annotations

import os
from dotenv import load_dotenv

from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings

load_dotenv()

chat_model = ChatTongyi(
    model=os.getenv("TONGYI_MODEL_NAME", "qwen-plus"),
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
    max_tokens=int(os.getenv("TONGYI_MAX_TOKENS", "2048")),
)

embed_model = DashScopeEmbeddings(
    model=os.getenv("EMBEDDING_MODEL_NAME", "text-embedding-v2"),
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
)
