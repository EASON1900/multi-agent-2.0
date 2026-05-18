"""
长期记忆 — 基于 Chroma 的向量检索 + DashScope 真嵌入
支持 MD5 增量加载，txt/pdf 双格式知识库导入。
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_core.documents import Document

from model.factory import embed_model


class LongTermMemory:
    """长期记忆：基于 Chroma 的向量检索，支持语义相似度搜索。"""

    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        collection_name: str = "robot_vacuum",
        chunk_size: int = 200,
        chunk_overlap: int = 20,
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self._spliter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", "!", "?", "。", "！", "？", " ", ""],
            length_function=len,
        )

        self._vector_store = Chroma(
            collection_name=collection_name,
            embedding_function=embed_model,
            persist_directory=persist_directory,
        )

    def _get_md5_store_path(self) -> str:
        return os.path.join(self.persist_directory, "loaded_files.md5")

    def _check_md5_loaded(self, md5_hex: str) -> bool:
        md5_path = self._get_md5_store_path()
        if not os.path.exists(md5_path):
            return False
        with open(md5_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip() == md5_hex:
                    return True
        return False

    def _save_md5(self, md5_hex: str) -> None:
        md5_path = self._get_md5_store_path()
        with open(md5_path, "a", encoding="utf-8") as f:
            f.write(md5_hex + "\n")

    @staticmethod
    def _file_md5(filepath: str) -> str:
        md5_obj = hashlib.md5()
        with open(filepath, "rb") as f:
            while chunk := f.read(4096):
                md5_obj.update(chunk)
        return md5_obj.hexdigest()

    def load_document(self, data_dir: str = "data") -> int:
        """从目录批量加载知识库文档，MD5 去重增量导入。"""
        data_path = Path(data_dir)
        if not data_path.exists():
            return 0

        allowed_exts = (".txt", ".pdf")
        count = 0

        for file_path in data_path.rglob("*"):
            if file_path.suffix not in allowed_exts:
                continue

            md5_hex = self._file_md5(str(file_path))
            if self._check_md5_loaded(md5_hex):
                continue

            try:
                if file_path.suffix == ".txt":
                    documents = TextLoader(str(file_path), encoding="utf-8").load()
                elif file_path.suffix == ".pdf":
                    documents = PyPDFLoader(str(file_path)).load()
                else:
                    continue

                if not documents:
                    continue

                split_docs = self._spliter.split_documents(documents)
                if not split_docs:
                    continue

                self._vector_store.add_documents(split_docs)
                self._save_md5(md5_hex)
                count += len(split_docs)
            except Exception:
                continue

        return count

    def add_document(self, content: str, source: str = "", metadata: dict | None = None) -> str:
        """添加单条文档到向量库。"""
        doc_id = hashlib.md5(content.encode()).hexdigest()[:12]
        meta = metadata or {}
        meta["source"] = source
        meta["doc_id"] = doc_id

        doc = Document(page_content=content, metadata=meta)
        split_docs = self._spliter.split_documents([doc])
        self._vector_store.add_documents(split_docs)
        return doc_id

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """语义相似度检索。"""
        docs = self._vector_store.similarity_search(query, k=top_k)
        results = []
        for doc in docs:
            results.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source", ""),
                "metadata": doc.metadata,
            })
        return results

    def get_retriever(self, k: int = 3):
        """获取 LangChain retriever 接口。"""
        return self._vector_store.as_retriever(search_kwargs={"k": k})
