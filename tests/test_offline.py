"""Tests for parsing and chunking."""

import importlib.util
import sys
import types
from pathlib import Path


def test_prepare_loads_pdf_in_markdown_mode(monkeypatch):
    loaded_docs = [object()]
    loader_instances = []

    class FakeLoader:
        def __init__(self, *, file_path, mode):
            self.file_path = file_path
            self.mode = mode
            loader_instances.append(self)

        def load(self):
            return loaded_docs

    fake_package = types.ModuleType("langchain_pymupdf_layout")
    fake_package.PyMuPDFLayoutLoader = FakeLoader
    monkeypatch.setitem(sys.modules, "langchain_pymupdf_layout", fake_package)

    importlib.import_module("chatbot")

    module_name = "chatbot.offline.prepare"
    prepare_path = Path(__file__).parents[1] / "src" / "chatbot" / "offline" / "prepare.py"
    spec = importlib.util.spec_from_file_location(module_name, prepare_path)
    assert spec is not None
    assert spec.loader is not None
    prepare = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, prepare)
    spec.loader.exec_module(prepare)

    assert len(loader_instances) == 1
    assert loader_instances[0].file_path == "data/constitution_1973.pdf"
    assert loader_instances[0].mode == "markdown"
    assert prepare.docs is loaded_docs
