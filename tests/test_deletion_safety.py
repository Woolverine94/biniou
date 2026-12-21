"""Regression tests for confined model/config deletion (issue #82)."""

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
RESSOURCES = REPO_ROOT / "ressources"
# Allow tools.py to use its top-level ``path_safety`` fallback import.
sys.path.insert(0, str(RESSOURCES))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class StubModule(types.ModuleType):
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


path_safety = load_module("path_safety", RESSOURCES / "path_safety.py")
# tools.py imports heavy UI/ML packages that deletion does not need.
for stub_name in ("gradio", "requests", "torch", "tqdm"):
    sys.modules.setdefault(stub_name, StubModule(stub_name))
tools = load_module("biniou_tools", RESSOURCES / "tools.py")

MANAGERS = (
    tools.biniouModelsManager,
    tools.biniouLoraModelsManager,
    tools.biniouTextinvModelsManager,
)


def entry(path):
    """Format a path the way the model listers do: ``path:size``."""
    return f"{path}:1.0 Mo"


class ModelDeleterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models = self.root / "models"
        self.models.mkdir()

    def make_dir(self, path):
        path.mkdir(parents=True)
        (path / "weights.bin").write_bytes(b"x")
        return path

    def test_deletes_entry_inside_models_directory(self):
        for manager_class in MANAGERS:
            with self.subTest(manager=manager_class.__name__):
                target = self.make_dir(self.models / manager_class.__name__)
                manager = manager_class(str(self.models))
                manager.modelsdeleter([entry(target)])
                self.assertFalse(target.exists())

    def test_refuses_entry_outside_models_directory(self):
        for manager_class in MANAGERS:
            with self.subTest(manager=manager_class.__name__):
                outside = self.make_dir(self.root / f"outside-{manager_class.__name__}")
                manager = manager_class(str(self.models))
                manager.modelsdeleter([entry(outside)])
                self.assertTrue((outside / "weights.bin").exists())

    def test_refuses_models_directory_itself(self):
        manager = tools.biniouModelsManager(str(self.models))
        manager.modelsdeleter([entry(self.models)])
        self.assertTrue(self.models.is_dir())

    def test_refuses_parent_traversal(self):
        outside = self.make_dir(self.root / "outside")
        manager = tools.biniouModelsManager(str(self.models))
        manager.modelsdeleter([entry(self.models / ".." / "outside")])
        self.assertTrue((outside / "weights.bin").exists())

    def test_refuses_sibling_with_shared_prefix(self):
        sibling = self.make_dir(self.root / "models_evil")
        manager = tools.biniouModelsManager(str(self.models))
        manager.modelsdeleter([entry(sibling)])
        self.assertTrue((sibling / "weights.bin").exists())

    def test_refuses_symlink_escaping_models_directory(self):
        outside = self.make_dir(self.root / "outside")
        link = self.models / "linked-model"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not available")
        manager = tools.biniouModelsManager(str(self.models))
        manager.modelsdeleter([entry(link)])
        self.assertTrue((outside / "weights.bin").exists())
        self.assertTrue(link.is_symlink())

    def test_deletes_hugging_face_cache_entry(self):
        home = self.root / "home"
        cached = self.make_dir(home / ".cache" / "huggingface" / "hub" / "model-x")
        with mock.patch.dict(os.environ, {"HOME": str(home), "USERPROFILE": str(home)}):
            manager = tools.biniouModelsManager(str(self.models))
            manager.modelsdeleter([entry(cached)])
        self.assertFalse(cached.exists())

    def test_empty_selection_is_a_no_op(self):
        manager = tools.biniouModelsManager(str(self.models))
        manager.modelsdeleter([])
        manager.modelsdeleter(None)
        self.assertTrue(self.models.is_dir())


class ResolveChildFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.ini = self.root / ".ini"
        self.ini.mkdir()

    def test_plain_file_name_is_allowed(self):
        result = path_safety.resolve_child_file(self.ini, "auth.cfg")
        self.assertEqual(result, (self.ini / "auth.cfg").resolve())

    def test_traversal_and_separators_are_rejected(self):
        for name in ("../auth.cfg", "..\\auth.cfg", "sub/auth.cfg", "/tmp/auth.cfg", "", ".", ".."):
            with self.subTest(name=name):
                self.assertIsNone(path_safety.resolve_child_file(self.ini, name))

    def test_symlink_leaving_directory_is_rejected(self):
        outside = self.root / "outside.cfg"
        outside.write_text("secret")
        link = self.ini / "auth.cfg"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks not available")
        self.assertIsNone(path_safety.resolve_child_file(self.ini, "auth.cfg"))
        self.assertEqual(outside.read_text(), "secret")


if __name__ == "__main__":
    unittest.main()
