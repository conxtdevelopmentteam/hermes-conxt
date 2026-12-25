"""Offline contract tests for the Hermes credential setup surface."""
from __future__ import annotations

import ast
from pathlib import Path
import unittest

import yaml

ROOT = Path(__file__).resolve().parent.parent


class ManifestContractTests(unittest.TestCase):
    def setUp(self):
        self.manifest = yaml.safe_load((ROOT / "plugin.yaml").read_text(encoding="utf-8"))
        self.source = ast.parse((ROOT / "__init__.py").read_text(encoding="utf-8"))

    def test_required_secret_has_one_matching_namespace(self):
        required = self.manifest["requires_env"]
        self.assertEqual(len(required), 1)
        self.assertEqual(required[0]["name"], "CONXT_API_KEY")
        self.assertIs(required[0]["secret"], True)
        field = self.manifest["config_schema"]["api_key"]
        self.assertEqual(field["type"], "secret")
        self.assertEqual(field["env"], required[0]["name"])
        self.assertIs(field["required"], True)
        self.assertNotIn("default", field)
        self.assertNotIn("value", field)
        self.assertEqual(required[0]["url"], "https://conxt.dev/connect-ide")

    def test_version_agrees_with_runtime(self):
        assignment = next(node for node in self.source.body if isinstance(node, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == "VERSION" for t in node.targets))
        self.assertEqual(self.manifest["version"], ast.literal_eval(assignment.value))

    def test_declared_tools_match_provider_schemas(self):
        assignment = next(node for node in self.source.body if isinstance(node, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == "TOOL_SCHEMAS" for t in node.targets))
        names = [ast.literal_eval(call.args[0]) for call in assignment.value.elts]
        self.assertCountEqual(self.manifest["provides_tools"], names)

    def test_scoped_secret_and_setup_url(self):
        provider = next(node for node in self.source.body if isinstance(node, ast.ClassDef)
                        and node.name == "ConxtMemoryProvider")
        methods = {node.name: node for node in provider.body if isinstance(node, ast.FunctionDef)}
        schema = ast.literal_eval(methods["get_config_schema"].body[0].value)
        self.assertEqual(schema[0]["env_var"], self.manifest["config_schema"]["api_key"]["env"])
        self.assertTrue(schema[0]["secret"])
        self.assertEqual(schema[0]["url"], self.manifest["requires_env"][0]["url"])
        calls = [node for node in ast.walk(methods["is_available"]) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == "get_secret"]
        self.assertEqual(ast.literal_eval(calls[0].args[0]), "CONXT_API_KEY")


if __name__ == "__main__":
    unittest.main()
