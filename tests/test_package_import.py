"""Check plugin loading without putting its directory on sys.path."""

import subprocess
import sys
import unittest
from pathlib import Path


class TestPackageImport(unittest.TestCase):
    def test_isolated_plugin_registration(self):
        repo = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-I", "-c", """
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

repo = Path(sys.argv[1])
# ComfyUI already owns the top-level 'nodes' module when it loads plugins.
sys.modules['nodes'] = ModuleType('nodes')
spec = importlib.util.spec_from_file_location(
    'prefixstream_plugin', repo / '__init__.py',
    submodule_search_locations=[str(repo)])
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
for name in ('MiniMaxPrefixCacheConfig', 'MiniMaxPrefixCacheApplier',
             'MiniMaxTrimPrefix', 'MiniMaxClipBinLineageDecode'):
    node = plugin.NODE_CLASS_MAPPINGS[name]
    assert node.INPUT_TYPES(), name
    assert callable(getattr(node, node.FUNCTION)), name
assert 'pipeline' not in sys.modules
print('Plugin registration passed')
""", str(repo)],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
