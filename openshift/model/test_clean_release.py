import importlib.util
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("clean_release.py")
spec = importlib.util.spec_from_file_location("clean_release", SCRIPT)
clean = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clean)


class CleanReleaseTests(unittest.TestCase):
    def test_cache_metadata_omitted_without_mutating_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            target = root / "target"
            for component in ("target", "drafter"):
                data = source / component
                (data / ".cache" / "huggingface").mkdir(parents=True)
                (data / "config.json").write_text(component)
                (data / ".cache" / "huggingface" / "model.lock").touch()
            clean.copy_components(source, target)
            for component in ("target", "drafter"):
                self.assertFalse((target / component / ".cache").exists())
                self.assertTrue((source / component / ".cache").exists())
                self.assertEqual((target / component / "config.json").stat().st_ino,
                                 (source / component / "config.json").stat().st_ino)


if __name__ == "__main__":
    unittest.main()
