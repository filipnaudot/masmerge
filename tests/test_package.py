import importlib
import unittest


class PackageTests(unittest.TestCase):
    def test_package_imports(self) -> None:
        package = importlib.import_module("masmerge")
        self.assertEqual(package.__name__, "masmerge")


if __name__ == "__main__":
    unittest.main()
