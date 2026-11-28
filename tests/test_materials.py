from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from materials import MaterialCatalog


class CatalogTests(unittest.TestCase):
    def test_initialization_and_persistent_deletion(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "materials.json"
            catalog = MaterialCatalog(path)
            initial = catalog.list()
            self.assertEqual(len(initial), 12)
            self.assertEqual({m.modulus for m in initial if m.id in
                              {"S10C", "S20C", "S25C", "S35C", "S45C", "S50C", "S55C"}}, {205_000})
            added = catalog.add(" 試作材 ", 123_000, "試験値")
            self.assertEqual(MaterialCatalog(path).list()[-1], added)
            self.assertEqual(added.name, "試作材")
            self.assertTrue(catalog.delete("S45C"))
            self.assertFalse(catalog.delete("S45C"))
            self.assertNotIn("S45C", {m.id for m in MaterialCatalog(path).list()})
            for material in catalog.list():
                catalog.delete(material.id)
            self.assertEqual(MaterialCatalog(path).list(), [])

    def test_validation_and_concurrent_updates(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "materials.json"
            catalog = MaterialCatalog(path)
            for name, modulus in ((" ", 133), ("invalid", 0), ("invalid", float("inf"))):
                with self.assertRaises(ValueError):
                    catalog.add(name, modulus)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda n: MaterialCatalog(path).add(f"追加材 {n}", 100_000), range(12)))
            self.assertEqual(len(catalog.list()), 24)
            with self.assertRaises(ValueError):
                catalog.add("追加材 0", 100_000)
