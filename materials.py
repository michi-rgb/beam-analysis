"""A local, atomic JSON catalog shared by all app sessions."""

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from filelock import FileLock

from beam import positive


@dataclass(frozen=True)
class Material:
    id: str
    name: str
    modulus: float
    note: str = ""

    def __post_init__(self) -> None:
        if not self.id or not self.name.strip():
            raise ValueError("材料名を入力してください。")
        positive(self.modulus, "ヤング率")


JAEA = "https://www.jaea.go.jp/04/maisetsu/reference/pdf/JAEA-Technology-2023-021.pdf"
OXFORD = "https://academic.oup.com/view-large/431905449"
S45C = "https://fujiwarasangyo.jp/wp-content/uploads/2025/04/41672021f8fcf01a5ef7187fd1d89f46.pdf"
DEFAULTS = (
    Material("SS400", "一般構造用圧延鋼 SS400", 205_000, JAEA),
    *(Material(grade, f"機械構造用炭素鋼 {grade}", 205_000, f"炭素鋼の共通初期値。S45Cの参照資料 {S45C}")
      for grade in ("S10C", "S20C", "S25C", "S35C", "S45C", "S50C", "S55C")),
    Material("SUS304", "ステンレス鋼 SUS304", 193_000, OXFORD),
    Material("A5052-H34", "アルミニウム合金 A5052-H34", 70_300, OXFORD),
    Material("A6061-T6", "アルミニウム合金 A6061-T6", 68_900, OXFORD),
    Material("C10100", "無酸素銅 C10100", 115_000, OXFORD),
)


class MaterialCatalog:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(str(path) + ".lock", timeout=5)

    def _read(self) -> list[Material]:
        if not self.path.exists():
            self._write(DEFAULTS)
        return [Material(**item) for item in json.loads(self.path.read_text(encoding="utf-8"))]

    def _write(self, materials) -> None:
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, delete=False) as file:
                temporary = Path(file.name)
                json.dump([asdict(item) for item in materials], file, ensure_ascii=False, indent=2, allow_nan=False)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def list(self) -> list[Material]:
        with self.lock:
            return self._read()

    def add(self, name: str, modulus: float, note: str = "") -> Material:
        entry = Material(uuid4().hex, name.strip(), modulus, note.strip())
        with self.lock:
            materials = self._read()
            if any(item.name.casefold() == entry.name.casefold() for item in materials):
                raise ValueError("同じ名前の材料が既に登録されています。")
            self._write([*materials, entry])
        return entry

    def delete(self, material_id: str) -> bool:
        with self.lock:
            materials = self._read()
            remaining = [item for item in materials if item.id != material_id]
            if len(remaining) == len(materials):
                return False
            self._write(remaining)
            return True
