"""Save and restore analysis inputs independently of the material catalog."""

import json
from dataclasses import asdict

from beam import BeamCase, PointLoad, Section, Shape, Support, UniformLoad


def dump_case(case: BeamCase) -> str:
    return json.dumps({"version": 1, **asdict(case)}, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def load_case(data: bytes) -> BeamCase:
    document = json.loads(data)
    if not isinstance(document, dict) or document.get("version") != 1:
        raise ValueError("対応する解析条件ファイル（バージョン1）を選んでください。")
    shape = document["section"]
    return BeamCase(
        length=document["length"],
        support=Support(document["support"]),
        section=Section(Shape(shape["shape"]), shape["width"], shape["height"]),
        material_name=document["material_name"],
        modulus=document["modulus"],
        points=tuple(PointLoad(**item) for item in document["points"]),
        uniforms=tuple(UniformLoad(**item) for item in document["uniforms"]),
    )
