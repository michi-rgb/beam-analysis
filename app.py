"""Local Streamlit interface for beam analysis."""

import ntpath
import os
from pathlib import Path
from uuid import uuid4

import streamlit as st
from filelock import Timeout

from beam import BeamCase, PointLoad, Quantity, Section, Shape, Support, UniformLoad, solve
from case_file import dump_case, load_case
from charts import response, schematic
from materials import MaterialCatalog

SUPPORTS = {
    Support.CANTILEVER: "片持ち梁（左端固定）",
    Support.SIMPLE: "両端単純支持梁",
    Support.FIXED: "両端固定支持梁",
}
MEASURES = {
    Quantity.SHEAR: ("せん断力", "N"),
    Quantity.MOMENT: ("曲げモーメント", "N·mm"),
    Quantity.DEFLECTION: ("たわみ", "mm"),
}
DIRECT = "direct"
SAVED = "saved"


def reset_inputs(case):
    st.session_state.seed = case
    st.session_state.input_version = uuid4().hex
    st.session_state.point_rows = [(uuid4().hex, load) for load in case.points]
    st.session_state.uniform_rows = [(uuid4().hex, load) for load in case.uniforms]


def beam_inputs(materials):
    seed = st.session_state.seed
    key = st.session_state.input_version
    a, b = st.columns(2)
    support = a.selectbox("支持条件", list(SUPPORTS), index=list(SUPPORTS).index(seed.support),
                          format_func=SUPPORTS.get, key=key + "support")
    length = b.number_input("梁の長さ L [mm]", value=float(seed.length), format="%.9g", key=key + "length")

    c, d, e = st.columns(3)
    shape = c.selectbox("断面形状", list(Shape), index=list(Shape).index(seed.section.shape),
                        format_func={Shape.CIRCLE: "円柱（中実円断面）", Shape.RECTANGLE: "直方体（中実矩形断面）"}.get,
                        key=key + "shape")
    height = None
    if shape is Shape.CIRCLE:
        width = d.number_input("直径 d [mm]", value=float(seed.section.width), format="%.9g", key=key + "diameter")
    else:
        width = d.number_input("水平幅 b [mm]", value=float(seed.section.width), format="%.9g", key=key + "width")
        height = e.number_input("鉛直高さ h [mm]", value=float(seed.section.height or 40),
                                format="%.9g", key=key + "height")

    catalog = {item.id: item for item in materials}
    labels = {item.id: item.name for item in materials}
    labels[DIRECT] = "ヤング率を直接入力"
    use_snapshot = st.session_state.restored
    if use_snapshot:
        labels[SAVED] = f"{seed.material_name}（保存した解析条件）"
    previous = st.session_state.get(key + "material_choice")
    choices = list(labels)
    default = SAVED if use_snapshot else ("SS400" if "SS400" in catalog else choices[0])
    st.session_state.setdefault(key + "material_choice", default)
    if previous is not None and previous not in labels:
        st.session_state[key + "material_choice"] = DIRECT
    selected = st.selectbox("材料", choices, format_func=labels.get, key=key + "material_choice")
    if selected == DIRECT:
        name = "直接入力"
        modulus = st.number_input("ヤング率 E [MPa]", value=float(seed.modulus), format="%.9g", key=key + "modulus")
    elif selected == SAVED:
        name, modulus = seed.material_name, seed.modulus
    else:
        name, modulus = catalog[selected].name, catalog[selected].modulus
    if selected != DIRECT:
        st.caption(f"使用するヤング率 E = {modulus:,.9g} MPa（{modulus / 1000:,.9g} GPa）")
    return length, support, shape, width, height, name, modulus


def drop_row(state_key, row_id):
    st.session_state[state_key] = [entry for entry in st.session_state[state_key] if entry[0] != row_id]


def load_inputs(length):
    st.subheader("荷重")
    st.caption("下向きを正、上向きを負として入力します。位置はすべて梁の左端からの距離です。")
    points, uniforms = [], []
    with st.expander("集中荷重 P", expanded=True):
        if st.button("集中荷重を追加", key="add_point"):
            st.session_state.point_rows.append((uuid4().hex, PointLoad(max(length, 0.0) / 2, 1000)))
        for index, (row_id, load) in enumerate(st.session_state.point_rows, 1):
            a, b, c = st.columns([3, 3, 2], vertical_alignment="bottom")
            x = a.number_input(f"P{index} 位置 [mm]", value=float(load.x), format="%.9g", key=row_id + "x")
            force = b.number_input(f"P{index} 荷重 [N]", value=float(load.force), format="%.9g", key=row_id + "p")
            c.button(f"P{index} を削除", key=row_id + "remove", on_click=drop_row, args=("point_rows", row_id))
            points.append(PointLoad(x, force))
    with st.expander("等分布荷重 q", expanded=True):
        if st.button("等分布荷重を追加", key="add_uniform"):
            st.session_state.uniform_rows.append((uuid4().hex, UniformLoad(0, max(length, 0.0), 1)))
        for index, (row_id, load) in enumerate(st.session_state.uniform_rows, 1):
            a, b, c, d = st.columns([3, 3, 3, 2], vertical_alignment="bottom")
            start = a.number_input(f"q{index} 開始 [mm]", value=float(load.start), format="%.9g", key=row_id + "a")
            end = b.number_input(f"q{index} 終了 [mm]", value=float(load.end), format="%.9g", key=row_id + "b")
            intensity = c.number_input(f"q{index} 強度 [N/mm]", value=float(load.intensity), format="%.9g", key=row_id + "q")
            d.button(f"q{index} を削除", key=row_id + "remove", on_click=drop_row, args=("uniform_rows", row_id))
            uniforms.append(UniformLoad(start, end, intensity))
    return tuple(points), tuple(uniforms)


def display_result(result, current):
    case = result.case
    st.subheader("解析結果")
    if case != current:
        st.info("以下は前回の解析結果です。現在の入力で更新するには「解析する」を押してください。")
    st.caption(f"{SUPPORTS[case.support]} · L = {case.length:g} mm · {case.material_name} · E = {case.modulus:g} MPa"
               f" · I = {case.section.inertia:.6g} mm⁴")
    st.markdown("**支点反力**")
    reactions = []
    for reaction in result.reactions:
        reactions.append({
            "支点": "左端" if reaction.x == 0 else "右端",
            "位置 [mm]": f"{reaction.x:.6g}",
            "鉛直反力 [N]": f"{reaction.force:.6g}",
            "反力モーメント [N·mm]": "—" if reaction.moment is None else f"{reaction.moment:.6g}",
        })
    st.table(reactions)
    st.caption("鉛直反力は上向き、反力モーメントは反時計回りを正とします。")

    st.markdown("**せん断力図・曲げモーメント図・たわみ図**")
    st.pyplot(response(result))
    st.caption("曲げモーメント M は下縁引張を正、せん断力 V は dM/dx、たわみ v は下向きを正とします。")
    st.markdown("**最大値と発生位置**")
    peaks = []
    for quantity, (name, unit) in MEASURES.items():
        value, x = result.peak(quantity)
        peaks.append({"項目": name, "最大値": f"{value:.6g} {unit}", "位置 x [mm]": f"{x:.6g}"})
    moment, x = result.peak(Quantity.MOMENT)
    stress = abs(moment) * case.section.outer_fiber / case.section.inertia
    peaks.append({"項目": "最大曲げ応力の大きさ", "最大値": f"{stress:.6g} MPa", "位置 x [mm]": f"{x:.6g}"})
    st.table(peaks)
    st.caption("せん断力・曲げモーメント・たわみは、絶対値が最大となる箇所の符号付きの値です。")

    st.markdown("**指定位置の値**")
    probe = st.number_input("評価位置 x [mm]", min_value=0.0, max_value=float(case.length),
                            value=float(case.length / 2), format="%.9g", key=st.session_state.probe_key)
    left, right, moment, deflection = result.values_at(probe)
    lower_strain = (moment / (case.modulus * case.section.inertia)) * case.section.outer_fiber
    lower_microstrain = lower_strain * 1e6
    st.table([{
        "左側のせん断力 [N]": f"{left:.6g}",
        "右側のせん断力 [N]": f"{right:.6g}",
        "曲げモーメント [N·mm]": f"{moment:.6g}",
        "たわみ [mm]": f"{deflection:.6g}",
        "上縁の曲げひずみ [µε]": f"{-lower_microstrain:z.6g}",
        "下縁の曲げひずみ [µε]": f"{lower_microstrain:z.6g}",
    }])
    st.caption("曲げひずみは梁の長手方向の値で、引張を正、圧縮を負とします。"
               "梁端では、梁の外側のせん断力を 0 と表示します。")
    case_download(case)


def case_download(case):
    default_filename = "beam-case.json"
    with st.form("case_download", border=False):
        name = st.text_input("保存ファイル名", value=default_filename)
        confirmed = st.form_submit_button("ファイル名を確定")

    if confirmed:
        filename = name.strip() or default_filename
        if not filename.lower().endswith(".json"):
            filename += ".json"
        if ntpath.basename(filename) != filename or ntpath.isreserved(filename):
            st.session_state.pop("case_filename", None)
            st.error("保存先のパスや Windows で使えない文字・名前を除いて、ファイル名を入力してください。")
        else:
            st.session_state.case_filename = filename

    if filename := st.session_state.get("case_filename"):
        st.text(f"保存名　{filename}")
        st.download_button("解析条件を保存（JSON）", data=dump_case(case), file_name=filename, mime="application/json")


def analysis_tab(materials):
    with st.expander("保存した解析条件を開く"):
        uploaded = st.file_uploader("解析条件のJSONファイル", type=["json"])
        if st.button("解析条件を読み込む", disabled=uploaded is None):
            try:
                case = load_case(uploaded.getvalue())
                result = solve(case)
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                st.error(f"解析条件を読み込めませんでした。{error}")
            else:
                st.session_state.restored = True
                reset_inputs(case)
                st.session_state.result = result
                st.session_state.probe_key = uuid4().hex

    if "seed" not in st.session_state:
        reset_inputs(BeamCase(1000, Support.CANTILEVER, Section(Shape.RECTANGLE, 20, 40),
                              "一般構造用圧延鋼 SS400", 205_000, (PointLoad(1000, 1000),)))
        st.session_state.restored = False

    st.subheader("梁の設定")
    length, support, shape, width, height, name, modulus = beam_inputs(materials)
    points, uniforms = load_inputs(length)
    current = None
    try:
        current = BeamCase(length, support, Section(shape, width, height), name, modulus, points, uniforms)
    except ValueError as error:
        st.error(str(error))
    if current is not None:
        st.subheader("梁と荷重の模式図")
        st.pyplot(schematic(current))
    if st.button("解析する", type="primary", disabled=current is None):
        try:
            result = solve(current)
        except (ValueError, OverflowError, ZeroDivisionError) as error:
            st.error(f"解析できませんでした。{error}")
        else:
            st.session_state.result = result
            st.session_state.probe_key = uuid4().hex
    if "result" in st.session_state:
        display_result(st.session_state.result, current)


def management_tab(catalog, materials):
    if materials:
        st.table([{"材料名": m.name, "E [GPa]": f"{m.modulus / 1000:.9g}", "E [MPa]": f"{m.modulus:.9g}",
                   "出典・備考": m.note} for m in materials])
    else:
        st.info("登録済みの材料がありません。")
    with st.form("new_material", clear_on_submit=True):
        st.markdown("**材料を追加**")
        name = st.text_input("材料名")
        a, b = st.columns([3, 1])
        modulus = a.number_input("ヤング率", value=205.0, format="%.9g")
        unit = b.selectbox("単位", ["GPa", "MPa"])
        note = st.text_input("出典・備考（任意）")
        if st.form_submit_button("追加する"):
            try:
                catalog.add(name, modulus * (1000 if unit == "GPa" else 1), note)
            except (ValueError, OSError, Timeout) as error:
                st.error(str(error))
            else:
                st.session_state.catalog_feedback = f"{name.strip()} を追加しました。"
                st.rerun()
    if materials:
        st.markdown("**材料を削除**")
        names = {material.id: material.name for material in materials}
        selected = st.selectbox("削除する材料", list(names), index=None, format_func=names.get)
        if selected is not None:
            confirmed = st.checkbox(f"{names[selected]} を削除する", key=f"confirm_{selected}")
            if st.button("削除する", disabled=not confirmed):
                try:
                    removed = catalog.delete(selected)
                except (ValueError, OSError, Timeout) as error:
                    st.error(str(error))
                else:
                    st.session_state.catalog_feedback = (
                        f"{names[selected]} を削除しました。" if removed else "この材料はすでに削除されています。"
                    )
                    st.rerun()
    if message := st.session_state.pop("catalog_feedback", None):
        st.success(message)


def guide_tab():
    st.subheader("せん断力図・曲げモーメント図の読み方")
    st.markdown(r"""
横軸の $x$ は梁の左端からの距離です。縦軸には、その位置で梁を切断したときに断面に働く内力を示します。

- **せん断力図 $V$ [N]** は、断面に沿って上下にずらそうとする力を示します。下向きの集中荷重 $P$ の位置では、左から右へ進むと $V$ が $P$ だけ下がります。等分布荷重が作用する区間では $V$ は直線的に変化します。
- **曲げモーメント図 $M$ [N·mm]** は、断面を曲げようとする作用を示します。このアプリでは $M>0$ のとき下縁が引張、上縁が圧縮です。曲げモーメント図の傾きはせん断力 $V$ に等しく、傾きの符号が変わる位置は曲げモーメントの極値の候補です。
""")

    st.subheader("例題　中央に集中荷重を受ける単純支持梁")
    example = BeamCase(1000, Support.SIMPLE, Section(Shape.RECTANGLE, 20, 40),
                       "鋼", 205_000, (PointLoad(500, 1000),))
    setup, diagrams = st.columns(2)
    with setup:
        st.markdown("長さ 1,000 mm の梁の中央に、下向きの 1,000 N を加えます。"
                    "断面は幅 20 mm、高さ 40 mm の矩形で、ヤング率は 205 GPa です。")
        st.pyplot(schematic(example))
        st.markdown(r"""
- 左右の支点反力はそれぞれ上向きに 500 N です。
- 中央でせん断力は +500 N から −500 N に変わります。
- 曲げモーメントは両端で 0、中央で最大の 250,000 N·mm です。たわみも中央で最大になります。
""")
    with diagrams:
        st.pyplot(response(solve(example)))
        st.caption("上からせん断力図、曲げモーメント図、たわみ図。丸印はそれぞれ絶対値が最大となる位置を示します。")

    st.subheader("オイラー・ベルヌーイ梁モデル")
    st.markdown(r"""
曲げる前に梁の軸に垂直だった断面は、曲げた後も平面を保ち、たわんだ軸に垂直とみなします。
このアプリは、均質で断面が一定の梁に静的な荷重が作用し、材料が線形弾性の範囲にあり、変形が小さい場合を扱います。
せん断変形を無視できる細長い梁に適したモデルです。

ヤング率を $E$、断面二次モーメントを $I$ とすると、曲げ剛性は $EI$ です。
下向きの分布荷重を $q(x)$、下向きのたわみを $v(x)$ とすると、荷重が連続な区間で次の関係が成り立ちます。

$$
\frac{dV}{dx}=-q(x), \qquad \frac{dM}{dx}=V(x), \qquad
EI\frac{d^2v}{dx^2}=-M(x).
$$

固定端ではたわみと傾きが 0、単純支持端ではたわみと曲げモーメントが 0 です。
アプリは、荷重の変化点で梁を区切り、各区間をつないで支持条件を満たすたわみを求めます。
指定位置の表面ひずみは、中立軸から表面までの距離を $c$ として、下縁で $Mc/(EI)$、上縁でその反対符号です。

MIT OpenCourseWare の参考資料　[せん断力図・曲げモーメント図](https://ocw.mit.edu/courses/3-91-mechanical-behavior-of-plastics-spring-2007/2644ca19e120e81589473d2d2d36a772_12_statics.pdf) · [梁の構成式](https://ocw.mit.edu/courses/2-080j-structural-mechanics-fall-2013/32670f14cec210d98c5c7fe9dbf73eb6_MIT2_080JF13_Lecture4.pdf)
""")


def main():
    st.set_page_config(page_title="梁の曲げ解析", page_icon="📐", layout="wide")
    st.title("梁の曲げ解析")
    st.caption("等断面梁の静的な曲げを、オイラー・ベルヌーイ梁理論で計算します。")
    default_path = Path(__file__).parent / "data" / "materials.json"
    try:
        catalog = MaterialCatalog(Path(os.environ.get("BEAM_MATERIALS_PATH", default_path)))
        materials = catalog.list()
    except (ValueError, TypeError, OSError, Timeout) as error:
        st.error(f"材料一覧を読み込めませんでした。{error}")
        return
    analysis, management, guide = st.tabs(["梁解析", "材料管理", "線図と梁モデルの解説"])
    with analysis:
        analysis_tab(materials)
    with management:
        management_tab(catalog, materials)
    with guide:
        guide_tab()


if __name__ == "__main__":
    main()
