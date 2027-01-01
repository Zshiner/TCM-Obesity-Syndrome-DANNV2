"""由 results/ 与 predictions/ 重新排出论文表 3、表 4、表 5，并核对正文引用的派生数字。

    python scripts/build_paper_tables.py            # 核对，并与 results/paper_tables.md 比较
    python scripts/build_paper_tables.py --write    # 重写 results/paper_tables.md

只需 numpy、pandas，不需要病案数据和实验框架。全部一致时退出码为 0。
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "paper_tables.md"
GROUPS = [
    ("经典机器学习", ["随机森林", "ExtraTrees", "K 近邻", "决策树"]),
    ("深度学习模型", ["RealMLP"]),
    ("预训练基础模型", ["TabPFN v3", "TabICL", "TabDPT"]),
    ("通用大语言模型", ["DeepSeek-V4-Pro", "GLM-5.3", "Qwen3.8-Max"]),
    ("分布感知网络", ["DANNV2-beta"]),
]
ORDER = [m for _, ms in GROUPS for m in ms]
CLASSIC = GROUPS[0][1]
LABELS = ["心", "脾", "肝", "肾", "痰", "湿", "热", "气滞", "血瘀", "气虚", "阳虚"]
REF = "DANNV2-beta"
failed = []


def read(name, **kw):
    return pd.read_csv(RES / name, encoding="utf-8-sig", float_precision="round_trip", **kw)


def check(name, ok, detail=""):
    print(("通过  " if ok else "不符  ") + name + (f"：{detail}" if detail else ""))
    if not ok:
        failed.append(name)


def mark(col, higher=True, dagger=()):
    """三位小数；加粗为最优，下划线为次优，† 为与 DANNV2-beta 的差异无统计学意义。"""
    r = col.round(3)
    levels = sorted(r.unique(), reverse=higher)
    out = {}
    for m, v in r.items():
        s = f"{v:.3f}"
        s = f"**{s}**" if v == levels[0] else f"<u>{s}</u>" if v == levels[1] else s
        out[m] = s + ("†" if m in dagger else "")
    return out


def table(head, rows):
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows])


def build(m, t, d):
    parts = ["# 论文表 3、表 4、表 5\n\n由 `scripts/build_paper_tables.py` 生成。数值为 5 个随机种子的均值，加粗为各列最优，下划线为次优。"]
    cell = d.set_index(["划分", "条目", "证素或特征"])["取值"]
    rows = []
    for lab in LABELS:
        r = [lab]
        for sp in ("训练集", "外部测试集"):
            r += [f"{cell[sp, '阳性例数', lab]:.0f}", f"{cell[sp, '阳性率', lab] * 100:.1f}%"]
        rows.append(r)
    parts.append("## 表 3　训练集与外部测试集各证素统计表\n\n" + table(
        ["证素", "训练集阳性例数", "训练集阳性样本占比", "测试集阳性例数", "测试集阳性样本占比"], rows))

    val = m.set_index(["划分", "指标", "模型"])["均值"].sort_index()
    cols = [mark(val[sp, k].loc[ORDER]) for sp in ("交叉验证", "外部测试集")
            for k in ("Macro-Precision", "Macro-Recall", "Macro-F1")]
    parts.append("## 表 4　12 种模型的分类性能对比表\n\n" + table(
        ["模型类别", "模型"] + [f"{sp} {k}" for sp in ("交叉验证", "外部测试集") for k in ("Macro-P", "Macro-R", "Macro-F1")],
        [[g, x] + [c[x] for c in cols] for g, ms in GROUPS for x in ms]))

    keys = ["Macro-F1", "Micro-F1", "Sample-F1", "Subset accuracy", "Hamming loss", "LRAP"]
    cols = []
    for k in keys:
        q = t[(t["指标"] == k) & (t["有统计学意义"] == "否") & ((t["模型A"] == REF) | (t["模型B"] == REF))]
        cols.append(mark(val["外部测试集", k].loc[ORDER], k != "Hamming loss", (set(q["模型A"]) | set(q["模型B"])) - {REF}))
    parts.append("## 表 5　12 种模型的分类性能辅助指标对比表（外部测试集）\n\n"
                 "Hamming loss 越低越好，† 表示经 Holm 法校正后与 DANNV2-beta 的差异无统计学意义。\n\n" + table(
                     ["模型类别", "模型"] + keys, [[g, x] + [c[x] for c in cols] for g, ms in GROUPS for x in ms]))
    return "\n\n".join(parts) + "\n"


def check_sources(m, t):
    seeds = m[[f"种子{i}" for i in range(5)]].to_numpy(float)
    check("均值与标准差等于 5 个种子的均值与样本标准差",
          np.allclose(seeds.mean(1), m["均值"], atol=1e-12) and np.allclose(seeds.std(1, ddof=1), m["标准差"], atol=1e-12), f"{len(m)} 行")
    ok = True
    for _, g in t.groupby("指标"):
        g = g.sort_values("P原始", kind="stable")
        k = len(g)
        h = np.minimum(np.maximum.accumulate(g["P原始"].to_numpy() * (k - np.arange(k))), 1)
        ok &= k == 66 and np.allclose(h, g["P_Holm"], atol=1e-9) and ((h < 0.05) == (g["有统计学意义"] == "是")).all()
    check("每项指标 66 对比较，Holm 校正可由原始 P 值复算", bool(ok), f"{len(t)} 对")


def check_text(m, t):
    """正文与摘要里由上述文件再推一步得到的数字。左为论文写的值，右为复算值。"""
    def same(name, paper, got, nd):
        check(name, all(round(float(g), nd) == p for p, g in zip(paper, got)), f"论文 {paper}，复算 {[round(float(g), nd) for g in got]}")

    val = m.set_index(["划分", "指标", "模型"])["均值"]["外部测试集"]
    b = val["Brier score"]
    low = [(1 - b[REF] / b[x]) * 100 for x in CLASSIC]
    same("Brier 分数比经典机器学习模型低的百分比（最小、最大）", [36, 47], [min(low), max(low)], 0)
    q = t[(t["指标"] == "Macro-AUPRC") & t["模型A"].isin([REF, "TabICL"]) & t["模型B"].isin([REF, "TabICL"])]
    same("Macro-AUPRC：DANNV2-beta、TabICL、校正后 P", [0.880, 0.896, 0.013],
         [val["Macro-AUPRC", REF], val["Macro-AUPRC", "TabICL"], q["P_Holm"].iloc[0]], 3)

    g = read("fig4_decision_curves.csv")
    g = g[g["阈值概率"].between(0.095, 0.855)]      # 图 4 画 0.01–0.90，论文的平均净获益取 0.10–0.85
    g = g.groupby(["模型", "证素", "阈值概率"])[["净获益", "全判阳性", "全判阴性"]].mean()
    nb = g["净获益"].groupby("模型").mean()
    same("11 个证素的平均净获益：DANNV2-beta、TabICL", [0.218, 0.222], [nb[REF], nb["TabICL"]], 3)
    r = g.loc[REF]
    check("DANNV2-beta 的净获益在每个证素、每个阈值点均高于两种参考策略",
          bool((r["净获益"] > r[["全判阳性", "全判阴性"]].max(axis=1)).all()), f"{len(r)} 个点")

    c = read("fig3_calibration_bins.csv")
    c["阳性"] = c["实际阳性比例"] * c["例数"]
    c["差"] = c["阳性"] - c["平均预测概率"] * c["例数"]
    c["箱"] = c["分箱下限"].round(1)
    s = c.groupby(["模型", "箱"])[["阳性", "差", "例数"]].sum()
    same("预测 0.5 至 0.6 分箱的实际阳性比例：随机森林、ExtraTrees", [0.794, 0.784],
         [s.loc[(x, 0.5), "阳性"] / s.loc[(x, 0.5), "例数"] for x in ("随机森林", "ExtraTrees")], 3)
    s = s.loc["TabPFN v3"].loc[0.5:]
    same("TabPFN v3 在 0.5 以上各分箱的平均低估", [0.124], [(s["差"] / s["例数"]).mean()], 3)

    f = read("fig5_f1_by_element.csv")
    f = f[f["模型"].isin(["TabICL", "TabPFN v3", REF])].groupby("证素")["均值"].mean()
    same("前三位模型的逐证素 F1 均值：湿、脾、热、阳虚、心", [0.905, 0.880, 0.879, 0.731, 0.680],
         [f[x] for x in ("湿", "脾", "热", "阳虚", "心")], 3)

    k = read("fig6_computational_cost.csv").set_index("模型")
    batch, mem = k["训练所用设备_整批308例用时均值（秒）"], k["训练峰值显存（MB）"]
    same("DANNV2-beta 整批推理折合单例（毫秒）", [0.11], [batch[REF] / 308 * 1000], 2)
    same("整批推理用时降低的百分比：较 TabICL、TabPFN v3", [99.9, 99.9], [(1 - batch[REF] / batch[x]) * 100 for x in ("TabICL", "TabPFN v3")], 1)
    same("训练峰值显存降低的百分比：较 TabICL、TabPFN v3", [97, 94], [(1 - mem[REF] / mem[x]) * 100 for x in ("TabICL", "TabPFN v3")], 0)

    p = pd.read_csv(ROOT / "predictions/external_test_predictions.csv", usecols=["learner", "y_pred"])
    n = p.groupby("learner")["y_pred"].sum() / (5 * 308)
    same("大语言模型平均判定证素数（最小、最大）", [5.99, 6.38], [n[["deepseek", "glm", "qwen"]].min(), n[["deepseek", "glm", "qwen"]].max()], 2)

    top = read("fig7_top5_symptoms.csv")
    first = top[top["名次"] == 1].groupby("证素")["特征"].nunique()
    check("3 种模型首位症状相同的证素为 6 个", set(first[first == 1].index) == {"脾", "湿", "热", "肾", "气虚", "阳虚"}, "、".join(first[first == 1].index))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="重写 results/paper_tables.md")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    m, t, d = read("metrics_by_seed.csv"), read("pairwise_tests_holm.csv"), read("table3_data_description.csv")
    text = build(m, t, d)
    if a.write:
        OUT.write_text(text, encoding="utf-8", newline="\n")
        print(f"已写入 {OUT.relative_to(ROOT)}")
    check("表 3、表 4、表 5 与 results/paper_tables.md 相同", OUT.exists() and OUT.read_text(encoding="utf-8") == text)
    check_sources(m, t)
    check_text(m, t)
    print("全部一致" if not failed else f"{len(failed)} 项不符")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
