"""复核第 5 章中字符级模型的平均困惑度及同一随机种子下的配对差。"""

import csv
from math import exp
from pathlib import Path
from statistics import mean

path = Path(__file__).with_name("results.csv")
with path.open(encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))

print("配对差为同一随机种子下三轮困惑度减去五轮困惑度。")
for field, label in (("validation", "验证集"), ("test", "测试集")):
    for method, name in (("Muon", "Muon"), ("Muon2", "Muon^2")):
        ppl = {"3": {}, "5": {}}
        for row in rows:
            k, seed = row["k"], row["seed"]
            if row["method"] != method or k not in ppl:
                continue
            if seed in ppl[k]:
                raise ValueError(f"{name} 在 {k} 轮、种子 {seed} 下有重复记录。")
            # 先将每次训练的交叉熵换算为困惑度，再对不同种子取平均。
            ppl[k][seed] = exp(float(row[field]))

        three, five = ppl["3"], ppl["5"]
        if not three or three.keys() != five.keys():
            raise ValueError(f"{name} 的三轮与五轮记录无法按随机种子配对。")
        diff = [three[s] - five[s] for s in three]
        print(f"\n{label}  {name}（{len(diff)} 组）")
        print(f"平均困惑度  五轮 {mean(five.values()):.4f}  三轮 {mean(three.values()):.4f}")
        print(f"配对差  最小值 {min(diff):+.4f}  最大值 {max(diff):+.4f}  均值 {mean(diff):+.4f}")
