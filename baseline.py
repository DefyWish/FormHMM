"""只用乐章长度猜曲式边界。运行 python3 mozart_position_baseline.py 即可，无需联网。
数据来源：Gotham & Ireland, Taking Form, ISMIR 2019，第一乐章的曲式标注
https://github.com/MarkGotham/Taking-Form/tree/6130a56d180aae36a7903e423078e287cfa92b55/corpus/Mozart_Sonatas
末小节号用 https://github.com/DCMLab/mozart_piano_sonatas 的 metadata.tsv 中 last_mn 核对。
按谱面小节号计，不展开反复，弱起归入标注行指定的小节，尾声并入再现段。
排除变奏曲 K331。K311 主分析取倒装再现的起点，另外测试改用主部回归和排除该曲。
"""
from statistics import mean, median

# K 编号、末小节号、展开部起始小节、再现部起始小节。均从 1 计数。
MOVEMENTS = [
    (279, 100, 39, 58), (280, 144, 57, 83), (281, 109, 41, 70),
    (282, 36, 16, 22), (283, 120, 54, 72), (284, 127, 52, 72),
    (309, 155, 59, 94), (310, 133, 50, 80), (311, 112, 40, 79),
    (330, 150, 59, 88), (332, 229, 94, 133), (333, 165, 64, 94),
    (457, 185, 75, 100), (545, 73, 29, 42), (570, 209, 80, 133),
    (576, 160, 59, 99),
]


def evaluate(rows, details=False):
    scores, dev_errors, recap_errors = [], [], []
    if details:
        print("作品   长度   展开标注  展开预测  再现标注  再现预测  逐小节准确率")
    for k, length, dev, recap in rows:
        train = [row for row in rows if row[0] != k]
        d, r = (round(length * median(row[i] / row[1] for row in train))
                for i in (2, 3))
        # 每小节的类别为 0（呈示）、1（展开）或 2（再现，含尾声）。
        hits = sum(((t >= d) + (t >= r)) == ((t >= dev) + (t >= recap))
                   for t in range(1, length + 1))
        scores.append(hits / length)
        dev_errors.append(abs(dev - d))
        recap_errors.append(abs(recap - r))
        if details:
            print(f"K{k}   {length:3}      {dev:3}       {d:3}       {recap:3}       {r:3}       {scores[-1]:.2%}")
    print(f"各乐章等权平均准确率 {mean(scores):.2%}")
    for label, errors in (("展开部", dev_errors), ("再现部", recap_errors)):
        print(f"{label}起点绝对误差中位数 {median(errors):g} 小节，"
              f"±1 小节命中 {sum(x <= 1 for x in errors)}/{len(rows)}，"
              f"±3 小节命中 {sum(x <= 3 for x in errors)}/{len(rows)}")


if __name__ == "__main__":
    print("主分析，K311 取第 79 小节")
    evaluate(MOVEMENTS, details=True)
    print("\n敏感性分析，K311 取第 99 小节")
    evaluate([(k, n, d, 99 if k == 311 else r) for k, n, d, r in MOVEMENTS])
    print("\n敏感性分析，排除 K311")
    evaluate([row for row in MOVEMENTS if row[0] != 311])
