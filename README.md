# Muon 数值实验

- `spectrum.py` 比较经典三次迭代、Jordan 和 Polar Express 在不同奇异值分布下的逼近误差。
- `lm.py` 在 Tiny Shakespeare 上训练字符级 Transformer，比较 AdamW、Muon、NorMuon 和 Muon²。

## 复算与绘图

仓库包含原始 CSV 记录。在仓库根目录运行以下命令即可复算统计量并绘图，无需重新训练。

```bash
python -m pip install numpy pandas matplotlib
python stats.py
python verify_ppl.py
python plots.py
```

绘图需要宋体或 Noto Serif CJK SC 等中文字体。

## 重跑实验

`python spectrum.py` 生成矩阵实验数据。训练语言模型前，将 [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) 保存为根目录下的 `input.txt`。重跑会覆盖同名 CSV，建议在副本中运行。

```bash
python -m pip install -r requirements.txt
python lm.py
python extend.py
python replay.py
```

## 算法来源

[Muon](https://github.com/KellerJordan/Muon) · [Polar Express 附录 A](https://arxiv.org/abs/2505.16932v5) · [NorMuon](https://github.com/zichongli5/NorMuon) · [Muon² 算法 1](https://aclanthology.org/2026.emnlp-main.1234/)
