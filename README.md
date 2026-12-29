# Muon 矩阵正交化与字符级 Transformer 训练实验

第 5 章数值实验的 Python 脚本与原始 CSV 记录。矩阵实验比较三种多项式迭代，语言模型实验比较 AdamW、Muon、NorMuon 和 Muon²。

## 用已有记录复核结果

在本目录下运行以下命令，无需下载语料或重新训练模型。

```bash
python verify_ppl.py
python -m pip install numpy pandas
python stats.py
```

`verify_ppl.py` 只依赖 Python 标准库，按随机种子复算平均困惑度和三轮与五轮的配对差。`stats.py` 汇总矩阵误差、测试交叉熵、训练用时和逐层诊断指标。

| 论文位置 | 数据文件 | 内容 |
| --- | --- | --- |
| 图 5、表 8 | `matrix.csv` | 36 个矩阵、3 种迭代方法、16 轮，共 1,728 条记录 |
| 第 5.3.1 节 | `search.csv`、`extra.csv` | 随机种子 101 的学习率筛选和补测。后者无表头，列顺序与前者一致 |
| 图 6、表 9 | `curves.csv`、`results.csv` | 6 组配置各训练 5 次，记录验证曲线、末步损失、测试困惑度和用时 |
| 图 7、第 5.3.3 节 | `diag.csv`、`replay.csv` | 行范数、稳定秩及 480 组二阶矩预处理前后的配对记录 |

表 8 取 `m = n = 32`、`kappa = 10000`，分别筛选 `k = 5` 和 `products = 30`，读取相对 Frobenius 误差 `rel`。在 30 次主要矩阵乘法下，Polar Express 与 Jordan 的误差在对数谱上分别为 0.0117 和 0.1929，在双水平谱上分别为 0.3451 和 0.1205。

表 9 的测试交叉熵按五个种子报告均值和样本标准差。平均困惑度先对各次交叉熵取指数，再求均值。训练共 600 步，`seconds588` 统计扣除评估和 12 个诊断采样步后的 CPU 用时。用时变化按未舍入的中位数计算。

## 重新运行实验

重新运行会写入同名 CSV 文件。建议在目录副本中操作。原实验使用 Python 3.13.5、PyTorch 2.11.0（CPU）、NumPy 2.1.3、pandas 2.2.3 和 Matplotlib 3.10.0。环境和硬件变化会影响计时。

### 矩阵正交化

只需 NumPy。随机种子为 20261222。`spectrum.py` 将逐轮误差和计时写入 `matrix.csv`。

```bash
python spectrum.py
```

### 字符级 Transformer

将 [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) 以 UTF-8 编码保存到本目录，文件名为 `input.txt`。安装依赖后依次运行以下命令。

```bash
python -m pip install -r requirements.txt
python lm.py
python extend.py
python replay.py
python stats.py
python verify_ppl.py
```

`lm.py` 完成学习率初筛和正式训练，`extend.py` 补测学习率，`replay.py` 对五轮 Muon² 重放训练并记录同一步动量的配对指标。正式训练的种子为 11、29、47、61、83。同一种子下，依次运行 AdamW、五轮 Muon、五轮 NorMuon、五轮 Muon²、三轮 Muon 和三轮 Muon²。三轮训练沿用五轮的学习率。

### 绘图

运行 `python plots.py`，生成图 4 至图 7 所用的 `transfer.pdf`、`errors.pdf`、`loss.pdf`、`metrics.pdf` 和补充图 `paired.pdf`。需要宋体、Noto Serif CJK SC 或 FandolSong 等中文字体。

## 算法来源

- [Muon 原始实现](https://github.com/KellerJordan/Muon)
- [Polar Express 系数，附录 A](https://arxiv.org/abs/2505.16932v5)
- [NorMuon](https://github.com/zichongli5/NorMuon)
- [Muon² 算法 1](https://aclanthology.org/2026.emnlp-main.1234/)
