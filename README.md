# Kaggle 员工离职预测

[Predicting Employee Attrition · Playground Series S6E12](https://www.kaggle.com/competitions/playground-series-s6e12)  |  [实验方法](docs/methods.md)  |  [逐折成绩](results/metrics.csv)  |  [训练代码](attrition/models.py)

用 **699,689 条训练样本**预测员工离职概率。项目关注两个问题。数值字段中的细粒度信息能否改善排序？当多个模型的预测已经很接近时，继续融合还能带来多少收益？

| 训练集 / 测试集 | 输入字段 | 验证方案 | V7 折外 ROC AUC | V7 公开榜 ROC AUC |
| --- | --- | --- | ---: | ---: |
| 699,689 / 299,867 | 27 个，不含 ID | 分层五折 | **0.83714321** | **0.83856** |

## 哪些特征带来了提升？

固定五折划分、逻辑回归初始分数和 2,000 棵 LightGBM 树，每次只增加一组特征。对比同一折上的 AUC，可以看清变化来自哪些样本划分。

| 输入 | 合并折外 AUC | 相对上一步 | 改善折数 |
| --- | ---: | ---: | ---: |
| 原始特征 | 0.83616681 | — | — |
| 加入浮点字段的整数位和十分位 | 0.83628090 | +0.00011409 | 4 / 5 |
| 再加入分层目标编码 | **0.83648032** | **+0.00019942** | **5 / 5** |

![增加两组特征相对原始输入的五折 ROC AUC 增量](docs/ablation.svg)

对稀有取值，直接计算离职率容易受少数样本影响。我先估计分位区间的离职率，再按样本量将精确取值的估计向区间均值收缩。训练行的统计量通过内层交叉拟合生成，未见取值回退到所属区间。详见[特征实现](attrition/features.py)与[标签扰动测试](tests/test_validation.py)。

## 模型迭代

| 版本 | 本轮变化 | 合并折外 AUC | 公开榜 AUC |
| --- | --- | ---: | ---: |
| V1 | LightGBM、XGBoost 和 PyTorch 加性模型融合 | 0.83663729 | 0.83822 |
| V2 | 多尺度统计特征与残差特征 | 0.83695371 | 0.83847 |
| V3 | 加入带正则化的多项式交互模型 | 0.83702065 | 0.83845 |
| V4 | 用条件逻辑回归修正残差 | 0.83704332 | 0.83854 |
| V7 | 对 14 组输出做正则化堆叠，加入分组与神经网络校正 | **0.83714321** | **0.83856** |

**如何解读这些差异**　V3 在五折上均优于 V2，公开榜却下降了 0.00002。V7 相比 V4 的公开榜增量也只有 0.00002。开发期间多次使用了相同划分，微小增量仍需独立数据验证。表中仅列自训方案，公开榜成绩来自历史提交。

## 运行

推荐使用 Python 3.12 和独立虚拟环境。无需 Kaggle 账号即可运行合成数据示例与测试。

```bash
python -m pip install -r requirements-core.txt
python -m attrition --demo
python -m unittest discover -s tests -v
```

从 [Kaggle Data](https://www.kaggle.com/competitions/playground-series-s6e12/data) 获取 `train.csv`、`test.csv`、`sample_submission.csv`，放入 `data/`。使用数据前请阅读[竞赛规则](https://www.kaggle.com/competitions/playground-series-s6e12/rules)。

```bash
# 在比赛数据上运行三组特征对照
python -m attrition --stage ablation

# 安装融合模型的额外依赖，先用 1 万行检查完整流程
python -m pip install -r requirements.txt
python -m attrition --stage v7 --quick

# 全量训练，CPU 时间和内存开销较大
python -m attrition --stage v7 --threads 4
```

也可通过 `--stage v1` 或 `--stage v4` 在中间版本停止。结果保存在 `runs/` 下，包含逐折与合并 AUC。只有全量模式生成本地 `submission.csv`，程序不会向 Kaggle 自动提交。

**复核范围**　发布时从历史折外预测重算了 [11 组指标](results/metrics.csv)，核对了 8 份提交记录，并用保存的中间结果复算 V7 最后一步。整理后的代码已完成合成示例和 1 万行五折测试，尚未重新跑完全量训练。仓库仅提供代码和汇总指标，不含比赛数据、逐行预测或模型权重。
