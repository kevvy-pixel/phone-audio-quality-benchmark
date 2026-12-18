# 手机语音质检实验

从手机受话器（REC）和扬声器（SPK）的录音预测良品或不良品，并回归第三方 RS 评分。主模型使用 WAV → Log-Mel → 两层二维 CNN → 两层残差 Mamba → 有效时间步平均池化。分类头输出不良分数，回归头输出连续评分。电机声学论文中的 EOLMamba 及表 3 基线提供了结构参考。本仓库报告手机录音实验。

## 数据集

三个批次共 1,122 条 44.1 kHz PCM WAV，包含友商机台 385 条、本机台第一阶段 408 条和第二阶段 329 条。每一行是一次录音，同一设备可以有多条录音。

| 任务 | 样本数 | 目标 |
|---|---:|---|
| REC 二分类 | 561 | 438 条良品、123 条不良 |
| SPK 二分类 | 559 | 544 条良品、15 条不良 |
| REC 评分回归 | 560 | RS 原始评分 |
| SPK 评分回归 | 557 | RS 原始评分 |

分类标签 0 为良品、1 为不良。两条待确认录音从分类排除，五条无有效评分录音从回归排除。有效评分的合格区间为 REC 200,000–1,500,000，SPK 2,000,000–15,000,000，均含边界。模型使用波形作为输入。批次、文件名、标签和原始评分只用于定位、训练目标或评估。

原始 WAV、标签表、设备 SN、逐条预测、数据划分和模型检查点保存在有权限的本地环境。脚本会根据本地总表和友商子表重新生成清单。

## 实验设置

- 主模型使用 2,048 点 Hann 窗、441 点帧移、128 个 Mel 频带，按训练集频带统计量标准化。立体声 Log-Mel 在 STFT 后平均功率。分类使用验证集选阈值，默认要求验证集良品误判率不超过 5%。回归对 RS 评分取自然对数后使用 Huber 损失，评估值还原至原始单位。
- 初始四任务实验按友商 SN 分组，第一阶段用于训练，第二阶段作为挑战集。另对 REC 进行友商 SN 三折轮换，每个不良 SN 都进入一次测试。
- REC 合并实验将三个来源混合，使用固定划分 392 条训练、84 条验证、85 条测试。测试集含 66 条良品和 19 条不良。已知同 SN 和重复录音组留在同一集合。后续基线和调参沿用同一划分。
- 基线包括 CNN、CNN+GRU、CNN+BiGRU、CNN+Transformer、Log-Mel+Mamba、ResNet-18、MobileNetV2、1D-CNN、1D-CNN+Mamba、Raw Audio+Mamba 和 RBF-SVM。以种子 43 单次训练。波形卷积用四层卷积实现 80 ms 感受野和 40 ms 步长。
- CNN+Mamba 调参比较 8 组学习率、特征宽度及类别权重配置。用验证集选配置和阈值，测试只评估入选配置。

## 实验结果

| REC 合并测试 | Macro F1 | ROC-AUC | 不良检出 / 19 | 良品误判 / 66 |
|---|---:|---:|---:|---:|
| RBF-SVM | 0.783 | 0.962 | 10 | 2 |
| 1D-CNN | 0.717 | 0.904 | 8 | 3 |
| CNN | 0.701 | 0.931 | 7 | 2 |
| CNN+Mamba | 0.660 | 0.937 | 5 | 0 |
| CNN+Mamba 调参后 | 0.660 | 0.939 | 5 | 0 |

RBF-SVM 在该固定测试集上的不良召回率为 **52.6%**，CNN+Mamba 调参前后均为 **26.3%**，且对 85 条测试录音的判定逐条一致。调参选中了 192 维、学习率 0.0001、类别加权配置。

初始友商测试中，REC 回归 MAE 为 217,199，SPK 回归 MAE 为 220,654，低于各自的训练集评分中位数基线 285,040 和 1,294,295。REC 设备轮换实验的两种配置均漏检了 3 个不良 SN。完整指标见 [四任务](results/four_tasks.json)、[REC 设备轮换](results/rec_grouped.json)、[REC 合并](results/rec_pooled.json)、[基线对比](results/rec_baselines.csv)和[调参明细](results/rec_tuning_grid.csv)。

合并测试集中 18 条不良来自第一阶段，1 条来自友商。第二阶段的人工不良均在训练集，且其音频位深与该阶段实测良品不同。部分本机台录音缺少逐条设备或同源信息，当前结果的适用范围是这套固定划分。

## 本地复现

使用 Python 3.12，安装 [requirements.txt](requirements.txt)。原实验使用 PyTorch 2.5.1、torchvision 0.20.1 和 RTX 4060 Laptop GPU。使用 CUDA 时为 PyTorch 与 torchvision 选择匹配的 CUDA 发行包。

在仓库根目录运行以下命令，把音频路径替换为包含总表和批次目录的本地路径。

```powershell
python -m pip install -r requirements.txt
$Audio = "data/phone-audio"
python src/prepare_manifests.py --audio $Audio --out data/manifests
python src/train_phone_audio.py --audio $Audio --manifests data/manifests --out runs/four --cache runs/logmel.pt --epochs 12 --patience 4
python src/train_rec_classification.py --manifest data/manifests/REC_classification.csv --cache runs/logmel.pt --out runs/grouped
python src/train_rec_pooled.py --manifest data/manifests/REC_classification.csv --cache runs/logmel.pt --out runs/pooled
python src/train_rec_baselines.py --splits runs/pooled/splits.csv --manifest data/manifests/REC_classification.csv --audio $Audio --cache runs/logmel.pt --prior runs/pooled/predictions.csv --out runs/baselines
python src/tune_rec_mamba.py --splits runs/pooled/splits.csv --cache runs/logmel.pt --prior runs/pooled/predictions.csv --out runs/tuning
```

只复现 REC 实验时，可给 train_phone_audio.py 加上 --prepare-only，仅生成后续实验所需的 Log-Mel 缓存。
