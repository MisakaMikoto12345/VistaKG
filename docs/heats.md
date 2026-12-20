# HEATS 联合实体关系抽取

给定一个文本单元及其可用配图，HEATS 输出带字符位置的实体，以及以实体索引表示的有向关系。保留原文、单元编号和证据字段后，输出可直接进入 PEARL 和图谱融合流程。这是依据论文第 3 章和第 5.4.1 节重新实现的训练与预测模块。仓库不附原实验检查点、人工标注或基准数据。

## 在 CPU 上检查端到端流程

```bash
python -m pip install -e ".[train,test]"
python -m pytest -q tests/test_heats.py
python -m vistakg.heats train vistakg/fixtures/units.jsonl vistakg/fixtures/units.jsonl runs/smoke.pt --tiny --epochs 2
python -m vistakg.heats predict runs/smoke.pt vistakg/fixtures/units.jsonl runs/pred.jsonl
python -m vistakg.heats evaluate runs/smoke.pt vistakg/fixtures/units.jsonl
```

这里使用同一份小样本检查梯度更新、模型保存、加载与指标计算。`--tiny` 使用字符哈希嵌入和双向 GRU，随机初始化，训练两轮后可能没有正预测。请勿用这组输出报告精度。正式实验需按来源划分互不重叠的训练、验证和测试集。

如果希望直接查看模型预测形成的图谱，可以让轻量模型在教学样本上多训练几轮。下列演示刻意复用相同数据，以便在 CPU 上检验训练、推理、实体链接和证据回看。模型不具备可靠的泛化能力，图谱可能包含错漏。

```bash
python -m vistakg.heats train vistakg/fixtures/units.jsonl vistakg/fixtures/units.jsonl runs/teaching.pt --tiny --epochs 180 --lr 0.003 --batch-size 6 --threads 2
python -m vistakg run vistakg/fixtures/units.jsonl --checkpoint runs/teaching.pt --trace -o runs/from_heats.json
python -m vistakg serve --graph runs/from_heats.json --checkpoint runs/teaching.pt
```

## 输入约定

UTF-8 JSONL，每行一个文本单元。例句和对应标注如下。

```json
{"id":"u001","text":"林舟参与春季展览","entities":[{"start":0,"end":2,"type":"PER"},{"start":4,"end":8,"type":"EVT"}],"relations":[{"head":0,"tail":1,"type":"参与"}]}
```

- `start` 从 0 起算，`end` 指向最后一个字符之后。使用 Python Unicode 字符偏移，实体原文等于 `text[start:end]`。关系的 `head` 和 `tail` 引用该行的实体数组下标。预测时可省略两个标注数组。
- 中文按字填表。词级 JMERE 需另外传入 `tokens` 字符串数组，按原文顺序列出单词和标点。字符区间应落在词边界。预训练编码器通过 fast tokenizer 的偏移映射将子词平均到相应字或词上。
- 本地图片放在指定图片目录下，用 `image_file` 记录相对路径。只有本地路径形式的 `image` 可作为后备。图片 URL 仅用于来源展示，不自动请求远程图片。无有效配图时省略图片字段。
- 已有定位框时，可以加入 `"boxes":[{"phrase":"展览","box":[10,12,180,90],"score":0.98}]`。坐标为纠正 EXIF 朝向后的像素左、上、右、下边界。无框时可提供 `"phrases":["春季展览"]` 给检测器，或交给 Stanza 抽取最低层名词短语。

## 视觉预处理

```bash
python -m pip install -e ".[vision]"
python -m vistakg.heats prepare data/train.jsonl runs/train.jsonl --image-root data/images --detector IDEA-Research/grounding-dino-base --translate Helsinki-NLP/opus-mt-zh-en
```

对验证、测试、待抽取数据分别执行同一步骤。首次运行可能下载模型，模型名也可以替换为已有完整模型目录。`--stanza-dir` 可指定包含 `resources.json` 和语言子目录的本地资源目录。英文语料使用 `--language en` 并省略 `--translate`。有现成区域框或只需整图时省略检测器与翻译参数。检测器按短语分别查询，按置信度排序，保留最多三个有效区域。冻结的 SigLIP2 取整图有效 patch 的均值与裁剪区域的注意力池化向量。

如果旧版 RoBERTa 或翻译模型的 `pytorch_model.bin` 被当前 PyTorch 拒绝加载，可在独立环境安装 `torch==2.8.0 torchvision==0.23.0 transformers==4.57.6` 后再运行预处理与训练。此组合的 PyTorch 与 Transformers 版本已用本地旧格式权重验证。保留权重安全加载选项。

`prepare` 在行内写入 `vision.global` 和 `vision.regions`。后者每项有 `phrase`、`feature` 和区域信息。默认特征维度为 768，更换模型时按需设置训练参数 `--vision-dim`。CLI 训练和预测读取预计算的 `vision`，缺失则仅用文本。预测输出移除大向量，保留来源字段。PEARL 使用独立的图文编码空间，应另行准备其输入特征。

## 训练与评测

```bash
python -m vistakg.heats train runs/train.jsonl runs/dev.jsonl runs/best.pt --seed 42
python -m vistakg.heats evaluate runs/best.pt runs/test.jsonl
python -m vistakg.heats predict runs/best.pt runs/unlabeled.jsonl runs/pred.jsonl
```

默认使用中文 RoBERTa、表 5-5 的实体及关系模式、批大小 12、训练时丢图概率 0.3。每个允许的角色与关系组合加一个伪计数，再与训练集频数共同按行归一化。通用数据集使用 `train ... --generic`，模型切换到 DeBERTa-v3-base，批大小 16，不随机丢图，仅从训练集统计标签与转移矩阵。可用 `--encoder` 指定本地编码器目录。加载检查点时需要保留原编码器及分词器目录或缓存，优先采用 safetensors 权重。

默认训练 60 轮，AdamW 峰值学习率 2e-5，前 5 轮线性预热，其后余弦退火，梯度范数上限 0.25。取验证集两项微平均 F1 之和最高的检查点。测试时实体须同时匹配区间和类型，关系须同时匹配双方的区间、类型与有向关系名。正式比较应独立训练三个种子并对测试指标取均值。填表的空间开销随文本长度平方增加，长文应先分成短单元，可通过 `--batch-size` 降低显存开销。

## 实现与消融

| 论文步骤 | 代码 | 可核对的行为 |
| --- | --- | --- |
| 3.3.3 文本、整图与区域特征 | [extractor.py](../vistakg/heats/extractor.py)、[vision.py](../vistakg/heats/vision.py) | 全句与短语共享文本编码器，区域及其标签同步筛选 |
| 3.3.4 洛伦兹蕴含锥 | [model.py](../vistakg/heats/model.py) 中的 `Projection`、`hierarchy` | 曲率 1，半径 2.3，跨模态与模态内开角系数 0.7、1.2。无区域只保留句图约束，无图跳过对齐 |
| 3.3.5 门控交互 | `AttentionBlock`、`Channel` | 双路上下文、共享五层前缀注意力、独立标量门 |
| 3.3.6 表格与双向先验 | `calibrate` 和 [data.py](../vistakg/heats/data.py) | 实体上三角表、关系起点对表、头尾矩阵、反向停止梯度、按起点组装嵌套实体 |
| 3.3.7 优化 | `HEATS.loss` | 两项掩码 BCE 与 0.1 倍层次对齐损失 |

`--alpha 0 --beta 0` 关闭类型协同，单独设置 `--beta 0` 保留前向传播。`--alignment 0` 仅移除对齐损失。纯文本对照需同时移除训练、验证和测试输入的 `vision`。预测默认阈值 0.5。为减少初始化时稀疏多标签表产生大量偶然组合，输出偏置初始化为 −2。单个样本解码超过十万条关系时会显式报错，建议检查检查点和判定阈值。
