# PEARL 实体链接

PEARL 比较一段文字中的提及和参考库中的实体。第四章的评测假定正确实体一定在库内，第五章的构图则要处理别名和库外实体。请先选择合适的协议。

| 场景 | 命令选项 | 输出 |
| --- | --- | --- |
| 闭集评测 | 默认 | 前 20 名、分差、是否触发第二级、决策阶段 |
| 领域链接 | `--domain` | 参考编号或空值、规范名称、候选、决策方法 |
| 从 HEATS 抽取记录构图 | `python -m vistakg.graph build` | 合并后的节点、关系与原文证据 |

## 准备输入

将下面两组虚构样例分别保存为 UTF-8 JSONL，每行一个对象。二维向量用于检查接口，无法代表预训练模型的效果。

`data/entities.jsonl`

```jsonl
{"id":"e1","name":"星河研究院","type":"ORG","aliases":["星河院"],"description":"研究天体物理","text_vector":[1,0],"image_vector":[0.9,0.1]}
{"id":"e2","name":"星河镇","type":"LOC","description":"湖畔小镇","text_vector":[0,1]}
```

`data/mentions.jsonl`

```jsonl
{"id":"m1","name":"星河院","type":"ORG","context":"星河院公布观测结果。","text_vector":[1,0],"image_vector":[1,0],"gold_id":"e1"}
{"id":"m2","name":"星河镇","type":"LOC","context":"我们在星河镇下车。","text_vector":[0,1],"gold_id":"e2"}
```

```bash
python -m vistakg.pearl data/entities.jsonl data/mentions.jsonl --output runs/ranked.jsonl
python -m pip install -e ".[train]"
python -m vistakg.pearl data/entities.jsonl data/mentions.jsonl --distill --epochs 2 --save-features runs/features --output runs/distilled.jsonl
python -m vistakg.pearl runs/features/entities.jsonl runs/features/mentions.jsonl --domain --output runs/linked.jsonl
```

当所有提及都提供 `gold_id` 时，闭集命令在终端输出 Hit@1/3/5/10/20 和 MRR@20，取值 0–1。未召回的样本计入分母。训练和排序均不读取标签。领域模式下可提供 `unit_id`，用于区分上下文相同但图片不同的文本单元。

## 使用本地模型

使用同一个 CLIP 或 Chinese-CLIP 检查点编码提及和实体，目录须包含 Transformers 格式的配置、权重、分词和图像预处理文件。为有图条目添加 `"image_file":"a.jpg"`，路径相对 `--image-root`。也可用 `image` 指定本地相对路径，远程链接仅作元数据。没有图时省略。可选的 `semantic` 字段保存额外语义描述。

```bash
python -m pip install -e ".[vision]"
python -m vistakg.pearl data/entities.jsonl data/mentions.jsonl --model models/chinese-clip --image-root data/images --distill --save-features runs/clip --output runs/clip-ranked.jsonl
python -m vistakg.graph build data/extractions.jsonl --kb data/entities.jsonl --clip models/chinese-clip --image-root data/images --epochs 20 --output runs/graph.json
```

`--model` 和图谱命令的 `--clip` 重新编码原始文本与图片，忽略已有向量。使用预计算向量时省略模型路径，提供同维度的 `text_vector` 和可选的 `image_vector`、`semantic_vector`。训练会生成 `group_text`、`group_image`。缓存包含原文和特征，宜保存在本地。

在 Python 中可以直接传入 HEATS 的抽取结果。每个单元应有 `id`、`text`、`entities`、`relations`，实体偏移量采用左闭右开区间。

```python
from vistakg.graph import build_graph
from vistakg.pearl import prepare_linker

def fuse(entities, units):
    entities, units = list(entities), list(units)
    linker = prepare_linker(entities, units, model="models/chinese-clip",
                            image_root="data/images", epochs=20)
    return build_graph(units, kb=entities, linker=linker)
```

## 可选的 FAISS 检索

用上面保存的特征即可单独执行检索，无需再次训练图编码器。

```bash
python -m pip install -e ".[faiss]"
python -m vistakg.pearl runs/features/entities.jsonl runs/features/mentions.jsonl --faiss --output runs/faiss.jsonl
```

Python 调用可给 `Linker` 或 `prepare_linker` 传入 `use_faiss=True`。每个实体和提及都要提供 `text_vector`。程序为实体端的实例文本、实例图片、群体文本、群体图片分别建立归一化的 CPU `IndexFlatIP` 索引。每个索引接受同一层级的文本和图片查询，共八路。词法通道按 Gestalt 比对，另行取前 K 名。求并集后重新计算各候选的全部八项相似度，包括未进入该路前 K 的负分。浮点精度和边界同分的处理可能影响具体排序。

默认路径使用 PyTorch 计算稠密内积。未安装 PyTorch 时，仍可用标准库处理预计算特征。启用 FAISS 只改变检索与候选打分的实现，保留原建图、蒸馏和决策逻辑。

## 如何读懂结果

1. 文本和图片分别与对方的两种模态做余弦比较。缺图时实例视觉向量置零。图编码器允许无图节点从有图的邻居获得线索。
2. 建图采用文本、视觉和语义相似度，权重分别为 1、0.5、1。增强描述通过岭回归映射到文本空间。每个提及连接前 50 个实体和 5 个提及，每个实体连接前 10 个实体，有描述的实体再连接前 10 个提及。所有边双向化。
3. 在共享的个性化 PageRank 局部子图中，先训练文本 GCN，冻结后再训练图像 GCN。两者都用结构对比。文本侧以语义描述为附加目标，图像侧只在有图节点上使用文本作为蒸馏目标。默认每轮批量 256，两个编码器各训练 20 轮，隐藏维度 512，学习率 0.001，间隔 0.5，温度 0.1。
4. 每路检索默认取 250 个候选并求并集。每个候选的 `evidence` 有以下 14 个数，权重见 `vistakg/pearl/rank.py`。融合分数用于排序，不能直接解释为概率。

| 索引 | 内容 |
| --- | --- |
| 0–3 | 实例相似度，依次为文文、文图、图文、图图 |
| 4–7 | 邻域相似度，顺序同上 |
| 8 | 提及名与规范名的 Gestalt 字符串相似度 |
| 9–11 | 前八项的均值、最大值、最大值与次大值之差 |
| 12–13 | 提及、实体是否有有效图片向量 |

第 4.3.6 节说明了线性融合和排序规则，未逐项列出系数。这里采用实验程序中的同一组权重，按表中顺序依次为 `[0.20, 0.05, 0.05, 0.10, 0.10, 0.02, 0.02, 0.05, 0.30, 0.05, 0.05, 0.01, 0, 0]`。最后两项仅记录图像是否可用。

名称相似度至少 0.95 时加 0.05 分。若头两名相差不足 0.005 且次名的名称相似度高出 0.2 以上，则交换两者次序。闭集协议以全批分差的 30% 分位数为阈值，可用 `--beta` 调整。仅分差严格低于阈值时触发，平分或单样本批次可能没有触发项。

## 可选的语言模型

默认不发出网络请求。只有显式指定下列选项后，程序才会把有关名称、类型、描述和上下文发给配置的服务。确认语料允许传输后再启用。URL 填完整的兼容 Chat Completions 接口，支持 HTTPS 和本机 HTTP。密钥通过环境变量提供。

| 开关 | 环境变量 | 行为 |
| --- | --- | --- |
| `--enhance` | `PEARL_ENHANCE_URL`、`PEARL_ENHANCE_MODEL`、`PEARL_ENHANCE_KEY` | 为全部提及和最多 4000 条随机抽样实体生成描述，需要本地编码器 |
| `--judge` | `PEARL_JUDGE_URL`、`PEARL_JUDGE_MODEL`、`PEARL_JUDGE_KEY` | 闭集仅裁决触发项，领域模式逐条规范化并选择实体或判为库外 |

闭集裁决随机打乱前 5 名，有效选项移到首位，其他候选保持相对顺序。领域模式另取规范名匹配的最多 5 项补入前 20，允许选 0 表示库外。无效选项回退到本地决策。传输失败会报告错误。

## 适用边界

- 仅安装标准库时也能排序预计算特征。没有向量时，程序以字符一元组、二元组的余弦相似度代替实例文本通道，未提供的群体通道为零。未开启裁决时，领域模式只接受类型相容的规范名或别名匹配，未匹配的名称保留为库外。
- 建图使用分块精确内积和截断的三步 PageRank，子图含中心节点在内最多 10 个节点。大库建图的比较次数仍随节点数近似平方增长，且会在内存保存特征和邻接信息。FAISS 平坦索引对每路查询扫描全库。建议先在小规模子集验证资源需求。
- 未附原始语料、基准特征、预训练权重和模型服务。重新编码、提示词、模型版本和随机种子都可能改变结果。样例演示验证的是处理流程。
