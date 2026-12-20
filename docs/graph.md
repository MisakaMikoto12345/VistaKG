# 从图文资料到可追溯的知识图谱

本模块实现第五章的文本单元整理、参考库筛选、实体融合、关系校验和图谱存储。下列两条命令可以在仓库根目录运行。样例采用手工编写的文本与提及，使用离线词法链接，适合检查数据流。论文的原始文章、标注、图片和模型权重未随代码分发。

```bash
python -m vistakg.graph build vistakg/fixtures/units.jsonl --kb vistakg/fixtures/entities.jsonl --state runs/demo.sqlite -o runs/graph.json
python -m vistakg serve --graph runs/graph.json
```

## 1. 整理图文资料

输入文件使用 UTF-8 JSONL，每行对应一篇已下载的文章。给定 `html` 时解析标题、正文、图题和图片链接。也可以直接提供清洗过的 `text` 和 `images`。示例域名仅用于说明字段。

```json
{"id":"A1","url":"https://example.org/a","title":"大会纪要","text":"1935年，代表齐聚会场。随后举行大会。","images":[{"url":"/images/1.jpg","image_file":"1.jpg","alt":"与会代表合影"}]}
```

```bash
python -m vistakg.graph prepare articles.jsonl -o runs/units.jsonl
```

- 同一批次内，按去掉片段标识的文章网址和图片链接去重。网页解析优先保留 `article` 或 `main` 的正文，跳过导航、脚本等内容。复杂网页可提前用站点专用解析器整理。
- 按句末标点、分号和换行切分。默认将短句累积至 35 字，单元上限为 180 字。这两个阈值是本实现的工程选择。
- 图片说明按 `alt`、`caption`、`paragraph` 的顺序选取，另建带图单元。可用 `relevant: false` 排除无关图片。程序还会过滤说明过短、地图、封面等记录。图片的 `image` 保存来源链接，`image_file` 指向图片目录下的本地文件。程序不会自动下载链接。
- 时期标注采用年份、事件、机构及栏目词的启发式规则。跨时期文本需复核，可通过输入的 `period` 显式指定。时期属于证据，节点可跨多个时期。

论文的 156,989 条文本单元指研究语料规模。上述命令仅处理实际提供的资料。

### 人工标注前抽样与复核后划分

```bash
python -m vistakg.graph.split sample runs/units.jsonl -o runs/annotation.jsonl --count 2000 --seed 42
python -m vistakg.graph.split split reviewed.jsonl -o runs/splits --sizes 1501 190 194 --seed 42 --image-root images
```

第一步按“历史时期 × 有无配图”分层抽取至多 2,000 条。由标注者在原文上补充实体区间、关系和规范名称并复核有效性，再把保留的记录写入 `reviewed.jsonl`，执行第二步。程序采用最大余数法分配各层名额，相同输入顺序和种子可重复抽样。默认按图片字段有无分层，指定 `--image-root` 时只把目录内的非空本地文件视为可用，无法据此判定图片能否解码。可设置布尔字段 `image_usable` 记录实际验图结果，优先级最高。

两步均先去掉空文本和重复文本。用于比对的副本经过 NFKC 归一化、大小写折叠和去空白处理，保留第一条原文，不移动标注位置。重复和无效单元的编号及原因分别写入 `annotation.discarded.jsonl` 或 `splits/discarded.jsonl`。相同文本即使图片不同也只保留一次，防止文字跨集合泄漏。程序没有按文章分组，相邻段落仍可能跨集合。论文先预标注后筛除无效样本，此处调整了去重时机，无法据此重建论文的原始样本编号。

显式指定的三项数量之和必须等于有效单元总数。省略 `--sizes` 时，1,885 条数据沿用论文划分，其余规模约按 8∶1∶1 分配，小于 3 条时全部放入训练集。输出文件名为 `train.jsonl`、`dev.jsonl` 和 `test.jsonl`。

## 2. 建立本地参考库

有中文维基百科 XML 和 Wikidata JSON 转储时，可直接使用[本地百科转储转换器](wiki.md)生成参考库。已有结构化资料时，`kb` 命令接收预先关联的百科记录。将维基百科条目、重定向页和 Wikidata 属性按实体编号合并为 JSONL，保留每个编号一条记录。名称清单 `names.txt` 每行一个非时间实体的规范名。

```json
{"id":"ref-1","name":"示例研究会","type":"ORG","aliases":["示例会"],"redirects":["研究会旧名"],"description":"示例团体","image_file":"society.jpg"}
```

```bash
python -m vistakg.graph kb encyclopedia.jsonl --names names.txt --index wiki.sqlite -o runs/kb.jsonl
```

SQLite 索引按规范名和别名查询，优先选取名称完全匹配的条目。每次查询最多保留 4 个候选，最终按编号去重。使用 `--reuse` 可查询已有索引并忽略百科输入。默认重建索引表。可用 `kind` 标记 `category`、`disambiguation`、`scholarly_article`、`edition`，这些条目会被过滤。可选属性包括 `intro`、`description`、`birth`、`death`、`image` 和 `image_file`。百科资料只补充实体信息，关系必须有原文证据。

## 3. 抽取与链接

按 [HEATS](heats.md) 准备模型输入、训练与预测。预测文件中每行是一个文本单元，实体的 `start` 和 `end` 为从 0 开始的 Python 字符位置，左闭右开。关系的 `head` 和 `tail` 是同一行 `entities` 数组的下标。

```json
{"id":"u1","text":"小林参加大会。","entities":[{"start":0,"end":2,"type":"PER"},{"start":4,"end":6,"type":"EVT"}],"relations":[{"head":0,"tail":1,"type":"参与"}]}
```

提供本地 CLIP 模型、图片和参考库时，运行 [PEARL](pearl.md) 的特征提取、邻域建模与对比蒸馏。省略 `--clip` 使用离线名称和上下文基线。未配置裁决器时，系统只接受类型匹配的已知名称或别名，保守处理库外实体。

```bash
python -m vistakg.graph build predictions.jsonl --kb runs/kb.jsonl --clip models/chinese-clip --image-root images --epochs 20 --device cpu -o runs/full.json
```

启用 `--enhance` 或 `--judge` 会将原文、实体名称和候选信息发送给用户配置的模型服务，具体环境变量见 [PEARL](pearl.md)。前者需要 `--clip`。裁决器可生成规范名并在排序前 20 个候选和至多 5 个名称补充候选中选择，允许判为库外。

若人工已确认链接，在实体上指定 `kb_id`，库外则指定 `"kb_id": null` 和可选 `canonical`，均可跳过重新链接。时间表达始终保留原文。

## 4. 融合与检查

[模式定义](../vistakg/graph/schema.py) 包含 7 类实体和 14 种关系。库内实体按编号合并，库外按类型和规范名合并，时间按原文合并。每个节点统计所有提及的类型票数。出现并列时，检查每条关系都沿用原始预测类型，`types` 保留并列项，`type` 取排序后的首项用于显示。

输出 JSON 的 `nodes` 仅包含通过检查的关系端点。`edges` 按头实体、关系、尾实体合并并保留每一条 `evidence`，包括文本编号、原文、两端位置、链接方法、时期、配图和来源。实体图片与证据配图独立保存。结构校验无法识别所有事实错误，尤其要复核同名对象和组织层级。

| `rejected.reason` | 处理建议 |
| --- | --- |
| `type_mismatch` | 检查关系方向、两端类型和同编号的其他提及 |
| `self_loop` | 检查两个对象是否被误合并 |
| `invalid_endpoint` | 校正实体数组下标 |
| `unknown_relation` | 校正标签或同步更新模式 |

使用 `--state runs/demo.sqlite` 保存抽取记录。相同 `id` 会被新版单元替换，传入 `{"id":"u1","deleted":true}` 可撤回一条记录。修改文章切分方式后，应显式撤回废弃编号。每次更新都重新链接并重算完整快照，以反映类型投票变化。若启用在线模型，未改动的单元也可能再次产生调用费用。构图记录和图谱在内存中处理，大规模数据请先分批验证资源需求。

## 5. 导入和查询

旧版含 `nodes`、`edges`、`evidence` 三张表的 JSON 可直接用 `serve --graph` 打开，或运行下列命令另存。转换器忽略原机器的 `image_path`。

```bash
python -m vistakg.graph convert legacy.json -o runs/converted.json
```

Neo4j 写入需要可用的数据库和通过环境变量 `NEO4J_PASSWORD` 提供的密码。首次写入会创建节点编号唯一约束，账号需具备相应权限。

```bash
python -m pip install ".[neo4j]"
python -m vistakg.graph neo4j runs/graph.json --uri bolt://localhost:7687 --database neo4j
```

节点使用 `VistaEntity` 及实体类型标签，边的类型采用中文关系名。写入时按身份键和三元组键执行 `MERGE`，同一条边的证据以当前快照为准。请使用完整快照写入。为保留已有资料，命令不会删除快照中已消失的节点或边。若有撤回，建议在独立空库中导入最新快照。

```cypher
MATCH (person:VistaEntity)-[r:参与]->(event:VistaEntity:EVT {name: '长征'})
WHERE person:PER OR person:ORG
UNWIND range(0, size(r.unit_ids) - 1) AS i
RETURN person.name, event.name, r.unit_ids[i], r.texts[i], r.urls[i]
```
