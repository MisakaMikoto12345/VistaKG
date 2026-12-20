# VistaKG

**视觉增强知识图谱构建与证据追溯**　[在线体验](https://misakamikoto12345.github.io/VistaKG/) · [HEATS](docs/heats.md) · [PEARL](docs/pearl.md) · [领域构图](docs/graph.md) · [MIT](LICENSE)

VistaKG 从图文资料中抽取实体和有向关系，将不同写法链接到统一实体，再把每条事实和原文一起保存。这个项目依据《基于视觉增强的知识图谱构建方法及应用》第三至五章重新实现，提供 Python 训练与推理代码、命令行流水线和中文图谱浏览器。

[![长征专题图谱，右侧展示选中事件的关联关系和证据](docs/explorer.png)](https://misakamikoto12345.github.io/VistaKG/)

## 先看一条关系

打开[长征专题](https://misakamikoto12345.github.io/VistaKG/)，选择“长征”，在右侧找到“刘飞”。点击这条关系，查看支持“刘飞参与长征”的原文。点开“查看构建过程”，可以检查头尾实体的字符位置、链接候选和每项证据的分值。再搜索“红一方面军”，观察别名如何指向“中央红军”。

在线版是静态网页。导入 JSON、筛选和手工构图都在浏览器中完成。导出会保存整张图谱，刷新前请保存临时结果。直接打开 [index.html](vistakg/web/index.html) 也能离线浏览。

## 本地运行

使用 Python 3.10 或更高版本。进入仓库根目录启动，基础界面只需要 Python 标准库。

```bash
git clone https://github.com/MisakaMikoto12345/VistaKG.git
cd VistaKG
python -m vistakg serve
```

浏览器访问 [http://127.0.0.1:8765](http://127.0.0.1:8765)。点击“构建图谱”可输入文本，每行一个单元。未加载权重时采用小型词表和相邻谓词规则，适合检查流程。可以试试“刘飞参加了长征。”或“遵义会议在遵义召开。”。指定 `--checkpoint` 后使用 HEATS，另加 `--vision` 可为单条文本上传配图。

### 从标注重建示例

```bash
python -m vistakg demo -o runs/march.json
python -m vistakg serve --graph runs/march.json --port 8766
```

示例由 [19 条教学标注](vistakg/fixtures/units.jsonl)和[配套参考库](vistakg/fixtures/entities.jsonl)生成，共 19 个实体、21 条去重关系和 23 条证据。教学文本是为测试编写的简句，图中山景为原创插画。这里的实体位置和关系来自标注，链接使用离线文本与别名。未提供的视觉和邻域通道记零。

### 在自己的语料上运行

| 步骤 | 实现 | 输入与输出 |
| --- | --- | --- |
| 整理图文 | [文章解析、分层抽样与划分](docs/graph.md) | 已保存的 HTML 或文章 JSONL → 带来源、时期与图片的文本单元 |
| 第三章 HEATS | [双曲蕴含锥、门控交互、表格填充、双向类型转移](docs/heats.md) | 文本与可选图片 → 带位置的实体和有向关系 |
| 第四章 PEARL | [邻域图、跨模态对比蒸馏、九路召回、14 维证据、两级推理](docs/pearl.md) | 提及和参考库 → 候选排序、实体编号或库外判定 |
| 第五章构图 | [百科转储与参考库](docs/wiki.md)、[模式检查、身份融合、增量更新、Neo4j](docs/graph.md) | 链接记录 → 带原文证据的属性图 |

在独立的虚拟环境中安装所需组件。下列路径是示例，需要准备自己的语料、参考库和模型。首次安装以及按名称加载预训练模型可能需要联网。

```bash
python -m pip install -e ".[vision,faiss,neo4j]"
python -m vistakg.graph prepare data/articles.jsonl -o runs/units.jsonl
python -m vistakg.heats prepare runs/units.jsonl runs/features.jsonl --image-root data/images --model models/siglip2 --detector models/grounding-dino --translate models/opus-zh-en
python -m vistakg run runs/features.jsonl --checkpoint runs/best.pt --kb data/entities.jsonl --clip models/chinese-clip --image-root data/images --faiss --trace -o runs/graph.json
python -m vistakg serve --graph runs/graph.json --checkpoint runs/best.pt --vision models/siglip2 --kb data/entities.jsonl
```

- `runs/best.pt` 需要按 [HEATS 训练说明](docs/heats.md)生成。只跑已有抽取结果时，将 `--checkpoint runs/best.pt` 换成 `--annotated`，输入含 `entities` 和 `relations` 的 JSONL。
- 批量 `run` 使用 `--clip` 编码图文并训练邻域图编码器，`--faiss` 启用向量检索。加 `--trace` 保留前三个候选和最终链接项，便于在界面中核对评分。图文定位所需的短语和区域可通过 `heats prepare` 预计算。
- 第四章闭集评测按分差触发二级判断。第五章领域流程允许库外实体，启用裁决时先生成规范名再选择候选。默认关闭外部语言模型调用，领域链接只接受类型相容的名称或别名匹配。需要语言模型时，按 [PEARL 配置](docs/pearl.md)设置服务并显式传入 `--enhance`、`--judge`。这些选项会将有关文本发送给指定服务。
- 本地界面的交互式抽取使用整图特征及离线名称链接。需要短语定位、邻域蒸馏和外部裁决时，请先用批量命令生成 JSON，然后导入浏览器。
- 旧版 `nodes / edges / evidence` 三表 JSON 可以直接通过 `serve --graph` 读取，或用 `python -m vistakg.graph convert old.json -o runs/converted.json` 转换。自定义图谱按选中实体展开局部邻域，实体与证据检索覆盖全图。

## 数据与复现范围

论文中的 156,989 条文本单元是原研究的构图输入规模。仓库不分发原始文章、图片、人工标注、论文文件、预训练模型或原实验检查点。项目未复跑完整 JMERE、WikiMEL、RichpediaMEL 和领域实验。请区分演示输出、自己运行的结果和论文报告的指标。

处理大规模语料前，建议先在小批次上检查显存和内存。HEATS 的跨度表随单元长度平方增长，PEARL 同类近邻的精确计算也有平方级开销。导出的图谱含原文和来源，发布前请核对数据授权并检查敏感信息。

## 测试与许可

```bash
python -m pip install -e ".[test,train,faiss]" "transformers>=4.51,<5"
python -m pytest -q
```

只装 `.[test]` 也可验证不依赖深度学习框架的部分。可选依赖缺失时，相关测试会跳过。项目代码与自编样例采用 [MIT 许可](LICENSE)。第三方语料、模型及服务适用各自的使用条款。
