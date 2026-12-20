"""Party history ontology and period labels from Chapter 5, Tables 5-2, 5-4, 5-5."""

ENTITY_TYPES = {
    "PER": "人物", "ORG": "组织机构", "EVT": "事件", "LOC": "地点",
    "TIME": "时间", "THI": "思想理念", "DOC": "文献与文物",
}

# Each pair gives the allowed source types and target types, respectively.
RELATIONS = {
    "隶属": (("PER", "ORG"), ("ORG",)),
    "领导": (("PER",), ("ORG", "EVT")),
    "参与": (("PER", "ORG"), ("EVT",)),
    "发生时间": (("EVT", "ORG", "DOC"), ("TIME",)),
    "发生地点": (("EVT",), ("LOC",)),
    "位于": (("PER", "ORG", "LOC", "DOC"), ("LOC",)),
    "出生于": (("PER",), ("LOC", "TIME")),
    "逝世于": (("PER",), ("LOC", "TIME", "EVT")),
    "改编为": (("ORG",), ("ORG",)),
    "交往": (("PER",), ("PER",)),
    "子事件": (("EVT",), ("EVT",)),
    "提出": (("PER", "ORG", "EVT"), ("THI",)),
    "发表": (("PER", "ORG", "EVT"), ("DOC",)),
    "体现": (("PER", "ORG", "EVT", "LOC", "TIME"), ("THI",)),
}

PERIODS = (
    "建党前历史背景", "中国共产党创立和大革命时期", "土地革命战争时期",
    "全民族抗日战争时期", "解放战争时期", "社会主义革命和建设时期",
    "当代纪念与传承", "时期不明",
)
