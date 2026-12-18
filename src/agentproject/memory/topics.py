"""Curated phrases that point to notes about the same narrow subject."""

TOPICS = (
    ("从哪进", "访问地址", "浏览器入口", "监听端口"),
    ("深色模式", "夜间主题", "暗色外观"),
    ("默认解释器", "运行时版本", "python版本"),
    ("数据快照", "备份副本", "灾备文件"),
)

ENVIRONMENTS = ("实验版", "预发布", "生产环境")


def scope_conflicts(query: str, content: str) -> bool:
    requested = {label for label in ENVIRONMENTS if label in query}
    stated = {label for label in ENVIRONMENTS if label in content}
    return bool(requested and stated and requested.isdisjoint(stated))


def topic_match(query: str, content: str) -> bool:
    query, content = query.casefold(), content.casefold()
    return any(
        any(phrase in query for phrase in topic)
        and any(phrase in content for phrase in topic)
        for topic in TOPICS
    )
