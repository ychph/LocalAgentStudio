"""Paper-only source facts and deterministic consistency candidate index."""

import json
import re
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from hashlib import sha256

VERSION = 1
METRIC = re.compile(
    r"(?i)(?<![A-Za-z])(?:mIoU|IoU|OA|F1(?:[- ]score)?|PSNR|SSIM|RMSE|MAE|FPS|latency|accuracy|precision|recall|准确率|精确率|召回率|延迟|耗时)(?![A-Za-z])"
)
NUMBER = re.compile(
    r"(?P<value>[+-]?\d+(?:\.\d+)?)(?:\s*(?P<unit>%|％|dB|ms|s|秒|毫秒|FPS))?", re.IGNORECASE
)
LABEL = re.compile(r"(?i)(dataset|数据集|method|方法|split|划分|setting|设置)\s*[:：=]\s*([\w.-]+)")
HEADING = re.compile(r"\\(?:chapter|section|subsection|subsubsection)\*?\{([^{}]+)\}")
DEFINITION = re.compile(
    r"(?i)(?:术语|term|符号|symbol)\s*[:：]\s*([^：:=，,；;]{1,35})\s*[:：=]\s*(.{1,120})"
)
REF = re.compile(r"\\(?:cite[a-z]*|ref|label)\{([^{}]+)\}")
CAPTION = re.compile(r"(?i)^(?:图|表|figure|table)\s*[\d.]+\s*[:：.?、]?\s*(.{1,160})")
CONTRIBUTION = re.compile(r"(?i)(?:创新点|贡献|contribution|提出|we propose|we introduce)")
SENTENCE = re.compile(r"[^\n。！？!?；;]+(?:[。！？!?；;]|(?=\n|$))")


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def evidence(text):
    # Extract exact spans; never normalize quotes, since they are used for verification.
    records = []
    for match in SENTENCE.finditer(text):
        line = match[0].strip()
        if not line:
            continue
        start = match.start() + len(match[0]) - len(match[0].lstrip())

        def add(kind, name, value, unit="", scope="", *, quote=line, offset=start):
            row = {
                "kind": kind,
                "name": name.strip(),
                "value": value.strip(),
                "unit": unit.casefold().replace("％", "%"),
                "scope": scope,
                "quote": quote,
                "offset": offset,
            }
            if row not in records:
                records.append(row)

        for metric in METRIC.finditer(line):
            # Stop at another metric; avoid attributing a second metric to this one.
            rest = line[metric.end() :]
            end = METRIC.search(rest)
            if end:
                rest = rest[: end.start()]
            number = NUMBER.search(rest[:25])
            if number:
                prefix = rest[: number.start()]
                if re.search(
                    r"仅|提升|下降|提高|降低|increase|decrease|improv", prefix, re.IGNORECASE
                ):
                    continue
                labels = sorted(
                    {"数据集": "dataset", "方法": "method", "划分": "split", "设置": "setting"}.get(
                        k, k.casefold()
                    )
                    + "="
                    + v.casefold()
                    for k, v in LABEL.findall(line)
                )
                add(
                    "metric",
                    metric[0].casefold(),
                    number["value"],
                    number["unit"] or "",
                    "|".join(labels),
                )
        if definition := DEFINITION.search(line):
            add("definition", definition[1], definition[2].rstrip("。；;"))
        for heading in HEADING.findall(line):
            add("section", heading, heading)
        for reference in REF.findall(line):
            for key in reference.split(","):
                add("reference", key, key)
        if caption := CAPTION.search(line):
            add("caption", line[: line.index(caption[1])], caption[1])
        if CONTRIBUTION.search(line):
            add("claim", "contribution", line)
    return records


def index_units(batch, previous, model_facts=()):
    # Only compare against explicitly supplied prior paper artifacts in the same conversation.
    old = {r["unit"]: r for r in previous.get("fact_index", [])}
    reusable = {
        r["digest"]: r for r in previous.get("reuse_facts", []) if r.get("version") == VERSION
    }
    reusable.update({r["digest"]: r for r in old.values() if r.get("version") == VERSION})
    reused = previous.get("facts_reused", 0)
    scanned = previous.get("facts_scanned", 0)
    for unit in batch:
        if not unit.get("attachment_id") or not unit.get("sha256"):
            continue  # Legacy in-flight checkpoints require a fresh scan for source provenance.
        checksum = digest(unit["text"])
        cached = reusable.get(checksum)
        if cached:
            facts = [row for row in cached["facts"] if row.get("origin") != "model"]
            reused += 1
        else:
            facts = evidence(unit["text"])
            scanned += 1
        facts = list(facts)
        for row in model_facts:
            if row["unit_id"] != unit["id"]:
                continue
            quote = row["quote"]
            if not quote or quote not in unit["text"] or row["value"] not in quote:
                continue
            if (
                row["kind"] in {"metric", "definition"}
                and row["name"].casefold() not in quote.casefold()
            ):
                continue
            if (
                row["measurement_unit"]
                and row["measurement_unit"].casefold() not in quote.casefold()
            ):
                continue
            record = {k: row[k] for k in ("kind", "name", "value", "quote")}
            record["unit"] = row["measurement_unit"].casefold().replace("％", "%")
            # Model-extracted scope is not trusted; use explicit source labels.
            labels = sorted(
                {"数据集": "dataset", "方法": "method", "划分": "split", "设置": "setting"}.get(
                    k, k.casefold()
                )
                + "="
                + v.casefold()
                for k, v in LABEL.findall(quote)
            )
            record.update(scope="|".join(labels), offset=unit["text"].find(quote), origin="model")
            if not any(
                r["kind"] == record["kind"]
                and r["name"].casefold() == record["name"].casefold()
                and r["value"] == record["value"]
                and r["quote"] == quote
                for r in facts
            ):
                facts.append(record)
        old[unit["id"]] = {
            "unit": unit["id"],
            "location": unit["location"],
            "attachment_id": unit["attachment_id"],
            "sha256": unit["sha256"],
            "section": unit.get("section", ""),
            "digest": checksum,
            "version": VERSION,
            "facts": facts,
        }
    return list(old.values()), reused, scanned


def conflicts(index):
    groups = defaultdict(list)
    for row in index:
        for fact in row["facts"]:
            if fact["kind"] not in ("metric", "definition"):
                continue
            value = fact["value"].strip().casefold()
            unit = fact["unit"]
            if fact["kind"] == "metric":
                try:
                    value = str(Decimal(value).normalize())
                except InvalidOperation:
                    continue
            item = dict(
                fact,
                value=value,
                location=row["location"],
                section=row["section"],
                unit_id=row["unit"],
                attachment_id=row["attachment_id"],
                sha256=row["sha256"],
            )
            groups[(fact["kind"], fact["name"].casefold(), unit)].append(item)
    results = []
    for group, rows in groups.items():
        # Keep evidence from each distinct value/context; compare different sections only.
        distinct = defaultdict(list)
        for row in rows:
            group_rows = distinct[(row["value"], row["scope"])]
            if len(group_rows) < 2 and all(r["location"] != row["location"] for r in group_rows):
                group_rows.append(row)
        seen = []
        compared = set()
        for row in (r for group_rows in distinct.values() for r in group_rows):
            other = next(
                (
                    r
                    for r in seen
                    if r["value"] != row["value"]
                    and r["location"] != row["location"]
                    and (not r["scope"] or not row["scope"] or r["scope"] == row["scope"])
                ),
                None,
            )
            pair = tuple(sorted((r["value"], r["scope"]) for r in (other, row))) if other else None
            if other and pair not in compared:
                compared.add(pair)
                key = digest(json.dumps([group, other, row], ensure_ascii=False, sort_keys=True))[
                    :16
                ]
                results.append(
                    {
                        "id": key,
                        "kind": group[0],
                        "name": group[1],
                        "evidence": [other, row],
                        "status": "uncertain",
                        "reason": "数值或定义不同；需确认数据集、方法、设置及上下文是否相同。",
                    }
                )
            seen.append(row)
    return results
