"""Compare the development export to dev_gold without relying on local IDs."""

import csv
from collections import defaultdict
from decimal import Decimal

from records import METRIC_UNITS, convert, decimal, label_key


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(rows, key):
    return {(row["publication_id"], row[key]): row for row in rows}


def tagged(rows, devices, measurements):
    device_index = indexed(devices, "device_id")
    measurement_index = indexed(measurements, "measurement_id")
    tagged_rows = []
    for row in rows:
        article_id = row["publication_id"]
        device = device_index.get((article_id, row["device_id"]), {})
        measurement = measurement_index.get((article_id, row["measurement_id"]), {})
        context = (label_key(device.get("device_label")), row["aggregation"], row["result_origin"],
                   label_key(row["cited_publication_id"]), measurement.get("measurement_type") or "",
                   measurement.get("scan_direction") or "",
                   convert(row["time_point"], row["time_unit"], "h"))
        tagged_rows.append({**row, "context": context})
    return tagged_rows


def close_number(actual, expected):
    first, second = decimal(actual), decimal(expected)
    if first is None or second is None:
        return False
    tolerance = Decimal("0.5").scaleb(min(-2, second.as_tuple().exponent))
    return abs(first - second) <= tolerance


def matching(predicted, expected, context):
    groups = defaultdict(list)
    for index, row in enumerate(expected):
        key = (row["publication_id"], row["metric_name"], row["normalized_unit"])
        groups[key].append(index)
    options = []
    for row in predicted:
        key = (row["publication_id"], row["metric_name"], row["normalized_unit"])
        options.append([index for index in groups[key]
                        if close_number(row["normalized_value"], expected[index]["normalized_value"])
                        and (not context or row["context"] == expected[index]["context"])])
    used = {}

    def match(candidate, seen):
        for index in options[candidate]:
            if index not in seen:
                seen.add(index)
                if index not in used or match(used[index], seen):
                    used[index] = candidate
                    return True
        return False

    for candidate in sorted(range(len(options)), key=lambda index: len(options[index])):
        match(candidate, set())
    pairs = [(predicted[candidate], expected[index]) for index, candidate in used.items()]
    return pairs, [row for index, row in enumerate(expected) if index not in used]


def primary_rows(rows, ids):
    return [row for row in rows if row["publication_id"] in ids and row["metric_name"] in METRIC_UNITS
            and row["extraction_status"] == "extracted" and not row["duplicate_of"]]


def metrics(matches, predicted, expected):
    return {"matched": len(matches), "precision": len(matches) / len(predicted) if predicted else None,
            "recall": len(matches) / len(expected) if expected else None,
            "same_page": sum(left["source_page"] == right["source_page"] for left, right in matches)}


def compare(case, output, ids=None):
    publications = read_csv(output / "publications.csv")
    selected = set(ids or (row["publication_id"] for row in publications))
    _, gold_publications = case.csv("dev_gold/publications.csv")
    gold_scope = {row["publication_id"]: row["in_scope"] for row in gold_publications}
    scope = {row["publication_id"]: row["in_scope"] for row in publications}
    unknown = selected - gold_scope.keys()
    if not selected or unknown:
        raise ValueError(f"Оценка возможна только для ID из dev_gold: {', '.join(sorted(unknown))}")

    _, gold_results = case.csv("dev_gold/results.csv")
    _, gold_devices = case.csv("dev_gold/devices.csv")
    _, gold_measurements = case.csv("dev_gold/measurements.csv")
    predicted = tagged(primary_rows(read_csv(output / "results.csv"), selected),
                       read_csv(output / "devices.csv"), read_csv(output / "measurements.csv"))
    expected = tagged(primary_rows(gold_results, selected), gold_devices, gold_measurements)
    values, _ = matching(predicted, expected, context=False)
    contextual, missed = matching(predicted, expected, context=True)
    return {"article_ids": sorted(selected),
            "scope_correct": sum(scope.get(article_id) == gold_scope[article_id] for article_id in selected),
            "predicted_results": len(predicted), "expected_results": len(expected),
            "numeric_match": metrics(values, predicted, expected),
            "context_match": metrics(contextual, predicted, expected),
            "missed_context": [{key: row[key] for key in ("publication_id", "result_id", "metric_name",
                                                          "normalized_value", "source_page")} for row in missed]}
