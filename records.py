"""Turn extracted facts into the organiser's normalized CSV records."""

import csv
import re
import unicodedata
from collections import defaultdict
from decimal import Decimal, InvalidOperation


TABLES = ("publications", "materials", "devices", "layers", "measurements", "results", "issues")
IDS = {"publications": "publication_id", "materials": "material_id", "devices": "device_id",
       "layers": "layer_id", "measurements": "measurement_id", "results": "result_id", "issues": "issue_id"}
METRIC_UNITS = {"PCE": "%", "Voc": "V", "Jsc": "mA/cm2", "FF": "%", "Rs": "Ohm*cm2",
                "Rsh": "Ohm*cm2", "HI": "%", "Jsc_EQE": "mA/cm2", "stabilized_PCE": "%",
                "T80": "h", "retained_PCE": "%"}

CONVERSIONS = {
    "%": {"%": "1", "percent": "1", "percentage": "1", "fraction": "100", "ratio": "100"},
    "V": {"v": "1", "mv": "0.001", "uv": "0.000001"},
    "mA/cm2": {"ma/cm2": "1", "a/m2": "0.1", "a/cm2": "1000", "ua/cm2": "0.001"},
    "Ohm*cm2": {"ohmcm2": "1", "kohmcm2": "1000", "ohmm2": "10000"},
    "h": {"h": "1", "hr": "1", "hour": "1", "min": "0.01666666666666666666666666667",
          "s": "0.0002777777777777777777777777778", "d": "24", "day": "24", "week": "168"},
    "cm2": {"cm2": "1", "mm2": "0.01", "m2": "10000", "um2": "1e-8"},
    "nm": {"nm": "1", "um": "1000", "mm": "1000000", "angstrom": "0.1", "å": "0.1"},
    "eV": {"ev": "1", "mev": "0.001"},
    "mW/cm2": {"mw/cm2": "1", "w/m2": "0.1", "w/cm2": "1000"},
}

NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:[.,][0-9]+)?|[.,][0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


def decimal(value):
    if value is None:
        return None
    text = unicodedata.normalize("NFKC", str(value)).strip().replace("−", "-")
    if not NUMBER.fullmatch(text):
        return None
    try:
        number = Decimal(text.replace(",", "."))
    except InvalidOperation:
        return None
    return number if number.is_finite() and abs(number.adjusted()) < 50 else None


def number_text(value):
    return format(value.normalize(), "f") if value else "0"


def unit_key(unit):
    text = unicodedata.normalize("NFKC", unit or "").lower().translate(str.maketrans({
        "μ": "u", "−": "-", "ω": "ohm", "⋅": "", "·": "", "*": "", "^": "",
    }))
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"(cm|m)-2$", r"/\g<1>2", text).replace("//", "/")
    return {"hrs": "hr", "hours": "hour", "minutes": "min", "seconds": "s", "days": "day",
            "weeks": "week", "a.u.": "au"}.get(text, text)


def convert(value, unit, target):
    number = decimal(value)
    key = unit_key(unit)
    factor = CONVERSIONS[target].get(key)
    if number is None or factor is None:
        return None
    divisor = {"min": 60, "s": 3600}.get(key) if target == "h" else None
    return number / divisor if divisor else number * Decimal(factor)


def convert_fields(row, value_key, unit_field, target):
    unit = row.get(unit_field)
    value = convert(row.get(value_key), unit, target)
    if value is not None:
        row[value_key] = number_text(value)
        row[unit_field] = target


def label_key(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text or "").casefold() if c.isalnum())


def normalize_result(row):
    result = dict(row)
    target = METRIC_UNITS[result["metric_name"]]
    result["normalized_value"] = result["normalized_unit"] = None
    if result["extraction_status"] == "extracted":
        value = convert(result.get("raw_value"), result.get("raw_unit"), target)
        if value is not None:
            result.update(normalized_value=number_text(value), normalized_unit=target)
    else:
        result["raw_value"] = result["raw_unit"] = None
    result["metric_value"] = result["normalized_value"]
    result["metric_unit"] = result["normalized_unit"]
    return result


def make_article(article_id, inventory, candidates):
    article = {table: [] for table in TABLES}
    article["publications"] = [{"publication_id": article_id, **inventory["publication"]}]
    if not inventory["publication"]["in_scope"]:
        return article

    materials = {row["material_id"] for row in inventory["materials"]}
    devices = {row["device_id"]: row for row in inventory["devices"]}
    measurements = {row["measurement_id"]: row for row in inventory["measurements"]}
    for table in ("materials", "devices", "layers", "measurements"):
        for row in inventory[table]:
            article[table].append({"publication_id": article_id, **row})
    for row in article["materials"]:
        convert_fields(row, "bandgap_value", "bandgap_unit", "eV")
    for row in article["devices"]:
        convert_fields(row, "active_area", "area_unit", "cm2")
    for order, row in enumerate(article["layers"], 1):
        row["layer_id"] = f"L{order:03d}"
        convert_fields(row, "layer_thickness", "thickness_unit", "nm")
    for row in article["measurements"]:
        convert_fields(row, "light_intensity", "intensity_unit", "mW/cm2")

    seen_sources = set()
    main_results = {}
    for candidate in candidates:
        row = normalize_result(candidate)
        device_id = row.get("device_id")
        if row["result_origin"] == "cited":
            row["device_id"] = row["measurement_id"] = row["material_id"] = None
        else:
            if device_id and device_id not in devices:
                raise ValueError(f"Неизвестный прибор {device_id}")
            measurement_id = row.get("measurement_id")
            device_ids = (measurements.get(measurement_id, {}).get("device_id") or "").split(";")
            if measurement_id and device_id not in (key.strip() for key in device_ids):
                raise ValueError(f"Измерение {measurement_id} не относится к прибору {device_id}")
            material_id = row.get("material_id") or devices.get(device_id, {}).get("absorber_material_id")
            if material_id and material_id not in materials:
                raise ValueError(f"Неизвестный материал {material_id}")
            row["material_id"] = material_id

        amount = row["normalized_value"]
        if amount is None:
            amount = (decimal(row.get("raw_value")), unit_key(row.get("raw_unit")))
        time = convert(row.get("time_point"), row.get("time_unit"), "h")
        if time is None:
            time = (decimal(row.get("time_point")), unit_key(row.get("time_unit")))
        context = (row["metric_name"], row["result_origin"], row.get("cited_publication_id"),
                   row.get("device_id"), row.get("material_id"), row.get("measurement_id"),
                   row.get("aggregation"), time, row["extraction_status"], amount)
        source = (context, row["source_page"], row.get("source_table"), row.get("source_figure"),
                  label_key(row.get("source_fragment")))
        if source in seen_sources:
            continue
        seen_sources.add(source)
        row["publication_id"] = article_id
        row["result_id"] = f"R{len(article['results']) + 1:04d}"
        row["duplicate_of"] = None
        if row.get("device_id") and row.get("measurement_id") and row["extraction_status"] == "extracted":
            row["duplicate_of"] = main_results.get(context)
            main_results.setdefault(context, row["result_id"])
        article["results"].append(row)
    return article


def validate_tables(tables):
    ids = defaultdict(set)
    for table, rows in tables.items():
        for row in rows:
            key = (row.get("publication_id"), row.get(IDS[table]))
            if not all(key) or key in ids[table]:
                raise ValueError(f"{table}: пустой или повторный ключ {key}")
            ids[table].add(key)

    references = {"devices": {"absorber_material_id": "materials"},
                  "layers": {"device_id": "devices"}, "measurements": {"device_id": "devices"},
                  "results": {"device_id": "devices", "measurement_id": "measurements",
                              "material_id": "materials", "duplicate_of": "results"},
                  "issues": {"record_ids": "results"}}
    excluded = set()
    for publication in tables["publications"]:
        if publication["in_scope"] is False:
            if not publication.get("exclusion_reason"):
                raise ValueError(f"{publication['publication_id']}: отсутствует причина исключения")
            excluded.add(publication["publication_id"])
    for table, columns in references.items():
        for row in tables[table]:
            article_id = row["publication_id"]
            if (article_id, article_id) not in ids["publications"] or article_id in excluded:
                raise ValueError(f"{article_id}: недопустимая строка {table}")
            for column, target in columns.items():
                values = (row.get(column) or "").split(";")
                for value in filter(None, (value.strip() for value in values)):
                    if (article_id, value) not in ids[target]:
                        raise ValueError(f"{article_id}: {table}.{column} ссылается на отсутствующий {value}")


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: str(row[key]).lower() if isinstance(row.get(key), bool) else row.get(key)
                             for key in columns})
