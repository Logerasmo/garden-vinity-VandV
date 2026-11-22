"""Build the photovoltaic dataset. The default command processes the test split."""

import argparse
import logging
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

from pypdf.errors import PdfReadError

from annotation import annotate_article
from llm import ModelError, Ollama, OpenAI
from pdf_input import CaseData, load_json, pdf_hash, prepare_pdf, save_json
from records import METRIC_UNITS, TABLES, validate_tables, write_csv
from score_dev import compare, read_csv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "dataset-data"

TABLE_PURPOSE = {
    "publications": "Публикации корпуса, включая исключённые",
    "materials": "Поглотители и их характеристики",
    "devices": "Приборы и варианты образцов",
    "layers": "Слои приборов в порядке от подложки",
    "measurements": "Условия ВАХ, EQE, MPP и стабильности",
    "results": "Извлечённые значения и их источники",
    "issues": "Замечания существующего проверочного модуля",
}


def log(message):
    print(message, flush=True)


def select_articles(case, split, requested):
    available = case.article_ids(split)
    if not requested:
        return available
    missing = set(requested) - set(available)
    if missing:
        raise ValueError(f"В {split} не найдены статьи {', '.join(sorted(missing))}")
    return sorted(set(requested))


def process(case, args, ids, work):
    only_prepare = args.command == "prepare"
    provider = None
    if not only_prepare:
        if args.provider == "ollama":
            provider = Ollama(args.model, args.timeout, url=args.ollama_url, threads=args.cpu_threads,
                              context=args.context, max_output=args.max_output)
            log(f"Ollama: {provider.model}, {args.cpu_threads} потока CPU на запрос, контекст {args.context}")
        else:
            provider = OpenAI(args.model, args.timeout, max_output=args.max_output)
    failed = []
    total_seconds, completed = 0.0, 0
    for index, article_id in enumerate(ids, 1):
        log(f"[{args.split} {index}/{len(ids)}] {article_id}")
        start = time.monotonic()
        error_path = work / "errors" / f"{article_id}.json"
        try:
            pdf = case.pdf(args.split, article_id)
            document = prepare_pdf(pdf, work / "pages" / f"{article_id}.json")
            if only_prepare:
                log(f"  {len(document['pages'])} страниц")
            else:
                result = annotate_article(article_id, document, pdf, work, provider, chunk_chars=args.chunk_chars,
                                          refresh=args.refresh, vision=args.vision, log=log)
                log(f"  {len(result['tables']['results'])} результатов, {len(result['review'])} для перепроверки")
            error_path.unlink(missing_ok=True)
        except (OSError, ValueError, KeyError, PdfReadError, ModelError) as error:
            save_json(error_path, {"article_id": article_id, "error": str(error)})
            if isinstance(error, ModelError) and error.fatal:
                raise
            failed.append(article_id)
            log(f"  Ошибка: {error}")
            continue
        elapsed = time.monotonic() - start
        if elapsed >= 1 and not only_prepare:
            total_seconds += elapsed
            completed += 1
            if index < len(ids):
                eta = total_seconds / completed * (len(ids) - index)
                log(f"  оценка оставшегося времени: {eta / 60:.1f} мин")
    if failed:
        raise ValueError(f"Не завершены: {', '.join(failed)}. Повторите запуск с тем же --work.")


def passport(split, tables, headers, stats, review_count, has_issues):
    included = sum(row["in_scope"] for row in tables["publications"])
    states = Counter(row["extraction_status"] for row in tables["results"])
    origins = Counter(row["result_origin"] for row in tables["results"])
    models = sorted({f"{item['provider']}/{item['model']}" for item in stats})
    lines = [
        "# Паспорт датасета тонкоплёночных солнечных элементов", "",
        f"Выборка `{split}`. Публикаций **{len(tables['publications'])}**, в предметной области **{included}**.",
        "Включены изготовленные однопереходные приборы с измеренными фотоэлектрическими характеристиками.",
        "Модели разметки — " + (", ".join(models) or "нет данных") + ".",
        f"Результатов **{len(tables['results'])}**, записей для перепроверки **{review_count}**.",
        "Статусы — " + (", ".join(f"`{k}` {v}" for k, v in sorted(states.items())) or "нет записей") + ".",
        "Происхождение — " + (", ".join(f"`{k}` {v}" for k, v in sorted(origins.items())) or "нет записей") + ".",
        f"Замечаний **{len(tables['issues'])}**. " + ("Подключена выгрузка готового модуля." if has_issues else
            "Таблица `issues.csv` содержит заголовки шаблона. Выгрузку готового модуля можно добавить через `--issues`."),
        "", "## Таблицы", "", "| Таблица | Назначение | Строк |", "| --- | --- | --- |",
    ]
    for table in TABLES:
        lines.append(f"| `{table}.csv` | {TABLE_PURPOSE[table]} | {len(tables[table])} |")
    lines.extend(["", "- Ключ дочерней строки состоит из `publication_id` и локального ID. "
                  "Материал связан с прибором, прибор со слоями и измерениями, результат с прибором и измерением. "
                  "`issues.record_ids` и `results.duplicate_of` указывают на результаты той же статьи.",
                  "- Пустая ячейка обозначает неизвестное или неприменимое значение. `source_page` — номер страницы "
                  "PDF с 1. Ссылки проверяются по тексту, а для изображений разметка подтверждается визуальным проходом модели.",
                  "- Количественные поля и номера страниц записаны десятичными числами, логические поля — `true` и `false`. "
                  "Остальные значения представлены текстом. Единицы заданы соответствующими полями.",
                  "- Исходные числа хранятся отдельно. Нормализованные единицы результатов — " +
                  ", ".join(f"`{metric}` в `{unit}`" for metric, unit in METRIC_UNITS.items()) + ".",
                  "", "## Колонки шаблона", ""])
    for table in TABLES:
        lines.append(f"- `{table}.csv` — " + ", ".join(f"`{column}`" for column in headers[table]))
    return "\n".join(lines) + "\n"


def build(case, split, ids, work, output, issues):
    combined = {table: [] for table in TABLES}
    stats, review = [], []
    for article_id in ids:
        path = work / "articles" / f"{article_id}.json"
        if not path.is_file():
            raise ValueError(f"{article_id}: сначала выполните annotate или run для {split}")
        article = load_json(path)
        if article["pdf_hash"] != pdf_hash(case.pdf(split, article_id)):
            raise ValueError(f"{article_id}: PDF изменился после разметки")
        if [row["publication_id"] for row in article["tables"]["publications"]] != [article_id]:
            raise ValueError(f"{article_id}: несовпадение идентификатора публикации")
        for table in TABLES:
            combined[table].extend(article["tables"][table])
        stats.extend(article["stats"])
        review.extend({"publication_id": article_id, **item} for item in article["review"])

    headers = {table: case.csv(f"submission_template/{table}.csv")[0] for table in TABLES}
    if issues:
        combined["issues"] = read_csv(issues)
    validate_tables(combined)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dataset-build-", dir=output.parent) as directory:
        staging = Path(directory)
        for table in TABLES:
            write_csv(staging / f"{table}.csv", headers[table], combined[table])
        (staging / "DATASET_PASSPORT.md").write_text(passport(split, combined, headers, stats, len(review), bool(issues)),
                                                   encoding="utf-8")
        output.mkdir(parents=True, exist_ok=True)
        for file in staging.iterdir():
            file.replace(output / file.name)
    save_json(work / "review.json", review)
    log(f"{split}: {len(ids)} публикаций, {len(combined['results'])} результатов → {output}")
    if review:
        log(f"Перепроверка: {len(review)} записей → {work / 'review.json'}")


def percentage(value):
    return "—" if value is None else f"{value:.1%}"


def score(case, output, work, requested):
    report = compare(case, output, requested)
    log(f"dev_gold: {report['scope_correct']}/{len(report['article_ids'])} правильных решений о включении")
    log(f"Результатов: {report['predicted_results']} извлечено, {report['expected_results']} в эталоне")
    for key, title in (("numeric_match", "Число и единица"), ("context_match", "Число, единица и контекст")):
        row = report[key]
        log(f"{title}: {row['matched']} совпадений, precision {percentage(row['precision'])}, "
            f"recall {percentage(row['recall'])}, та же страница у {row['same_page']}")
    path = work / "score.json"
    save_json(path, report)
    log(f"Отчёт → {path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="run", choices=("run", "prepare", "annotate", "build", "score"),
                        help="по умолчанию подготовка PDF, разметка и сборка")
    parser.add_argument("--case", type=Path, default=PROJECT_ROOT / "case",
                        help="материалы кейса, по умолчанию case/ в проекте")
    parser.add_argument("--split", choices=("dev", "test"), help="test по умолчанию, dev для разработки и score")
    parser.add_argument("--id", action="append", help="ограничить запуск одной статьёй, можно повторять")
    parser.add_argument("--work", type=Path, default=DATA_DIR / "work",
                        help="кэш, разметка и отчёты, по умолчанию dataset-data/work")
    parser.add_argument("--out", type=Path, help="каталог CSV, по умолчанию dataset-data/output/<split>")
    parser.add_argument("--provider", choices=("ollama", "openai"), default="ollama", help="по умолчанию Ollama")
    parser.add_argument("--model", help="Ollama: qwen3.5:9b или DATASET_OLLAMA_MODEL. OpenAI: DATASET_OPENAI_MODEL")
    parser.add_argument("--ollama-url", help="адрес Ollama, по умолчанию OLLAMA_HOST или http://127.0.0.1:11434")
    parser.add_argument("--cpu-threads", type=int, default=min(4, max(1, (os.cpu_count() or 4) // 2)),
                        help="потоки CPU для одного запроса Ollama")
    parser.add_argument("--context", type=int, default=4096, help="контекст Ollama в токенах")
    parser.add_argument("--timeout", type=int, default=420, help="секунды на запрос")
    parser.add_argument("--max-output", type=int, help="предельное число токенов ответа")
    parser.add_argument("--chunk-chars", type=int, help="приблизительный размер блока PDF")
    parser.add_argument("--no-vision", dest="vision", action="store_false", help="пропустить перепроверку изображений")
    parser.add_argument("--refresh", action="store_true", help="заново разметить выбранные статьи")
    parser.add_argument("--issues", type=Path, help="готовый issues.csv для этой выгрузки")
    args = parser.parse_args(argv)
    if args.max_output is None:
        args.max_output = 2048 if args.provider == "ollama" else 4096
    if args.chunk_chars is None:
        args.chunk_chars = 4800 if args.provider == "ollama" else 9500
    args.split = args.split or ("dev" if args.command == "score" else "test")
    if args.command == "score" and args.split != "dev":
        parser.error("score работает с dev_gold для split dev")
    if min(args.timeout, args.max_output, args.chunk_chars, args.cpu_threads, args.context) < 1:
        parser.error("лимиты должны быть положительными")
    args.work = args.work.expanduser().resolve() / args.split
    args.out = (args.out or DATA_DIR / "output" / args.split).expanduser().resolve()
    return args


def main(argv=None):
    args = parse_args(argv)
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    try:
        with CaseData(args.case) as case:
            if args.command == "score":
                score(case, args.out, args.work, args.id)
                return 0
            ids = select_articles(case, args.split, args.id)
            if args.command in {"prepare", "annotate", "run"}:
                log(f"Рабочие файлы → {args.work}")
                if args.command == "run":
                    log(f"Итоговые CSV → {args.out}")
                process(case, args, ids, args.work)
            if args.command in {"build", "run"}:
                build(case, args.split, ids, args.work, args.out, args.issues)
            if args.command == "run" and args.split == "dev":
                score(case, args.out, args.work, ids)
    except (OSError, ValueError, KeyError, PdfReadError, BadZipFile, ModelError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Остановлено. Повторите запуск с тем же --work, чтобы продолжить.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    raise SystemExit(main())
