# LLM-course-fall-2026

[ДЗ 1](hw1/README.md)

# Семенов Вадим, М05-604. ДЗ 3: LoRA и вызов инструментов

Обучение адаптеров Qwen3.5-0.8B для выбора функций и аргументов в JSON. [Исходное задание](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools)

## Окружение

Python 3.11, NVIDIA GPU. Базовая модель закреплена на ревизии `2fc06364715b967f1860aea9cf38778875588b17`. Используется `AutoModelForCausalLM` и при обучении, и при предсказании. Генерация жадная, thinking выключен, лимит 512 новых токенов. Параметры промпта и генерации одинаковы у zero-shot baseline и адаптеров

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
```

`prepare.py` скачивает только выданные в задании train, dev и test inputs с закрепленной ревизии курса. Файлы данных и веса базовой модели не входят в репозиторий

## Обучение и эксперименты

```bash
python run_experiments.py
```

Команда выполняет базовые замеры zero-shot и с тремя примерами на dev, получает test-ответы baseline, обучает четыре варианта, оценивает их на dev, выбирает итоговый вариант и получает его test-ответы. Конфигурации находятся в `configs/experiments.json`. Ход выполнения сохраняется в `execution/status.json`

Отдельное обучение:

```bash
python train.py --variant lora_r8_all
python train.py --variant lora_r16_all
python train.py --variant lora_r16_attention
python train.py --variant qlora_r16_all
```

У всех вариантов одинаковые обучающие примеры, seed, число эпох и эффективный batch. Для negative-примеров удаляются все вызываемые функции из исходного списка инструментов train-примера; остается хотя бы один инструмент-дистрактор, запрос не меняется, ответ становится `[]`. Это преобразование разрешено условием. Происхождение каждой строки записывается в `data/augmentation_provenance.jsonl`. Ни генерация новых запросов через LLM, ни dev/test для обучения не используются

## Получение ответов

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapters/lora_r16_all --input data/test_inputs.jsonl --output test_answers.jsonl
```

Путь адаптера во второй команде нужно заменить итоговым вариантом из `configs/selected.json`. Ссылка на опубликованный итоговый адаптер будет указана после завершения экспериментов

Каждая строка имеет вид `{"id":"t_0001","calls":[{"name":"function","arguments":{"value":5}}]}`. Если JSON не разобран, записывается `calls: null`; если инструмент не нужен, `calls: []`. Типы аргументов не исправляются и не угадываются

## Оценка

```bash
python score.py --pred outputs/dev_lora_r16_all.jsonl --ref data/dev.jsonl --errors outputs/errors.jsonl
python -m unittest test_common
```

`score.py` взят из задания без изменений. Файлы `experiments.csv`, `test_answers_base.jsonl`, `test_answers.jsonl` и `report.md` формируются по фактическим результатам экспериментов

Данные основаны на Salesforce/xlam-function-calling-60k, лицензия CC BY 4.0; используются только предоставленные курсом части. Помощь Codex в написании кода, проверке и оформлении работы указана в отчете
