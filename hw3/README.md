# ДЗ 3. LoRA и вызов инструментов

Семенов Вадим, М05-604

На dev модель Qwen3.5-0.8B с адаптером LoRA верно выбрала функции и их аргументы в 80,67% запросов. Без адаптера и примеров в промпте точность составила 33%

[Условие](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools) · [Отчет и разбор ошибок](report.md) · [Результаты экспериментов](experiments.csv) · [Готовый адаптер](https://github.com/Vadim14032022/LLM-course-fall-2026/releases/tag/hw03-v1.0)

## Подготовка

### Linux с видеокартой NVIDIA

Перейдите в папку задания и создайте виртуальное окружение с Python 3.11

```bash
cd hw3
```

```bash
python -m venv .venv
source .venv/bin/activate
```

Если драйвер поддерживает только CUDA 12, сначала установите [PyTorch для CUDA 12.6](https://download.pytorch.org/whl/cu126/torch/)

```bash
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

Установите зависимости и подготовьте данные

```bash
python -m pip install -r requirements.txt
python prepare.py
```

### Colab

Выберите T4. Клонируйте репозиторий и перейдите в папку `hw3`. Если уже установлен `torch==2.14.1`, оставьте его

```python
%pip install -r requirements.txt
!python prepare.py
```

Запускайте скрипты через `!python`, например `!python predict.py ...`

## Запуск с готовым адаптером

Скачайте архив и распакуйте его в `adapters/`. В папке `adapters/final` появятся веса и конфигурация адаптера `lora_r16_all`

```bash
curl --fail --location https://github.com/Vadim14032022/LLM-course-fall-2026/releases/download/hw03-v1.0/hw03_lora_adapter.zip --output hw03_lora_adapter.zip
python -m zipfile -e hw03_lora_adapter.zip adapters
```

[Контрольная сумма архива](release_assets/SHA256SUMS)

Получите ответы обеих моделей на 500 тестовых запросов

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapters/final --input data/test_inputs.jsonl --output test_answers.jsonl
```

| Модель | Ответы |
| --- | --- |
| Базовая | [test_answers_base.jsonl](test_answers_base.jsonl) |
| С адаптером LoRA | [test_answers.jsonl](test_answers.jsonl) |

Каждая строка содержит идентификатор запроса и список вызовов

```json
{"id":"t_0001","calls":[{"name":"function","arguments":{"value":5}}]}
```

- `calls: []` означает, что модель не выбрала ни одного инструмента
- `calls: null` означает, что скрипт не смог разобрать ответ

Скрипт сохраняет типы аргументов без изменений

## Обучение

### Все эксперименты

```bash
python run_experiments.py
```

Скрипт сравнит базовую модель без примеров и с тремя примерами на dev. Затем обучит четыре адаптера и выберет тот, у которого выше доля точных совпадений с эталоном (exact match). Для базовой модели и лучшего адаптера скрипт сохранит ответы на тесте

| Файл | Содержимое |
| --- | --- |
| [configs/experiments.json](configs/experiments.json) | Настройки четырех вариантов |
| `execution/status.json` | Текущий этап и список завершенных этапов |
| [configs/selected.json](configs/selected.json) | Выбранный вариант и его результат на dev |

### Один адаптер

Выберите одну из четырех команд

```bash
python train.py --variant lora_r8_all
python train.py --variant lora_r16_all
python train.py --variant lora_r16_attention
python train.py --variant qlora_r16_all
```

Для обучения итогового адаптера в отдельной папке укажите `--output adapters/final`

```bash
python train.py --variant lora_r16_all --output adapters/final
```

## Проверка

После полного запуска экспериментов проверьте точность `lora_r16_all` на dev и запустите тесты. Исходный `score.py` из задания сохранит ошибки в `outputs/errors.jsonl`

```bash
python score.py --pred outputs/dev_lora_r16_all.jsonl --ref data/dev.jsonl --errors outputs/errors.jsonl
python -m unittest test_common
```

Проверьте файлы ответов и веса адаптеров, затем постройте [график сравнения](comparison.png)

```bash
python -m src.validate
python -m src.report_data
```

В `results/` хранятся метрики, контрольные суммы и результаты повторной генерации

## Условия эксперимента

| Параметр | Значение |
| --- | --- |
| Окружение | NVIDIA RTX 4080, 16 ГБ, CUDA 13.0, Python 3.11. [Версии пакетов](requirements-lock.txt) |
| Итоговый адаптер | LoRA, `r=16`, `alpha=32`, все линейные слои |
| Обучение | Одна эпоха, seed 42, эффективный размер батча 16, FP16 |
| Замороженные веса при обучении | FP32 для LoRA, NF4 с двойной квантизацией для QLoRA |
| Модель | `AutoModelForCausalLM`, ревизия `2fc06364715b967f1860aea9cf38778875588b17` |
| Генерация | Жадная, до 512 новых токенов, thinking выключен |

Для всех адаптеров, включая QLoRA, предсказания получены с неквантованной базовой моделью. Промпт и настройки генерации те же, что у базовой модели без примеров (zero-shot)

### Данные

Скрипт `prepare.py` скачивает `train`, `dev` и `test_inputs` из закрепленного коммита курса. Веса модели загружаются автоматически. Данные и веса базовой модели в репозиторий не входят

Все четыре адаптера обучались на одних и тех же примерах из `train`. Данные из `dev` и `test`, а также запросы, сгенерированные LLM, в обучении не использовались

Отрицательные примеры получены способом, который разрешен в задании. Скрипт удаляет из списка инструментов все функции из эталонного ответа и оставляет хотя бы один неподходящий инструмент. Запрос остается прежним, ответ меняется на `[]`

Для каждого отрицательного примера в `data/augmentation_provenance.jsonl` указаны идентификатор исходного запроса (`source_id`) и список удаленных функций (`removed_functions`)

Данные курса взяты из Salesforce/xlam-function-calling-60k, лицензия CC BY 4.0. Участие Codex в написании кода, проверке и оформлении работы описано в [отчете](report.md)
