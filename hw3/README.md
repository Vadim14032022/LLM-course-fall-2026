# Семенов Вадим, М05-604. ДЗ 3: LoRA и вызов инструментов

Обучение адаптеров Qwen3.5-0.8B для выбора функций и аргументов в JSON. [Исходное задание](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools)

Итоговый вариант: LoRA r=16, alpha=32, все линейные слои, одна эпоха. На dev получено 80.67% exact match против 33% у zero-shot baseline. Полная таблица и разбор ошибок находятся в [отчете](report.md)

## Окружение

Все команды выполняются из папки `hw3`:

```bash
cd hw3
```

Эксперименты выполнены на Python 3.11 и NVIDIA RTX 4080 16 ГБ. Обучение использует FP16, а не BF16. В обычной LoRA замороженные веса базы хранятся в FP32, в QLoRA используется NF4 с двойной квантизацией. Для Colab можно оставить уже установленный `torch==2.14.1`, как в окружении преподавателя. Базовая модель закреплена на ревизии `2fc06364715b967f1860aea9cf38778875588b17`. Используется `AutoModelForCausalLM` и при обучении, и при предсказании. Генерация жадная, thinking выключен, лимит 512 новых токенов. Параметры промпта и генерации одинаковы у zero-shot baseline и адаптеров. Инференс всех адаптеров выполняется с неквантованной базой, в том числе у варианта QLoRA

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
```

Если драйвер поддерживает только CUDA 12, перед установкой остальных зависимостей используйте `python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126`. [Официальные сборки PyTorch](https://download.pytorch.org/whl/cu126/torch/) содержат эту версию для Python 3.11. `requirements-lock.txt` фиксирует полное окружение фактического прогона на RTX 4080 с CUDA 13.0

В Colab выберите GPU T4, клонируйте репозиторий и перейдите в папку `hw3`. Шаги создания и активации venv там можно пропустить, зависимости устанавливаются через `%pip install -r requirements.txt`, скрипты запускаются через `!python prepare.py` и `!python predict.py ...`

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

Для отдельного повторного обучения итогового адаптера в новом каталоге:

```bash
python train.py --variant lora_r16_all --output adapters/final
```

У всех вариантов одинаковые обучающие примеры, seed, число эпох и эффективный batch. Для negative-примеров удаляются все вызываемые функции из исходного списка инструментов train-примера; остается хотя бы один инструмент-дистрактор, запрос не меняется, ответ становится `[]`. Это преобразование разрешено условием. Происхождение каждой строки записывается в `data/augmentation_provenance.jsonl`. Ни генерация новых запросов через LLM, ни dev/test для обучения не используются

## Получение ответов

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapters/final --input data/test_inputs.jsonl --output test_answers.jsonl
```

[Итоговый адаптер в GitHub Release](https://github.com/Vadim14032022/LLM-course-fall-2026/releases/tag/hw03-v1.0). Загрузка и распаковка перед второй командой:

```bash
curl --fail --location https://github.com/Vadim14032022/LLM-course-fall-2026/releases/download/hw03-v1.0/hw03_lora_adapter.zip --output hw03_lora_adapter.zip
python -m zipfile -e hw03_lora_adapter.zip adapters
```

Архив содержит каталог `final` с весами адаптера и конфигурацией. Базовая модель скачивается отдельно автоматически по закрепленной ревизии. Выбранная конфигурация записана в `configs/selected.json`. Контрольная сумма архива находится в `release_assets/SHA256SUMS`

Каждая строка имеет вид `{"id":"t_0001","calls":[{"name":"function","arguments":{"value":5}}]}`. Если JSON не разобран, записывается `calls: null`; если инструмент не нужен, `calls: []`. Типы аргументов не исправляются и не угадываются

## Оценка

```bash
python score.py --pred outputs/dev_lora_r16_all.jsonl --ref data/dev.jsonl --errors outputs/errors.jsonl
python -m unittest test_common
```

После полного прогона экспериментов можно повторить проверку файлов и построение графика:

```bash
python -m src.validate
python -m src.report_data
```

`score.py` взят из задания без изменений. Фактические результаты находятся в [experiments.csv](experiments.csv) и [report.md](report.md). В `results/` сохранены метрики, контрольные суммы и результат повторного инференса. Файлы `test_answers_base.jsonl` и `test_answers.jsonl` содержат ответы на все 500 тестовых запросов

Данные основаны на Salesforce/xlam-function-calling-60k, лицензия CC BY 4.0; используются только предоставленные курсом части. Помощь Codex в написании кода, проверке и оформлении работы указана в отчете
