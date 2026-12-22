# Семенов Вадим, М05-604, ДЗ 4

[Условие и критерии оценки](https://github.com/Dustin-RS/LLM_MIPT/tree/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw04_dpo_grpo) · [Отчет](report.md) · [Таблица экспериментов](experiments.csv) · [Кривая награды](reward_curve.png)

На dev итоговый DPO решил 144 из 300 задач, GRPO 130, база 126. Отдельно сохранены [результаты проверок](results/check.json), [метрики вариантов](results/metrics.json) и [награды по шагам](results/rewards.csv)

## Подготовка

Команды выполняются из папки `hw4` на Linux с NVIDIA GPU. В использованном окружении Python 3.11 и PyTorch 2.14.1. В Colab выберите T4 и выполняйте команды из этой папки через `!python`. Для установки в активное ядро используйте `%pip install -r requirements.txt`

```bash
python -m pip install -r requirements.txt
python prepare.py
```

Скрипт загружает только три файла из закрепленного коммита курса и сверяет SHA256. Он нужен и перед отдельным запуском предсказаний. В основном промпте один пример из train, задача `tr_0022`, без разметки вычислений в двойных угловых скобках. В 320 задач для обучения она не входит. Промпт строится по полю `question` целевой записи. Все модели используют один и тот же шаблон. Ключ `--zero-shot` использован только для предварительного замера на dev без демонстрации

Базовая модель [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) загружается автоматически. Данные в задании взяты из openai/gsm8k, MIT

## Готовые адаптеры и предсказания

Итоговый DPO обучен одну эпоху с β = 0.1 (`dpo_one`). Архивы [DPO](https://github.com/Vadim14032022/LLM-course-fall-2026/releases/download/hw04-v1.0/dpo.zip) и [GRPO](https://github.com/Vadim14032022/LLM-course-fall-2026/releases/download/hw04-v1.0/grpo.zip) содержат конфигурацию PEFT и обученные веса LoRA. Для загрузки из [релиза hw04-v1.0](https://github.com/Vadim14032022/LLM-course-fall-2026/releases/tag/hw04-v1.0) и запуска в чистой папке после подготовки данных выполните

```bash
mkdir -p adapters
curl -fL https://github.com/Vadim14032022/LLM-course-fall-2026/releases/download/hw04-v1.0/dpo.zip -o adapters/dpo.zip
curl -fL https://github.com/Vadim14032022/LLM-course-fall-2026/releases/download/hw04-v1.0/grpo.zip -o adapters/grpo.zip
python -m zipfile -e adapters/dpo.zip adapters
python -m zipfile -e adapters/grpo.zip adapters
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapters/dpo_one --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter adapters/grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
```

При генерации используется `AutoModelForCausalLM`, адаптер объединяется с базой в памяти. По умолчанию в пачке 32 задачи, лимит 256 новых токенов, thinking выключен, выбор токенов жадный. Полный текст и число из `score.extract_answer` записываются без исправления ответа. Отсутствие числа дает `null`

## Повторное обучение

Полный запуск в чистом каталоге после установки зависимостей

```bash
python run.py
python check.py
```

Можно выполнить этапы по отдельности. В этом случае сохраните `runs/` и `adapters/` между сессиями. В `runs/groups.jsonl` лежат группы ответов базы, в `runs/pairs.jsonl` пары предпочтений, в `runs/grpo/rewards.jsonl` тексты и награды для каждой генерации. Все версии DPO начинают с одной базы. Варианты `dpo` и `dpo_alt` различаются только β (0.1 и 0.3). В `dpo_short` для каждой смешанной группы выбирается одна пара по длине решений. В `dpo_one` используются исходные пары и одна эпоха

```bash
python predict.py --zero-shot --adapter none --input data/dev.jsonl --output runs/dev_zero.jsonl
python predict.py --adapter none --input data/dev.jsonl --output runs/dev_base.jsonl
python pairs.py
python train.py dpo
python train.py dpo_alt
python train.py dpo_short
python train.py dpo_one
python train.py grpo
python predict.py --adapter adapters/dpo --input data/dev.jsonl --output runs/dev_dpo.jsonl
python predict.py --adapter adapters/dpo_alt --input data/dev.jsonl --output runs/dev_dpo_alt.jsonl
python predict.py --adapter adapters/dpo_short --input data/dev.jsonl --output runs/dev_dpo_short.jsonl
python predict.py --adapter adapters/dpo_one --input data/dev.jsonl --output runs/dev_dpo_one.jsonl
python predict.py --adapter adapters/grpo --input data/dev.jsonl --output runs/dev_grpo.jsonl
python score.py --pred runs/dev_dpo_one.jsonl --ref data/dev.jsonl --base runs/dev_base.jsonl
python score.py --pred runs/dev_grpo.jsonl --ref data/dev.jsonl --base runs/dev_base.jsonl
```

После трех команд предсказания на тесте из предыдущего раздела выполните `python evaluate.py` для расчета метрик и построения графика. Скрипт `python check.py` сверяет происхождение пар, проверяет формат и идентификаторы, упаковывает оба адаптера и повторяет генерацию из архивов на случайной подвыборке из 64 задач. Файлы с метриками сохраняются в `results/`

`run.py` пропускает уже выполненные этапы по наличию выходных файлов. Для независимого обучения используйте чистую папку без предыдущих каталогов `runs/` и `adapters/`. Готовые тестовые ответы при таком запуске будут заново сгенерированы
