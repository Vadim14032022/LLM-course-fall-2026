# ДЗ 4. DPO и GRPO

Семенов Вадим, М05-604

На dev модель с адаптером DPO решила 144 задачи из 300. С адаптером GRPO она решила 130 задач, а без адаптера 126

[Результаты проверок](https://github.com/Vadim14032022/LLM-course-fall-2026/blob/main/hw4/results/check.json) · [Метрики вариантов](https://github.com/Vadim14032022/LLM-course-fall-2026/blob/main/hw4/results/metrics.json) · [Награды по шагам](https://github.com/Vadim14032022/LLM-course-fall-2026/blob/main/hw4/results/rewards.csv)

[Условие и критерии оценки](https://github.com/Dustin-RS/LLM_MIPT/tree/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw04_dpo_grpo) · [Отчет](report.md) · [Таблица экспериментов](experiments.csv) · [Кривая награды](reward_curve.png)

## Запуск

### Подготовка

Перейдите в папку `hw4`

- **Linux с видеокартой NVIDIA.** Эксперименты проводились с Python 3.11 и PyTorch 2.14.1
- **Colab.** Выберите T4. Установите зависимости командой `%pip install -r requirements.txt`. Для запуска скриптов используйте `!python`

```bash
python -m pip install -r requirements.txt
python prepare.py
```

`prepare.py` загружает три файла из закрепленного коммита курса и сверяет контрольные суммы SHA256. Данные нужны и для запуска с готовыми адаптерами

Базовая модель [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) загрузится автоматически

### Готовые адаптеры

Скачайте и распакуйте [DPO](https://github.com/Vadim14032022/LLM-course-fall-2026/releases/download/hw04-v1.0/dpo.zip) и [GRPO](https://github.com/Vadim14032022/LLM-course-fall-2026/releases/download/hw04-v1.0/grpo.zip) из [релиза hw04-v1.0](https://github.com/Vadim14032022/LLM-course-fall-2026/releases/tag/hw04-v1.0). В каждом архиве есть конфигурация PEFT и веса LoRA

```bash
mkdir -p adapters
curl -fL https://github.com/Vadim14032022/LLM-course-fall-2026/releases/download/hw04-v1.0/dpo.zip -o adapters/dpo.zip
curl -fL https://github.com/Vadim14032022/LLM-course-fall-2026/releases/download/hw04-v1.0/grpo.zip -o adapters/grpo.zip
python -m zipfile -e adapters/dpo.zip adapters
python -m zipfile -e adapters/grpo.zip adapters
```

### Ответы на тесте

Запустите базовую модель и обе модели с адаптерами. Для DPO выбран `dpo_one` после одной эпохи с β = 0.1

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
python predict.py --adapter adapters/dpo_one --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
python predict.py --adapter adapters/grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl
```

| Поле | Содержимое |
| --- | --- |
| `text` | Полный ответ модели без исправлений |
| `answer` | Число, которое извлекла функция `score.extract_answer`, или `null`, если извлечь число не удалось |

## Обучение

### Полный запуск

После установки зависимостей запустите обучение и проверку в чистой копии проекта

```bash
python run.py
python check.py
```

### Повторный запуск

- **Продолжить эксперимент.** Сохраните `runs/` и `adapters/` и снова запустите `python run.py`. Скрипт пропустит этапы, для которых уже есть выходные файлы
- **Начать с нуля.** Запустите `python run.py` в чистой копии проекта без `runs/` и `adapters/`. Скрипт заново создаст все три файла с ответами на тест

### Запуск по этапам

**1. Подготовьте пары для DPO**

Получите ответы базовой модели на dev без примера и с одним примером. Затем запустите `pairs.py` на обучающей выборке

```bash
python predict.py --zero-shot --adapter none --input data/dev.jsonl --output runs/dev_zero.jsonl
python predict.py --adapter none --input data/dev.jsonl --output runs/dev_base.jsonl
python pairs.py
```

В `runs/groups.jsonl` скрипт сохранит группы ответов базовой модели. Пары предпочтений попадут в `runs/pairs.jsonl`

**2. Обучите адаптеры**

```bash
python train.py dpo
python train.py dpo_alt
python train.py dpo_short
python train.py dpo_one
python train.py grpo
```

Все варианты DPO начинают обучение с одних и тех же весов базовой модели

| Вариант | Параметры обучения |
| --- | --- |
| `dpo` и `dpo_alt` | Различаются только значением β (0.1 и 0.3 соответственно) |
| `dpo_short` | Одна пара на группу, в которой есть и верные, и ошибочные решения. В пару входят самое короткое верное и самое длинное ошибочное решение |
| `dpo_one` | Одна эпоха на исходных парах |

Ответы и награды GRPO хранятся в `runs/grpo/rewards.jsonl`

**3. Сравните модели на dev**

Последние две команды сравнивают `dpo_one` и `grpo` с базовой моделью. Для следующего шага понадобятся [команды для тестовой выборки](#ответы-на-тесте)

```bash
python predict.py --adapter adapters/dpo --input data/dev.jsonl --output runs/dev_dpo.jsonl
python predict.py --adapter adapters/dpo_alt --input data/dev.jsonl --output runs/dev_dpo_alt.jsonl
python predict.py --adapter adapters/dpo_short --input data/dev.jsonl --output runs/dev_dpo_short.jsonl
python predict.py --adapter adapters/dpo_one --input data/dev.jsonl --output runs/dev_dpo_one.jsonl
python predict.py --adapter adapters/grpo --input data/dev.jsonl --output runs/dev_grpo.jsonl
python score.py --pred runs/dev_dpo_one.jsonl --ref data/dev.jsonl --base runs/dev_base.jsonl
python score.py --pred runs/dev_grpo.jsonl --ref data/dev.jsonl --base runs/dev_base.jsonl
```

### Проверка

Сначала получите ответы всех трех моделей на тесте

| Команда | Что делает |
| --- | --- |
| `python evaluate.py` | Считает метрики и строит график награды |
| `python check.py` | Проверяет, как собраны пары DPO, сверяет формат ответов и идентификаторы задач. Создает архивы обоих адаптеров, загружает из них веса и повторяет генерацию на 64 случайных задачах теста |

Откройте `results/`, чтобы посмотреть метрики и результаты проверки

## Данные и генерация

Задачи взяты из openai/gsm8k, лицензия MIT. Все модели получают вопрос из поля `question` по одному шаблону

В промпте один пример из `train` без разметки вычислений в двойных угловых скобках. Это задача `tr_0022`. Она не входит в 320 задач для обучения. Для предварительного замера на dev без примера использован ключ `--zero-shot`

| Параметр | Значение |
| --- | --- |
| Загрузка модели | `AutoModelForCausalLM`. Скрипт объединяет адаптер с базовой моделью в памяти |
| Размер батча | 32 задачи |
| Генерация | Жадная, до 256 новых токенов, thinking выключен |
