# Token merging в UDT

Курсовая часть: смотрю, какие токены сливает обученный UDT-XL/2 и насколько
это слияние локальное. Апстрим из `third_party/UDT` не меняю — всё через
monkeypatch в `hooks.py`.

Гипотезы H1/H2 и метрики зафиксированы до основного прогона, см.
[`PROTOCOL.md`](PROTOCOL.md).

## Установка

```bash
cd experiments/udt_merging
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python \
    torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python \
    timm diffusers datasets scikit-learn statsmodels matplotlib pyarrow huggingface_hub
```

Чекпоинт: `checkpoints/udt/udt.pt` (2.7 ГБ, ключ `ema`). Изображения `data.py`
скачает при первом запуске (~430 МБ) в `.cache/data/`, потом работает офлайн.

## Запуск

```bash
source .venv/bin/activate

python tests/test_harness.py                  # хук и геометрия, CPU, ~10 c
python collect.py --n_images 200 \
    --t_grid 0.9,0.7,0.5,0.3,0.1 \
    --out results/run01.npz                   # ~45 c на GPU
python analyze_h1.py --data results/run01.npz
python analyze_h2.py --data results/run01.npz
python plots.py      --data results/run01.npz
```

Быстрая проверка без VAE и сети:

```bash
python collect.py --n_images 3 --t_grid 0.5 --no_vae --out results/smoke.npz
```

## Файлы

| Файл | Что делает |
|---|---|
| `udt_env.py` | пути и `sys.path` до апстрима |
| `hooks.py` | перехват `bipartite_soft_matching`, позиции токенов, индексы слияний |
| `sharpness.py` | карта резкости 16×16 по лапласиану |
| `data.py` | ImageNet val из parquet + кэш тензоров |
| `collect.py` | сбор данных по сетке `t` |
| `stats_utils.py` | группы, z-score, бутстрэп, перестановки, Cohen's d |
| `analyze_h1.py` | H1: d, OR, перестановочный нуль, Spearman/AUC |
| `analyze_h2.py` | H2: расстояния `src → dst` и нуль |
| `plots.py` | графики в `results/figs/` |
| `tests/test_harness.py` | офлайн-проверка хука, геометрии и отбора |

## Формат `results/*.npz`

По одной строке на токен-кандидат:

| Ключ | Тип | Смысл |
|---|---|---|
| `img` | int32 | индекс изображения |
| `t` | float32 | уровень шума |
| `layer` | int16 | слой энкодера (1..12) |
| `py`, `px` | int8 | координаты в сетке 16×16 |
| `sharp` | float32 | резкость патча 16×16 px |
| `sim` | float32 | max cosine similarity к другому набору |
| `absorbed` | bool | поглощён ли токен |

Пары слияния:

| Ключ | Тип | Смысл |
|---|---|---|
| `p_img`, `p_t`, `p_layer` | — | то же, что выше |
| `p_sy`, `p_sx` | int8 | координаты поглощённого токена |
| `p_dy`, `p_dx` | int8 | координаты принимающего токена |
| `p_dist` | float32 | расстояние в сетке |

`meta` — JSON с чекпоинтом, числом картинок, сеткой `t`, сидом, слоями и
флагом `no_vae`.

`analyze_h2.py` пишет рядом `results/*_h2.npz`: `dist`, `dist_null` (один
нулевой набор расстояний), `layer`, `img`, `null_means`.

## Как устроен перехват

`models/UDT.py` импортирует `bipartite_soft_matching` как атрибут модуля.
`MergeRecorder` временно подменяет его обёрткой, вызывает оригинал и достаёт
`src_idx/dst_idx/unm_idx` из замыкания `merge`. Позиции токенов ведутся
отдельным массивом и переставляются так же, как в апстриме:
`cat([B, A[unm]])`. Поэтому координаты остаются верными на всех 12 слоях.

`tests/test_harness.py` проверяет 256 → 112 токенов, отсутствие потерь и
дублей позиций, совпадение `absorbed` с top-r по `sim`, снятие хука при
исключении и индексацию карты резкости.
