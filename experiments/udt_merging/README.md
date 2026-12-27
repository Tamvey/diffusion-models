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

Проверка H1 на второй метрике резкости:

```bash
python collect.py --n_images 200 \
    --t_grid 0.9,0.7,0.5,0.3,0.1 \
    --out results/run01_grad.npz
python analyze_h1.py --data results/run01_grad.npz --sharp-key sharp
python analyze_h1.py --data results/run01_grad.npz --sharp-key sharp_grad
python plots.py      --data results/run01_grad.npz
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
| `sharpness.py` | карты резкости 16×16: лапласиан и градиент |
| `data.py` | ImageNet val из parquet + кэш тензоров |
| `collect.py` | сбор данных по сетке `t` |
| `stats_utils.py` | группы, z-score, бутстрэп, перестановки, Cohen's d |
| `analyze_h1.py` | H1: d, OR, перестановочный нуль, Spearman/AUC |
| `analyze_h2.py` | H2: расстояния `src → dst` и нуль |
| `compare_seeds.py` | сравнение H1/H2 для `seed=0` и `seed=1` |
| `overlay_merges.py` | overlay слияний `src → dst` на реальные изображения |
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
| `sharp` | float32 | резкость патча: дисперсия лапласиана |
| `sharp_grad` | float32 | резкость патча: средняя норма градиента |
| `sim` | float32 | max cosine similarity к другому набору |
| `absorbed` | bool | поглощён ли токен |

Пары слияния:

| Ключ | Тип | Смысл |
|---|---|---|
| `p_img`, `p_t`, `p_layer` | — | то же, что выше |
| `p_sy`, `p_sx` | int8 | координаты поглощённого токена |
| `p_dy`, `p_dx` | int8 | координаты принимающего токена |
| `p_dist` | float32 | расстояние в сетке |

`meta` — JSON с чекпоинтом, числом картинок, сеткой `t`, сидом, слоями,
списком метрик резкости и флагом `no_vae`.

`analyze_h2.py` пишет рядом `results/*_h2.npz`: `dist`, `dist_null` (один
нулевой набор расстояний), `layer`, `img`, `null_means`.

## Вторая метрика (exploratory)

`sharp` — дисперсия лапласиана, `sharp_grad` — средняя норма градиента.
Это проверка после основного H1, а не вторая пре-регистрированная гипотеза.

На `run01_grad.npz` обе метрики дают отрицательный эффект, gradient — сильнее:

| Метрика | Cohen's d | 95% CI | p | OR на 1 SD |
|---|---|---|---|---|
| лапласиан | −0.067 | [−0.088; −0.046] | 0.0033 | 0.928 |
| градиент | −0.219 | [−0.240; −0.196] | 0.0033 | 0.797 |

Тренд по `t` у градиента: −0.316 (t=0.1), −0.308, −0.255, −0.158, −0.056
(t=0.9). График: `results/figs/h1_metric_compare.png`.

## Репликация на второй выборке

```bash
python collect.py --n_images 200 \
    --t_grid 0.9,0.7,0.5,0.3,0.1 \
    --seed 1 \
    --out results/run02.npz
python analyze_h1.py --data results/run02.npz --sharp-key sharp
python analyze_h1.py --data results/run02.npz --sharp-key sharp_grad
python analyze_h2.py --data results/run02.npz
python compare_seeds.py
```

`compare_seeds.py` пишет `results/replication.md` и
`results/figs/h1_replication.png`. Сводка:

| seed | лапласиан, d | градиент, d | H2, среднее |
|---|---|---|---|
| 0 | −0.067 | −0.219 | 1.557 |
| 1 | −0.059 | −0.206 | 1.553 |

Знак, порядок эффекта и выводы H1/H2 на второй выборке сохраняются.

## Overlay слияний

```bash
python overlay_merges.py --data results/run01.npz \
    --images 0,1,2 --t 0.5 --layer 1
```

Рисует исходное изображение с сеткой 16×16: красные патчи — поглощённые
токены (`src`), синие — принимающие (`dst`), стрелки — пары слияния.
Результат: `results/figs/h2_overlay.png`.

## Как устроен перехват

`models/UDT.py` импортирует `bipartite_soft_matching` как атрибут модуля.
`MergeRecorder` временно подменяет его обёрткой, вызывает оригинал и достаёт
`src_idx/dst_idx/unm_idx` из замыкания `merge`. Позиции токенов ведутся
отдельным массивом и переставляются так же, как в апстриме:
`cat([B, A[unm]])`. Поэтому координаты остаются верными на всех 12 слоях.

`tests/test_harness.py` проверяет 256 → 112 токенов, отсутствие потерь и
дублей позиций, совпадение `absorbed` с top-r по `sim`, снятие хука при
исключении и индексацию карты резкости.

## Источники

U-Net и DDPM — в [`src/diffusion_models/README.md`](../../src/diffusion_models/README.md#references).

```bibtex
@inproceedings{peebles2023dit,
  title={Scalable Diffusion Models with Transformers},
  author={Peebles, William and Xie, Saining},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  year={2023}
}

@inproceedings{tian2024udit,
  title={U-DiTs: Downsample Tokens in U-Shaped Diffusion Transformers},
  author={Tian, Yuchuan and Tu, Zhijun and Chen, Hanting and Hu, Jie and Xu, Chao and Wang, Yunhe},
  booktitle={Advances in Neural Information Processing Systems},
  year={2024}
}

@inproceedings{bolya2023tome,
  title={Token Merging: Your ViT But Faster},
  author={Bolya, Daniel and Fu, Cheng-Yang and Dai, Xiaoliang and Zhang, Peizhao and Feichtenhofer, Christoph and Hoffman, Judy},
  booktitle={International Conference on Learning Representations},
  year={2023}
}

@article{yun2026udt,
  title={UDT: Reconciling U-Nets and Diffusion Transformers with Data-Adaptive Token Reduction},
  author={Yun, Junno and Al{\c{c}}alar, Ya{\c{s}}ar Utku and Ak{\c{c}}akaya, Mehmet},
  journal={arXiv preprint arXiv:2608.01298},
  year={2026}
}
```
