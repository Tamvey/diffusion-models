
# U-Net 

### Запуск и обучение

Пример запуска обучения: 
```
python3 -m src.diffusion_models.u-net.train \
--transpose True \
--epoches 50 \
--stop_threshold 10 \
```
Пример запуска тестирования на выборке:
```
python3 -m src.diffusion_models.u-net.train 

```

При обучении сохраняется архитектура модели в checkpoint, поэтому важно указывать одни и те же параметры для продолжения обучения и выполнения тестирования, чтобы checkpoint загрузился корректно. 


### Основные параметры параметров:
- in_ch - число входных каналов изображения
- out_ch - число выходных каналов изображения (классы)
- start_ch - число каналов для первого downsample
- depth - глубина сети
- transpose - True => Conv2dTranspose, иначе - Upsample
- label_fielname - список файлов с разметкой
- batch_size - батч обучения
- workers - для DataLoader
- epoches - число циклов обучения
- stop_threshold - номер ошибки с конца на val, которая меньше настоящей ошибки (приводит к остановке)

## DDPM

Реализация DDPM (Denoising Diffusion Probabilistic Model) на CIFAR-10: модель предсказывает добавленный шум, обучение идёт по MSE, а примеры генерируются обратным процессом.

### Датасет

CIFAR-10 (32×32, RGB) скачивается вручную:

- архив: https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
- страница датасета: https://www.cs.toronto.edu/~kriz/cifar.html

Архив нужно распаковать так, чтобы получилась структура:

```
data/cifar10/cifar-10-batches-py/
├── data_batch_1
├── data_batch_2
├── data_batch_3
├── data_batch_4
├── data_batch_5
└── test_batch
```

Папка `data/` в `.gitignore`, поэтому датасет в репозиторий не попадает. Путь можно переопределить флагом `--data_root` или переменной окружения `CIFAR10_PATH`.

Если файлов нет, загрузчик падает с сообщением, каких файлов не хватает и откуда качать архив.

### Запуск обучения

```
python3 -m src.diffusion_models.ddpm.train \
--image_size 32 \
--batch_size 16 \
--epoches 50
```

Во время обучения:
- считаются `train loss` и `val loss` (MSE по предсказанию шума);
- лучший чекпоинт сохраняется в `checkpoints/ddpm_best.pt`, последний - в `checkpoints/ddpm_last.pt`;
- график ошибки сохраняется в `out/ddpm_loss.png`.

Во время обучения примеры не генерируются: это делает отдельный скрипт `test.py`.

### Генерация примеров из чекпоинта

```
python3 -m src.diffusion_models.ddpm.test \
--ckpt checkpoints/ddpm_best.pt \
--image_size 32 \
--examples 16
```

Сетка сохраняется в `out/ddpm_samples.png`.

### Основные параметры

- in_ch - число каналов изображения (3 для RGB)
- start_ch - число каналов первого блока U-Net
- depth - глубина U-Net
- time_emb - размерность time-embedding
- steps - число шагов диффузии
- image_size - размер изображения (для CIFAR-10 всегда 32)
- data_root - папка с CIFAR-10 (по умолчанию `data/cifar10`)
- lr - скорость обучения
- limit - ограничить число изображений в train и val (полезно для быстрой проверки)
- examples - число генерируемых изображений (только для `test.py`)

## References

```bibtex
@inproceedings{ronneberger2015unet,
  title={U-Net: Convolutional Networks for Biomedical Image Segmentation},
  author={Ronneberger, Olaf and Fischer, Philipp and Brox, Thomas},
  booktitle={MICCAI},
  year={2015}
}

@inproceedings{ho2020ddpm,
  title={Denoising Diffusion Probabilistic Models},
  author={Ho, Jonathan and Jain, Ajay and Abbeel, Pieter},
  booktitle={Advances in Neural Information Processing Systems},
  year={2020}
}
```