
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

## References

```bibtex
@inproceedings{ronneberger2015unet,
  title={U-Net: Convolutional Networks for Biomedical Image Segmentation},
  author={Ronneberger, Olaf and Fischer, Philipp and Brox, Thomas},
  booktitle={MICCAI},
  year={2015}
}