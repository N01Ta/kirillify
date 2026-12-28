# Модель выделения главного объекта

`u2netp.onnx` — облегчённая (4.6 МБ) версия сети **U²-Net** для выделения
значимого объекта (salient object detection).

- Оригинальная работа: Xuebin Qin, Zichen Zhang, Chenyang Huang, Masood
  Dehghan, Osmar R. Zaiane, Martin Jagersand. *U²-Net: Going Deeper with
  Nested U-Structure for Salient Object Detection.* Pattern Recognition, 2020.
- Репозиторий: <https://github.com/xuebinqin/U-2-Net> (лицензия Apache-2.0,
  текст в `LICENSE-U2NET-APACHE-2.0.txt`).
- Файл `u2netp.onnx` взят из релиза проекта
  [rembg](https://github.com/danielgatis/rembg) (`v0.0.0`).

Модель запускается локально, без интернета, через чистый Rust-движок
[`tract`](https://github.com/sonos/tract) и используется только для того,
чтобы найти на референсе главный объект (обычно человека) и не переносить
фон референса в результат.
