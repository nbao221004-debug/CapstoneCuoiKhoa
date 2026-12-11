# Kết quả trên validation

| Mã | Model | Precision % | Recall % | H-mean % | ms/ảnh (CPU) |
| --- | --- | ---: | ---: | ---: | ---: |
| D1 | YOLO11n-obb fine-tuned | 75.11 | 78.68 | 76.85 | 123 |
| E1 | E1 D1 + R3 | 59.38 | 62.20 | 60.76 | 1741 |

| Mã | Model | CER % | WER % | Đúng cả từ % | CER bỏ dấu % | ms/crop (CPU) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R3 | VietOCR vgg_transformer fine-tuned | 8.97 | 19.11 | 81.72 | 7.02 | 64 |
