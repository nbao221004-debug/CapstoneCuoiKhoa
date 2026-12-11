# Kết quả trên test

| Mã | Model | Precision % | Recall % | H-mean % | ms/ảnh (CPU) |
| --- | --- | ---: | ---: | ---: | ---: |
| D0 | PP-OCRv5_server_det | 64.45 | 30.92 | 41.79 | 845 |
| D1 | E1 D1 + R3 | 93.33 | 74.26 | 82.71 | 1730 |
| E1 | E1 D1 + R3 | 78.89 | 62.77 | 69.92 | 1730 |

| Mã | Model | CER % | WER % | Đúng cả từ % | CER bỏ dấu % | ms/crop (CPU) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R1 | VietOCR vgg_transformer pre-trained | 20.85 | 39.96 | 61.14 | 16.72 | 57 |
| R3 | VietOCR vgg_transformer fine-tuned | 8.42 | 18.53 | 82.66 | 6.85 | 68 |
