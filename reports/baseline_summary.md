# Baseline trên validation

| Mã | Model | Precision % | Recall % | H-mean % | ms/ảnh (CPU) |
| --- | --- | ---: | ---: | ---: | ---: |
| D0 | PP-OCRv5_server_det | 58.51 | 26.41 | 36.39 | 1260 |

| Mã | Model | CER % | WER % | Đúng cả từ % | CER bỏ dấu % | ms/crop (CPU) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R0 | VietOCR vgg_seq2seq | 22.64 | 44.92 | 55.92 | 17.17 | 30 |
| R1 | VietOCR vgg_transformer | 22.28 | 43.97 | 56.99 | 17.44 | 50 |
| R2 | latin_PP-OCRv5_mobile_rec | 22.01 | 58.19 | 43.01 | 10.46 | 342 |
