# vietnamese-ocr

Đồ án đọc chữ tiếng Việt trên ảnh biển hiệu và poster: detection rồi recognition, dùng VinText.

## Chuẩn bị trên Windows

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bootstrap.ps1
```

Script ghi thông tin máy, tạo `.venv`, chạy test và kiểm tra dữ liệu.

## Dữ liệu

Đặt VinText bản Original vào `data/raw/`. Thư mục `data/` không được commit.
VinText chỉ dùng cho nghiên cứu, giáo dục và cấm phân phối lại.

| Thư mục gốc | Mã ảnh | Tập trong đồ án |
| --- | --- | --- |
| `train_images` | 1–1200 | train |
| `test_image` | 1201–1500 | validation |
| `unseen_test_images` | 1501–2000 | test, khóa đến cuối |

```powershell
.venv\Scripts\python -m src.data.validate_vintext --root data/raw --out reports/data_validation.json
```

Chuẩn bị bộ detection và recognition (bỏ qua tập test trừ khi thêm `--include-test`):

```powershell
.venv\Scripts\python -m src.data.prepare_vintext
```

## Baseline trên validation

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_baselines.ps1
```

Lệnh tạo hai môi trường Python 3.11, chạy D0, R2, R0, R1 bằng CPU rồi ghi `reports/baseline_summary.md`.
Chạy lại an toàn: bước đã xong được bỏ qua, bước bị dừng chạy tiếp. Tập test chỉ chấm khi có cờ `--final`.

## Fine-tune trên CPU

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_finetune.ps1
```

Lệnh train R3 rồi D1, chấm trên validation và ghi `reports/finetune_summary.md`.
Dừng bất cứ lúc nào rồi chạy lại để tiếp tục.
