# AASIST

Kho lưu trữ này cung cấp framework tổng quát để huấn luyện và đánh giá các hệ thống phát hiện âm thanh giả mạo, được đề xuất trong bài báo ['AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks'](https://arxiv.org/abs/2110.01200).

### Bắt đầu
`requirements.txt` phải được cài đặt trước khi chạy. Dưới đây là môi trường thử nghiệm mà nhóm đã dùng để mô phỏng gần nhất với cấu hình gốc.

#### 1) Tạo môi trường ảo và cài đặt dependencies
Windows (PowerShell):
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install tensorboard
```

Linux/macOS:
```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install tensorboard
```

- Môi trường thử nghiệm cho huấn luyện bằng GPU
  - Dựa trên Docker image: `pytorch:1.6.0-cuda10.1-cudnn7-runtime`
  - GPU: 1 NVIDIA Tesla V100
    - Cần khoảng 16GB VRAM để huấn luyện AASIST với batch size 24
  - driver GPU: 418.67

#### 2) Chuẩn bị dữ liệu
Chúng ta huấn luyện, validate và đánh giá AASIST trên bộ dữ liệu ASVspoof 2019 logical access [4].

Tải dữ liệu tự động bằng script có sẵn:
```
python ./download_dataset.py
```

Nếu script không hoạt động trên Windows vì file zip không giải nén được, hãy làm theo các bước sau:
1. Xóa file `LA.zip` đang tải nửa chừng nếu nó bị hỏng.
2. Tải file thủ công từ trang dữ liệu chính thức.
3. Giải nén bằng PowerShell hoặc 7-Zip:
```
Expand-Archive -Path .\LA.zip -DestinationPath .\
```
hoặc
```
7z x LA.zip
```
4. Kiểm tra xem thư mục dữ liệu đã tồn tại đúng cấu trúc:
```
LA/
  ASVspoof2019_LA_cm_protocols/
  ASVspoof2019_LA_dev/
  ASVspoof2019_LA_eval/
  ASVspoof2019_LA_train/
```

(Cách khác) Có thể chuẩn bị dữ liệu thủ công theo hướng dẫn sau:
- ASVspoof2019 dataset: https://datashare.ed.ac.uk/handle/10283/3336
  1. Tải `LA.zip` về và giải nén vào thư mục gốc dự án
  2. Thiết lập đường dẫn dữ liệu trong file cấu hình tương ứng

#### 3) Chạy trên CPU khi máy không có GPU
Dự án này mong đợi có CUDA/GPU. Nếu máy không có GPU, code sẽ in cảnh báo và chạy trên CPU, nhưng quá trình huấn luyện và đánh giá sẽ chậm hơn rất nhiều.

```
python main.py --eval --config ./config/AASIST.conf
```

Nếu máy bạn không hỗ trợ CUDA, phần này có thể vẫn chạy được nhưng không phải môi trường khuyến nghị cho huấn luyện.

### Huấn luyện
File `main.py` bao gồm các bước huấn luyện, validate và đánh giá.

Để huấn luyện AASIST [1]:
```
python main.py --config ./config/AASIST.conf
```

Để huấn luyện AASIST-L [1]:
```
python main.py --config ./config/AASIST-L.conf
```

#### Huấn luyện mô hình baseline
Chúng ta cũng hỗ trợ huấn luyện các mô hình gốc RawNet2[2] và RawGAT-ST[3].

Để huấn luyện RawNet2 [2]:
```
python main.py --config ./config/RawNet2_baseline.conf
```

Để huấn luyện RawGAT-ST [3]:
```
python main.py --config ./config/RawGATST_baseline.conf
```

### Mô hình tiền huấn luyện
Chúng ta cung cấp các mô hình AASIST và AASIST-L đã được huấn luyện sẵn.

Để đánh giá AASIST [1]:
- Kết quả thường là `EER: 0.83%`, `min t-DCF: 0.0275`
```
python main.py --eval --config ./config/AASIST.conf
```

Để đánh giá AASIST-L [1]:
- Kết quả thường là `EER: 0.99%`, `min t-DCF: 0.0309`
- Mô hình có `85,306` tham số
```
python main.py --eval --config ./config/AASIST-L.conf
```

### Phát triển mô hình tuỳ chỉnh
Chỉ cần thêm một file cấu hình và một kiến trúc mô hình, bạn có thể huấn luyện và đánh giá mô hình riêng của mình.

Để huấn luyện mô hình tuỳ chỉnh:
```
1. Định nghĩa mô hình của bạn
  - Mô hình cần có class tên là "Model"
2. Tạo file cấu hình bằng cách chỉnh sửa "model_config"
  - architecture: tên file mô hình
  - các tham số hyper-parameter có thể được truyền qua biến trong "model_config"
3. Chạy: python main.py --config {CUSTOM_CONFIG_NAME}
```
### Chạy 
python app_gui.py

### Giấy phép
```
Copyright (c) 2021-present NAVER Corp.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

### Lời cảm ơn
Kho lưu trữ này được xây dựng dựa trên nhiều dự án mã nguồn mở.
- [ASVspoof 2021 baseline repo](https://github.com/asvspoof-challenge/2021/tree/main/LA/Baseline-RawNet2)
- [min t-DCF implementation](https://www.asvspoof.org/resources/tDCF_python_v2.zip)

Repository cho mô hình baseline RawGAT-ST sẽ được mở ra
- https://github.com/eurecom-asp/RawGAT-ST-antispoofing

Bộ dữ liệu được sử dụng là ASVspoof 2019 [4]
- https://www.asvspoof.org/index2019.html

### Tài liệu tham khảo
[1] AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks
```bibtex
@INPROCEEDINGS{Jung2021AASIST,
  author={Jung, Jee-weon and Heo, Hee-Soo and Tak, Hemlata and Shim, Hye-jin and Chung, Joon Son and Lee, Bong-Jin and Yu, Ha-Jin and Evans, Nicholas},
  booktitle={arXiv preprint arXiv:2110.01200}, 
  title={AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks}, 
  year={2021}
```

[2] End-to-End anti-spoofing with RawNet2
```bibtex
@INPROCEEDINGS{Tak2021End,
  author={Tak, Hemlata and Patino, Jose and Todisco, Massimiliano and Nautsch, Andreas and Evans, Nicholas and Larcher, Anthony},
  booktitle={Proc. ICASSP}, 
  title={End-to-End anti-spoofing with RawNet2}, 
  year={2021},
  pages={6369-6373}
}
```

[3] End-to-end spectro-temporal graph attention networks for speaker verification anti-spoofing and speech deepfake detection
```bibtex
@inproceedings{tak21_asvspoof,
  author={Tak, Hemlata and Jung, Jee-weon and Patino, Jose and Kamble, Madhu and Todisco, Massimiliano and Evans, Nicholas},
  booktitle={Proc. ASVSpoof Challenge},
  title={End-to-end spectro-temporal graph attention networks for speaker verification anti-spoofing and speech deepfake detection},
  year={2021},
  pages={1--8}
```

[4] ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech
```bibtex
@article{wang2020asvspoof,
  title={ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech},
  author={Wang, Xin and Yamagishi, Junichi and Todisco, Massimiliano and Delgado, H{\'e}ctor and Nautsch, Andreas and Evans, Nicholas and Sahidullah, Md and Vestman, Ville and Kinnunen, Tomi and Lee, Kong Aik and others},
  journal={Computer Speech \& Language},
  volume={64},
  pages={101114},
  year={2020},
  publisher={Elsevier}
}
```
