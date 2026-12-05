# Matrix Multiplication Benchmark

Chương trình C++17 dùng để so sánh nhiều cách nhân hai ma trận vuông, từ chạy tuần tự trên CPU đến OpenMP, CUDA và kết hợp CPU + GPU. Kết quả benchmark được kiểm tra tính đúng đắn và có thể xuất ra CSV, Excel hoặc biểu đồ HTML.

> Thời gian và GFLOPS phụ thuộc vào CPU, GPU, RAM, trình biên dịch và cấu hình chạy. Hãy xem kết quả trên máy của bạn thay vì dùng số liệu của một máy khác để so sánh.

## Mục lục

- [Tính năng](#tính-năng)
- [Yêu cầu](#yêu-cầu)
- [Chạy nhanh trên Windows](#chạy-nhanh-trên-windows)
- [Build và chạy trên Linux hoặc Google Colab](#build-và-chạy-trên-linux-hoặc-google-colab)
- [Các thuật toán](#các-thuật-toán)
- [Tham số dòng lệnh](#tham-số-dòng-lệnh)
- [Đọc kết quả](#đọc-kết-quả)
- [Web UI trên Google Colab](#web-ui-trên-google-colab)
- [Xử lý sự cố](#xử-lý-sự-cố)

## Tính năng

- Nhân ma trận trên CPU với phiên bản tuần tự và các phiên bản OpenMP.
- Tối ưu CPU bằng chia khối cache (tiling); các bản build GCC cũng bật AVX2 và FMA.
- Hỗ trợ CUDA: phép nhân dùng global memory, shared-memory tiling và chế độ kết hợp CPU + GPU.
- Tự nhận diện thông tin hệ điều hành, CPU, bộ nhớ và CUDA khi khởi chạy.
- Đo lặp, báo cáo thời gian, GFLOPS, speedup và trạng thái kiểm định kết quả.
- Xuất dữ liệu CSV, bảng tính Excel XML `.xls` và biểu đồ HTML tương tác.
- Có Web UI để cấu hình benchmark, theo dõi tiến trình và xem biểu đồ.

## Yêu cầu

### Chạy CPU

- Hệ điều hành Windows hoặc Linux.
- Compiler hỗ trợ C++17 và OpenMP.
- Với GCC/MinGW, CPU cần hỗ trợ AVX2 và FMA vì lệnh build bật các tập lệnh này.

### Chạy CUDA

Ngoài yêu cầu CPU, cần có GPU NVIDIA tương thích, driver NVIDIA và CUDA Toolkit có `nvcc`. Khi build phải chọn đúng kiến trúc GPU; một số giá trị thường gặp:

| GPU | `CUDA_ARCH` |
| --- | --- |
| Tesla T4 | `sm_75` |
| A100 | `sm_80` |
| L4 | `sm_89` |

Nếu không build CUDA, chương trình vẫn chạy được các thuật toán CPU; backend CUDA sẽ không khả dụng.

## Chạy nhanh trên Windows

1. Cài MinGW-w64/GCC, hoặc cài CUDA Toolkit cùng Visual Studio Build Tools nếu muốn thử build CUDA.
2. Mở thư mục dự án và chạy `run.bat`. Script sẽ thử dùng `nvcc` trước, sau đó thử build CPU với `g++` nếu build CUDA thất bại.
3. Chọn một mục trong menu để chạy benchmark hoặc thử nghiệm tùy chỉnh.

Có thể truyền tham số cho chương trình qua script, ví dụ:

```bat
run.bat --auto -N 512,1024 -t 1,4 -r 3 -o results.csv
```

Để xem toàn bộ tùy chọn:

```bat
run.bat --help
```

Nếu muốn gọi file thực thi trực tiếp, trước tiên chạy `run.bat` để build, sau đó dùng `.\matmul_benchmark.exe`.

## Build và chạy trên Linux hoặc Google Colab

### Build CPU

Cần cài `g++`, `make` và OpenMP. Từ thư mục gốc của repository:

```bash
make clean
make
```

Chạy menu tương tác:

```bash
./matmul_benchmark
```

Chạy benchmark tự động với kích thước nhỏ hơn để kiểm tra nhanh:

```bash
./matmul_benchmark --auto -N 256,512 -t 1,4 -r 1 -o quick_results.csv
```

### Build CUDA

Kiểm tra GPU trước, rồi build với kiến trúc phù hợp:

```bash
nvidia-smi
make clean
make CUDA_ENABLED=1 CUDA_ARCH=sm_75
```

Ví dụ trên dùng cho Tesla T4. Thay `sm_75` nếu đang dùng GPU khác. Sau khi build, chạy giống bản CPU:

```bash
./matmul_benchmark --auto -N 512,1024 -t 1,4 -r 3 -o cuda_results.csv
```

### Build trên Google Colab

Trong Colab, chọn runtime có GPU NVIDIA, sau đó chạy:

```bash
!git clone https://github.com/thuy0an/Matrix_Multiplication.git
%cd Matrix_Multiplication
!nvidia-smi
!make clean
!make CUDA_ENABLED=1 CUDA_ARCH=sm_75
!./matmul_benchmark --auto -N 512,1024 -t 1,4 -r 3 -o colab_results.csv
```

Lệnh build mẫu dành cho T4. Hãy đổi `CUDA_ARCH` theo GPU của runtime Colab. Nếu chỉ muốn chạy CPU, dùng `make` thay cho lệnh build CUDA.

## Các thuật toán

| Tên trong `--algos` | Mô tả |
| --- | --- |
| `seq` | Nhân tuần tự, dùng làm baseline. |
| `omp_basic` | Chia công việc theo hàng bằng OpenMP. |
| `omp_l2_l3` | OpenMP với chia khối nhiều tầng để tái sử dụng cache. |
| `omp_bypass` | OpenMP với chiến lược chia khối L3/L1. |
| `cuda_global` | CUDA, đọc dữ liệu từ global memory. |
| `cuda_shared` | CUDA, tái sử dụng tile trong shared memory. |
| `hybrid` | Chia công việc giữa CPU/OpenMP và CUDA GPU. |

`--gpu-only` chọn nhóm GPU, gồm cả chế độ kết hợp CPU + GPU và các thuật toán CUDA thuần. Chỉ các thuật toán CUDA mới cần build CUDA; chế độ hybrid cần cả CPU và CUDA.

## Tham số dòng lệnh

Chạy `matmul_benchmark --help` để xem trợ giúp ngay trong chương trình. Các tùy chọn chính:

| Tùy chọn | Ý nghĩa |
| --- | --- |
| `--auto`, `-b` | Chạy benchmark tự động thay cho menu. |
| `--gpu-only`, `--gpu`, `-g` | Chỉ chạy nhóm GPU (bao gồm hybrid). |
| `--algos <danh-sách>`, `-a <danh-sách>` | Chọn thuật toán, phân cách bằng dấu phẩy; tùy chọn này tự bật chế độ benchmark. Dùng `all` để chọn tất cả. |
| `--size <danh-sách>`, `-N <danh-sách>` | Kích thước ma trận, ví dụ `-N 512,1024` hoặc `-N 1024`. |
| `--threads <danh-sách>`, `-t <danh-sách>` | Số luồng OpenMP, ví dụ `-t 1,2,4,8` hoặc `-t 8`. |
| `--runs <K>`, `-r <K>` | Số lần lặp để tính kết quả trung bình; mặc định là `3`. |
| `--cuda-tile <16\|32>` | Kích thước tile CUDA; mặc định là `16`. |
| `--csv <file>`, `-o <file>` | Tên file CSV đầu ra; mặc định là `benchmark_results.csv`. |
| `--capabilities` | In JSON cho biết backend CUDA có khả dụng hay không. |
| `--help`, `-h` | In trợ giúp. |

Nếu không chỉ định `-N` hoặc `-t`, benchmark tự động mặc định dùng kích thước `512,1024,2048,4096` và số luồng `1,2,4,8,16`. Có thể kết hợp nhiều tùy chọn, ví dụ:

```bash
./matmul_benchmark --auto \
  --algos omp_basic,omp_l2_l3 \
  --size 512,1024 \
  --threads 1,4 \
  --runs 3 \
  --csv cpu_results.csv
```

Kiểm tra backend CUDA:

```bash
./matmul_benchmark --capabilities
```

Kết quả có dạng `{"cuda_backend_available":true}` hoặc `false`.

## Đọc kết quả

Benchmark ghi kết quả vào thư mục làm việc hiện tại:

- `benchmark_results.csv`: dữ liệu dạng CSV.
- `benchmark_results.xls`: bảng tính XML Spreadsheet có thể mở bằng Excel.
- `benchmark_charts.html`: biểu đồ tương tác, có thể mở bằng trình duyệt.

Tùy chọn `--csv` chỉ đổi tên file CSV; tên file Excel và HTML vẫn giữ mặc định. Các file kết quả có thể bị ghi đè khi chạy lại từ cùng thư mục.

Một số chỉ số thường gặp:

- **Thời gian**: thời gian thực thi trung bình của các lần chạy.
- **GFLOPS**: số tỷ phép tính dấu chấm động mỗi giây; cao hơn thường cho thấy tốc độ tính toán cao hơn.
- **Speedup**: mức tăng tốc so với baseline tuần tự. Với kích thước lớn, baseline có thể được ước lượng để tránh chạy tuần tự quá lâu.
- **Kiểm định**: cho biết kết quả có nằm trong ngưỡng sai số cho phép hay không.

Khi so sánh, hãy dùng cùng kích thước ma trận, compiler, số lần lặp và điều kiện phần cứng. Không so sánh trực tiếp kết quả lấy từ các máy có cấu hình khác nhau.

## Web UI trên Google Colab

Web UI là tùy chọn; để chạy chương trình dòng lệnh không cần cài các gói Python hoặc Node.js này.

1. Clone repository và build chương trình CUDA như phần [Google Colab](#build-trên-google-colab).
2. Build frontend React:

   ```bash
   !cd web_ui/frontend && npm ci && npm run build
   ```

3. Cài backend và khởi động giao diện:

   ```bash
   !pip install fastapi uvicorn
   !MATMUL_REPO_DIR=/content/Matrix_Multiplication python web_ui/colab_tunnel.py
   ```

4. Chờ Colab in URL `https://....trycloudflare.com`, rồi mở URL đó trong trình duyệt. Giữ cell đang chạy trong suốt phiên sử dụng; dừng cell để tắt server và tunnel.

Launcher tải `cloudflared` tự động nếu chưa có. Tunnel tạo URL công khai và Web UI hiện không có đăng nhập; chỉ bật khi cần demo, không để lộ dữ liệu nhạy cảm, và dừng cell ngay sau khi dùng xong.

## Xử lý sự cố

- **Không tìm thấy `g++` hoặc `nvcc` trên Windows:** cài MinGW-w64/GCC cho CPU; cài CUDA Toolkit và Visual Studio C++ Build Tools nếu muốn build CUDA.
- **CUDA không khả dụng:** kiểm tra GPU/driver bằng `nvidia-smi`, xác nhận có `nvcc`, build lại với `CUDA_ENABLED=1` và đúng `CUDA_ARCH`. Dùng `--capabilities` để kiểm tra backend mà file thực thi hiện tại nhận diện.
- **Không chạy được lệnh `make`:** cài GNU Make và GCC; trên Windows có thể dùng `run.bat`.
- **Benchmark chạy lâu hoặc hết bộ nhớ:** giảm kích thước trong `-N`, giảm số cấu hình luồng trong `-t`, hoặc chọn ít thuật toán hơn bằng `--algos`.
- **Không thấy file kết quả:** kiểm tra thư mục mà bạn chạy chương trình; các file đầu ra được tạo trong thư mục làm việc hiện tại.
