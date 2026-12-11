# Voronoi / Structural Analysis — Giao diện dự đoán buckling

Ứng dụng web trực quan hóa kết quả dự đoán mất ổn định (linear buckling) của tấm gân Voronoi
bằng các mô hình ML đã huấn luyện sẵn trong `../ML/`:

| Đại lượng | Mô hình | Checkpoint |
|---|---|---|
| Tải tới hạn (kN) | ANN (sklearn MLP) | `ML/Dự đoán tải/best_ann_critical_load_model.joblib` |
| Mode shape U3, lưới 97 × 101 | CNN (`ConditionalCNN`) | `ML/Dự đoán modeshape/best_cnn_mode_shape_model.pt` |

Ứng dụng **chỉ đọc** các checkpoint và mã nguồn trong `ML/`, không sửa, không ghi đè, không huấn luyện lại.

## Cài đặt và chạy

Chỉ cần **Python 3.10–3.13** (khuyên dùng 3.12). Giao diện đã được build sẵn trong `frontend/dist`,
nên **không cần Node.js** trừ khi muốn sửa giao diện. Lần chạy đầu, script tự tạo môi trường
`backend/.venv` và cài toàn bộ gói (torch bản CPU, `scikit-learn==1.7.2`, FastAPI, …).

| Hệ điều hành | Chạy (lần đầu tự cài) | Chỉ cài / cập nhật môi trường |
|---|---|---|
| **Windows 10/11**, cmd hoặc double-click | `run.bat` | `setup.bat` |
| **Windows 10/11**, Git Bash | `./run.sh` | `./setup.sh` |
| Linux / macOS | `./run.sh` | `./setup.sh` |

Sau đó mở **http://127.0.0.1:8765**. `run.bat` tự mở trình duyệt khi server sẵn sàng.

```bash
PORT=9000 ./run.sh          # đổi cổng           (cmd: set PORT=9000 & run.bat)
HOST=0.0.0.0 ./run.sh       # cho máy khác trong mạng truy cập
./setup.sh --rebuild-web    # build lại giao diện (cần Node.js 18+)
```

**Chép sang máy Windows:** chép cả thư mục `Tu_test` (cần có `ML/`, `Web/` và `CS_Orthogrid_Buckle.inp`),
**bỏ** `Web/backend/.venv` và `Web/frontend/node_modules` vì chúng chỉ dùng được trên máy hiện tại.
Nếu lỡ chép `.venv` sang, `setup` sẽ tự tạo lại.

Lần khởi động đầu mất khoảng 10–30 s để nạp torch và các model. Python trên Windows cần được cài với
tùy chọn *Add python.exe to PATH*, hoặc có trình khởi chạy `py`.

> **Bắt buộc dùng `scikit-learn==1.7.2`**, đúng phiên bản đã dùng để lưu model ANN (script đã cố định sẵn).
> Với 1.9.x, `predict()` báo lỗi `AttributeError: 'SimpleImputer' object has no attribute '_fill_dtype'`.

Không cần GPU: một lần dự đoán mất khoảng 0.05–2 s trên CPU, phần lớn là thời gian dựng hình học Voronoi.

### Chế độ phát triển

```bash
cd Web/backend && .venv/bin/uvicorn app:app --port 8765 --reload
cd Web/frontend && npm run dev     # http://localhost:5173, proxy /api → 127.0.0.1:8765
# backend ở địa chỉ khác: API_TARGET=http://100.78.41.91:8765 npm run dev
```

## Sử dụng

- **Design parameters** (sidebar trái): nhập 7 tham số rồi bấm **Run prediction** (hoặc nhấn Enter).
  Phím ↑/↓ tăng/giảm giá trị, giữ Shift để bước ×10. Tham số không hợp lệ bị đánh dấu đỏ
  ngay tại ô nhập, và nút chạy bị khóa cho đến khi sửa xong.
  `kz` có khoảng 0–5 và phải thỏa `kz ≤ ky` theo miền lấy mẫu Voronoi.
- **3D Views** ở dưới form mở 3D Model ngay với góc Front, Back, Left, Right, Top, Bottom hoặc Isometric.
  3D Model mở ở góc Top, và Reset đưa góc nhìn về Top. Các góc dùng chung tâm mặt tấm và mức thu phóng trong phép chiếu trực giao.
- Sidebar: kéo đường phân cách để đổi chiều rộng (double-click để về mặc định), nút `«` để thu
  gọn hoàn toàn, nút `»` trên toolbar để mở lại. Chiều rộng và trạng thái được ghi nhớ.
- **Geometry** (mặc định): tấm, dải biên hai đầu và hệ gân Voronoi vẽ đúng tỷ lệ (độ dày gân = `T_STIFF`),
  dựng bằng `LHS_case.collect_interior_stiffener_segments`. Kèm khối lượng gân và skin tính bằng
  các hàm có sẵn trong `LHS_case.py`.
- **2D Contour**: bản đồ màu U3 trên mặt XY đúng tỷ lệ, có tùy chọn hiện đường tâm gân.
  Kéo để pan, cuộn để zoom, double-click để fit.
- **3D Model**: mô hình Abaqus dựng từ `CS_Orthogrid_Buckle.inp` (đọc trực tiếp node và phần tử): skin S4R,
  hai khối biên C3D8R, các điểm RP, tập node kẹp, điều kiện biên và tải `CF2 = −1`.
  Chuột trái để xoay, chuột phải hoặc giữa để pan, cuộn để zoom về phía con trỏ.
  - *Stiffeners → Voronoi (code)* (mặc định): gân Voronoi của thiết kế hiện tại, sinh bằng
    `LHS_case.collect_interior_stiffener_segments`, chia lưới shell S4R như trong `.inp`
    (khoảng 5 mm × 2 phần tử theo chiều cao, cao `STIFF_H`). Hai khối biên được kéo theo `STIFF_H`.
  - *Stiffeners → Orthogrid (.inp)*: gân orthogrid đúng như trong file.
  - *U3 contour*: dùng chung thang màu cho skin, gân và dải biên. Lưới skin của `.inp` trùng 97 × 101
    node với đầu ra CNN. Gân lấy U3 nội suy tại vị trí chân gân. Trên dải biên, U3 được giảm dần từ
    mép tiếp giáp với skin đến 0 ở mép ngoài để minh họa.
  - Có thể tắt contour để xem màu vật liệu theo section hoặc bật Mesh để xem lưới phần tử.
  - Mặc định bật U3 contour, Skin, Borders và Mesh. RP / BC / Load được ẩn.
- Toolbar: **Fit view**, **Reset**, **Fullscreen**. Status bar hiển thị trạng thái model, thời gian
  inference và giá trị x, y, U3 tại vị trí con trỏ.

Nếu sửa tham số mà chưa chạy lại, nhãn tải tới hạn sẽ ghi chú *"Parameters edited — showing last
computed design"* để không nhầm kết quả cũ với thiết kế mới.

## Cấu trúc

```
Web/
├── run.sh / run.bat       # khởi động (lần đầu tự gọi setup)
├── setup.sh / setup.bat   # tạo backend/.venv + cài gói
├── backend/
│   ├── app.py             # FastAPI: /api/status, /api/config, /api/predict + phục vụ frontend/dist
│   ├── inference.py       # nạp model một lần, pipeline inference (tái sử dụng code trong ML/)
│   ├── inp_model.py       # đọc CS_Orthogrid_Buckle.inp cho tab 3D Model
│   └── requirements.txt
└── frontend/              # React + TypeScript + three.js (Vite)
    └── src/
        ├── App.tsx                    # bố cục, trạng thái, gọi API
        ├── api.ts, colormap.ts
        └── components/
            ├── Sidebar.tsx            # form 7 tham số + kiểm tra hợp lệ
            ├── stage3d.ts             # khung three.js dùng chung: camera Z-up, điều khiển chuột, trục XYZ, fit
            ├── InpView.tsx            # 3D Model: mô hình .inp + gân Voronoi + contour U3
            ├── PlanView.tsx           # khung 2D chung: zoom/pan, trục mm, tỷ lệ 1:1
            └── Views2D.tsx            # 2D Contour và Geometry
```

## Pipeline inference (đối chiếu với mã nguồn gốc)

**ANN**: đầu vào theo thứ tự `nx, kx, ky, kz, T_STIFF, STIFF_H, T_SKIN`. Pipeline trong file
`.joblib` đã gồm imputer, scaler và chuẩn hóa đầu ra (`TransformedTargetRegressor`), nên backend
không chuẩn hóa thêm lần nào. Thứ tự feature được kiểm tra với metadata trong checkpoint lúc khởi động.

**CNN**: lặp lại đúng nhánh đánh giá trong `train_cnn_mode_shape.train()`:

1. Thứ tự thiết kế `nx, kx, ky, kz, T_STIFF, T_SKIN, STIFF_H` (khác ANN, và được kiểm tra với `feature_names`).
2. `mode_shape_data_utils.spatial_inputs()` tạo 3 kênh (x, y chuẩn hóa, khoảng cách tới gân) trên lưới gốc `x_mm`, `y_mm` của checkpoint.
3. Lấy mẫu thưa theo `grid_stride = 2` (51 × 49), chuẩn hóa thiết kế bằng `feature_mean`/`feature_std`.
4. `ConditionalCNN` → `× residual_scale + mean_mode` → `upsample_modes()` nội suy song tuyến về 101 × 97 (hàng = y, cột = x).

**Kiểm chứng đã thực hiện:**

- ANN trên 1900 case phát triển: R² = 0.99604, RMSE = 6.6233 kN, MAE = 4.5492 kN, trùng `run_metadata.json`.
- Kết quả qua API so với pipeline gốc (chỉ dùng hàm trong `ML/`, không qua cache) trên 3 thiết kế: tải tới hạn trùng tuyệt đối, U3 lệch tối đa 5·10⁻⁷ (do làm tròn 6 chữ số khi trả JSON), số đoạn gân trùng.

## Lưu ý khoa học

- **U3 là dạng mode tương đối.** Dấu được chuẩn hóa sao cho giá trị |U3| lớn nhất mang dấu dương, giống lúc huấn luyện. Đây không phải chuyển vị vật lý tính bằng mm.
- Độ lệch theo Z khi hiển thị dạng mode được cố định ở mức ×1.0, tức U3 × 10 % cạnh dài tấm.
- Colorbar lấy min/max thực của trường U3 đang hiển thị. 2D Contour và 3D Model dùng chung thang màu xanh đậm, xanh ngọc và vàng cam.
- CNN dự đoán U3 của skin. Trong 3D Model, màu và độ vồng của gân và dải biên là hình chiếu minh họa
  từ trường U3 của skin.
- Giao diện dùng miền thiết kế của bộ lấy mẫu Voronoi.
- Chế độ Geometry đặt hai dải biên `BORDER_H = 40 mm` **ngoài** miền Voronoi 480 × 500 mm, vì lưới U3 và khối lượng skin trong `LHS_case.py` chỉ phủ miền 480 × 500. Không vẽ vùng kẹp vì code hiện có không mô tả đủ hình học của nó.
- **U-Net++**: dự án hiện chưa có checkpoint U-Net++, nên chỉ tích hợp CNN. Khi có checkpoint, có thể thêm vào `inference.py` như một lựa chọn bổ sung.
