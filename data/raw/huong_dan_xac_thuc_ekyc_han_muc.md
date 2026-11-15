# HƯỚNG DẪN XÁC THỰC TÀI KHOẢN (eKYC), SINH TRẮC HỌC NFC VÀ HẠN MỨC GIAO DỊCH VÍ MOMO

## 1. CĂN CỨ PHÁP LÝ & QUY ĐỊNH BẮT BUỘC
Ví MoMo tuân thủ nghiêm ngặt các quy định của Ngân hàng Nhà nước Việt Nam (NHNN) và Bộ Công An, bao gồm:
1. **Thông tư số 23/2019/TT-NHNN** và **Thông tư số 16/2020/TT-NHNN**: Quy định ví điện tử phải được định danh chính chủ và liên kết tài khoản thanh toán hoặc thẻ ghi nợ ngân hàng trước khi sử dụng.
2. **Quyết định số 2345/QĐ-NHNN (Có hiệu lực từ ngày 01/07/2024)**: Bắt buộc xác thực sinh trắc học (khuôn mặt) trùng khớp với dữ liệu được lưu trữ trong chip thẻ Căn cước công dân (CCCD) gắn chip khi thực hiện:
   - Giao dịch chuyển tiền trên **10.000.000 VNĐ / lần**.
   - Tổng giá trị các giao dịch chuyển tiền trong ngày vượt quá **20.000.000 VNĐ / ngày**.
   - Giao dịch thanh toán lần đầu tiên trên thiết bị mới cài đặt ứng dụng MoMo.
3. **Nghị định số 13/2023/NĐ-CP**: Quy định về bảo vệ dữ liệu cá nhân của người sử dụng dịch vụ.

---

## 2. PHÂN CẤP TÀI KHOẢN VÀ HẠN MỨC GIAO DỊCH (TRANSACTION LIMITS)

| Cấp bậc tài khoản (Tier) | Điều kiện xác thực hồ sơ | Hạn mức giao dịch theo Lần | Hạn mức giao dịch theo Ngày | Hạn mức giao dịch theo Tháng |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0: Chưa định danh** | Chỉ đăng ký số điện thoại, chưa gửi giấy tờ tùy thân. | **0 VNĐ** (Khóa toàn bộ chức năng nạp, rút, chuyển, thanh toán). | **0 VNĐ** | **0 VNĐ** |
| **Tier 1: eKYC Cơ bản** | Đã chụp 2 mặt CMND/CCCD hoặc Hộ chiếu + Quét khuôn mặt (Liveness Check) nhưng **chưa quét chip NFC**. | Tối đa **10.000.000 VNĐ / lần**. | Tối đa **20.000.000 VNĐ / ngày**. | Tối đa **100.000.000 VNĐ / tháng**.<br>(Giới hạn số dư ví tối đa: 50.000.000 VNĐ). |
| **Tier 2: eKYC Nâng cao (Xác thực NFC CCCD)** | Đã quét thành công chip NFC của CCCD 12 số, đối chiếu sinh trắc học khớp 100% cơ sở dữ liệu quốc gia về dân cư (C06 - Bộ Công An). | Tối đa **50.000.000 VNĐ / lần**.<br>*(Giao dịch > 10 triệu yêu cầu xác thực Face ID sinh trắc học trước khi trừ tiền)*. | Tối đa **100.000.000 VNĐ / ngày** (hoặc lên đến 300.000.000 VNĐ nếu có xác thực nâng cao). | Tối đa **500.000.000 VNĐ / tháng**.<br>(Giới hạn số dư ví tối đa: 200.000.000 VNĐ). |
| **Tier 3: Khách hàng Doanh nghiệp / Merchant** | Có Giấy phép đăng ký kinh doanh (GPKD) + Hợp đồng chấp nhận thanh toán MoMo. | Theo điều khoản hợp đồng thanh toán thương mại. | Lên đến **2.000.000.000 VNĐ / ngày**. | Không giới hạn hoặc tối đa **10.000.000.000 VNĐ / tháng**. |

*Lưu ý quan trọng:* Theo quy định tại Điều 9 Thông tư 23/2019/TT-NHNN, tổng hạn mức giao dịch qua các ví điện tử cá nhân của một khách hàng tại một tổ chức cung ứng dịch vụ ví điện tử không vượt quá **100.000.000 VNĐ trong một tháng**, ngoại trừ ví điện tử của cá nhân đã có hợp đồng đại lý thanh toán hoặc chứng minh nguồn thu nhập hợp pháp nâng hạn mức lên Tier 2.

---

## 3. QUY TRÌNH TỪNG BƯỚC XÁC THỰC eKYC BẰNG CHIP NFC TRÊN CCCD

### 3.1. Thiết bị yêu cầu
- Điện thoại thông minh chạy hệ điều hành:
  - **iOS**: iPhone 7 hoặc mới hơn, chạy hệ điều hành iOS 13.0 trở lên.
  - **Android**: Có tích hợp chip NFC (Near Field Communication), chạy Android 8.0 trở lên.
- Thẻ CCCD gắn chip 12 số còn thời hạn sử dụng theo quy định của Bộ Công An (không chấp nhận CMND 9 số hoặc CCCD mã vạch không có chip).

### 3.2. Trình tự 4 bước quét trên ứng dụng MoMo

```
[Bước 1: Chụp 2 mặt CCCD]
         │
         ▼
[Bước 2: Quét mã QR trên góc trên mặt trước CCCD]
         │
         ▼
[Bước 3: Áp thẻ CCCD vào mặt lưng điện thoại để đọc chip NFC]
         │
         ▼
[Bước 4: Quét khuôn mặt 3D Liveness Detection]
```

1. **Bước 1: Chụp ảnh mặt trước và mặt sau thẻ CCCD**:
   - Đặt thẻ trong khung hình chữ nhật, chụp nơi đủ ánh sáng, không bị lóa đèn, không bị che mất 4 góc, rõ số thẻ và thông tin ngày sinh.
2. **Bước 2: Quét mã QR code**:
   - Ứng dụng quét mã QR in ở góc trên bên phải mặt trước thẻ CCCD để đọc số định danh cá nhân và thông tin cơ bản.
3. **Bước 3: Đọc chip NFC (Chạm thẻ vào mặt lưng máy)**:
   - Áp thẻ CCCD vào vị trí anten NFC của điện thoại và **giữ yên không di chuyển trong 3 đến 5 giây** cho đến khi ứng dụng hiển thị thông báo "Đã đọc chip thành công 100%".
4. **Bước 4: Quét khuôn mặt sinh trắc học**:
   - Nhìn thẳng vào camera trước, làm theo hiệu lệnh hiển thị (chớp mắt, mỉm cười, quay nhẹ sang trái/phải).
   - Hệ thống so sánh đối chiếu vector khuôn mặt vừa quét với ảnh lưu trữ kỹ thuật số trong chip C06.

---

## 4. BẢNG VỊ TRÍ ĐẶT THẺ NFC THEO TỪNG DÒNG ĐIỆN THOẠI

| Thương hiệu điện thoại | Dòng thiết bị | Vị trí Anten NFC trên thân máy | Cách áp thẻ CCCD tối ưu nhất |
| :--- | :--- | :--- | :--- |
| **Apple iPhone** | iPhone 7 đến iPhone 16 Pro Max | Nằm ở **đỉnh trên cùng của mặt lưng**, ngay bên cạnh cụm camera chính. | Áp phần chip của CCCD (mặt sau thẻ) vào sát mép trên cùng của lưng iPhone. |
| **Samsung Galaxy** | Dòng S & Note (S20, S21, S22, S23, S24, Note 20) | Thường nằm ở **chính giữa mặt lưng** của điện thoại. | Đặt thẻ nằm ngang hoặc dọc ngay giữa lưng máy. |
| **Samsung Galaxy** | Dòng A & Dòng M (A52, A53, A54, A73,...) | Nằm hơi chếch phía trên, cách camera khoảng 1-2 cm. | Thử áp thẻ từ giữa lưng máy trượt nhẹ lên trên. |
| **Xiaomi / Redmi / POCO** | Các model hỗ trợ NFC | Nằm sát cạnh cụm camera sau hoặc góc trên bên phải lưng máy. | Áp thẻ vuông góc sát viền cụm camera. |
| **Oppo / Realme** | Reno Series, Find Series | Nằm ở 1/3 phía trên mặt lưng điện thoại. | Tháo ốp lưng và áp sát thẻ vào phần trên lưng máy. |

---

## 5. CÁC LỖI THƯỜNG GẶP KHI XÁC THỰC NFC & BIỆN PHÁP KHẮC PHỤC

### 5.1. Lỗi "Không tìm thấy thiết bị NFC" hoặc quét không có phản hồi
- **Nguyên nhân 1**: Chưa bật tính năng NFC trên điện thoại Android.
  - *Khắc phục*: Vào `Cài đặt` (Settings) -> `Kết nối` (Connections) -> Bật công tắc `NFC và thanh toán không tiếp xúc`.
- **Nguyên nhân 2**: Ốp lưng điện thoại quá dày hoặc có chi tiết kim loại/nam châm (ví da, ốp chống sốc UAG, giá đỡ kim loại iRing).
  - *Khắc phục*: Tháo hoàn toàn ốp lưng và bao da trước khi tiến hành quét thẻ.
- **Nguyên nhân 3**: Rút thẻ ra quá nhanh khi máy đang đọc dữ liệu.
  - *Khắc phục*: Giữ thẻ cố định sát lưng máy tối thiểu 5 giây cho đến khi có âm thanh rung xác nhận.

### 5.2. Lỗi "Thông tin khuôn mặt không trùng khớp" (Face Mismatch)
- **Nguyên nhân**:
  - Khách hàng chụp trong phòng thiếu sáng hoặc ngược sáng mạnh (đèn chiếu thẳng vào camera).
  - Khách hàng đeo kính cận gọng dày, kính râm, hoặc trang điểm khác biệt nhiều so với ảnh cấp CCCD.
  - Can thiệp thẩm mỹ khuôn mặt sau thời điểm làm CCCD.
- **Biện pháp xử lý**:
  - Chụp tại nơi có ánh sáng tự nhiên đầy đủ, cởi bỏ kính mắt, khẩu trang, mũ.
  - Nếu đã phẫu thuật thẩm mỹ làm thay đổi đặc điểm nhận dạng khuôn mặt, khách hàng cần liên hệ cơ quan Công an quản lý hành chính để làm thủ tục cấp đổi CCCD mới, sau đó cập nhật lại trên MoMo.

### 5.3. Điện thoại không hỗ trợ phần cứng NFC
- Đối với các thiết bị đời cũ không tích hợp chip NFC (ví dụ: iPhone 6 trở xuống hoặc smartphone Android giá rẻ không có NFC):
  - Khách hàng có thể mượn tạm điện thoại của người thân có hỗ trợ NFC, đăng nhập tài khoản MoMo của mình để hoàn tất xác thực sinh trắc học một lần duy nhất. Sau đó đăng nhập lại trên thiết bị cá nhân để tiếp tục sử dụng bình thường.
  - Hoặc đến các Điểm Hỗ Trợ Dịch Vụ Khách Hàng MoMo / Phòng giao dịch Ngân hàng đối tác để được nhân viên hỗ trợ quét thiết bị chuyên dụng POS-NFC.
