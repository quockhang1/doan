# 🤖 Hệ Thống Multi-Agent Trợ Lý Vận Hành Kho Mini & Robot Tự Hành

Hệ thống quản lý kho mini kết hợp **Multi-Agent AI**, **tìm đường A\***, **điều khiển xe 4 bánh (2× TB6612FNG)**, **cánh tay 3 Servo PCA9685** (`CH0` Vươn dài, `CH1` Chiều cao, `CH2` Mỏ kẹp tự giữ lực liên tục), **cảm biến siêu âm HC-SR04**, và **Camera FPV** chạy trên **Raspberry Pi 4B** (có hỗ trợ chạy chế độ mô phỏng ngay trên máy tính Windows/Linux/macOS khi chưa gắn phần cứng).

---

## 1. Cấu Trúc Mã Nguồn

- `app.py`: Máy chủ Flask chính + giao diện Dashboard Web (Bản đồ kho A\*, Buồng lái FPV, Điều khiển 3 khớp cánh tay, Trợ lý AI Chatbot, Quản lý tồn kho SQLite).
- `robot_web_control.py`: Giao diện web điều khiển gọn nhẹ (xe + 3 khớp tay).
- `robot/`:
  - `arm_driver.py` & `arm_calibration.json`: Driver cánh tay 3 Servo PCA9685 (`0x40`, `50Hz`) theo kiến trúc `OneMotor`, cách ly `CH0 ↔ CH1`, tự phục hồi khi PCA9685 reset, giữ lực kẹp liên tục trên `CH2`.
  - `kinematics.py` & `calibration.json`: Điều khiển động cơ xe 4 bánh (TB6612FNG + Watchdog an toàn).
  - `localizer.py`: Cảm biến siêu âm HC-SR04 (`Pin 38 TRIG`, `Pin 40 ECHO`) & cảnh báo vật cản.
  - `camera.py`: Luồng video Camera CSI OV5647 (`Picamera2` / `OpenCV` + chế độ mô phỏng khi không có camera).
- `backend/`: Cơ sở dữ liệu SQLite (`database.py`, tự tạo & nạp dữ liệu mẫu `warehouse.db`), tìm đường A\* (`pathfinding.py`), điều phối nhiệm vụ (`mission_manager.py`), bus đa tác tử (`multiagent_bus.py`), trợ lý AI (`warehouse_agent.py`).
- `static/`: Tài nguyên frontend (`js/map_renderer.js`).
- `test_*.py`: Các script kiểm thử độc lập phần cứng (`test_arm_only.py`, `test_servo_direct_pi.py`, `test_hcsr04_3v3.py`, `test_pi_hardware.py`) và kiểm thử hệ thống.

---

## 2. Cài Đặt & Chạy Nhanh (Tải Về Là Chạy Được Ngay)

### Cách A: Chạy trên máy tính Windows / Linux / macOS (Chế độ mô phỏng)

```bash
git clone https://github.com/quockhang1/doan.git
cd doan

# Tạo môi trường ảo (khuyên dùng)
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

# Cài thư viện
pip install -r requirements.txt

# Chạy máy chủ Web
python app.py
```

Mở trình duyệt truy cập: **`http://localhost:5000`** *(Database `warehouse.db` được tự động khởi tạo ở lần chạy đầu tiên).*

---

### Cách B: Chạy trên Raspberry Pi 4B (Phần cứng thật)

1. **Bật giao tiếp I2C (cho PCA9685 & OLED)** và Camera (nếu dùng):
   ```bash
   sudo raspi-config
   # Interface Options -> I2C -> Enable -> Reboot
   ```

2. **Tải code & cài thư viện**:
   ```bash
   git clone https://github.com/quockhang1/doan.git ~/Robot
   cd ~/Robot
   pip3 install -r requirements-pi.txt --break-system-packages
   ```
   *(Lưu ý: `arm_driver.py` hỗ trợ tự động cả `smbus2`, `smbus` và `/dev/i2c-1` trực tiếp của Linux nên chạy ngay khi bật I2C.)*

3. **Khởi chạy máy chủ**:
   ```bash
   python3 app.py
   ```
   Mở trình duyệt từ điện thoại/máy tính cùng mạng LAN: **`http://<IP_CUA_PI>:5000`**

---

## 3. Cấu Hình API Key AI (Tùy Chọn)

- Mặc định trợ lý kho hoạt động ngay ở chế độ **Local NLP** không cần API key.
- Nếu muốn dùng thêm Gemini AI: nhập API key trực tiếp trên giao diện Web (Tab Trợ Lý AI), hoặc tạo file `backend/agent_config.json` theo mẫu `backend/agent_config.example.json` (hoặc đặt biến môi trường `GEMINI_API_KEY`).

---

## 4. Sơ Đồ Chân Phần Cứng Chính (Raspberry Pi 4B 40-Pin)

| Khối phần cứng | Chân Raspberry Pi (Physical Pin / BCM) |
| :--- | :--- |
| **PCA9685 (Cánh tay 3 Servo `0x40`)** | `Pin 1` (3.3V) → `VCC`, `Pin 3` (SDA) → `SDA`, `Pin 5` (SCL) → `SCL`, `Pin 9` → `GND` *(bỏ trống `OE`; nguồn 5V riêng vào cọc xanh `V+/GND`, nối chung GND)* |
| **3 Kênh Servo trên PCA9685** | `CH0`: Vươn dài ra • `CH1`: Chiều cao • `CH2`: Mỏ kẹp (tự giữ lực liên tục) |
| **TB6612FNG Trái (2 bánh trái)** | `Pin 32` (`GPIO12` PWMA), `Pin 31` (`GPIO6` AIN2), `Pin 29` (`GPIO5` AIN1), `Pin 36` (`GPIO16` STBY), `Pin 35` (`GPIO19` BIN1), `Pin 37` (`GPIO26` BIN2), `Pin 33` (`GPIO13` PWMB) |
| **TB6612FNG Phải (2 bánh phải)** | `Pin 12` (`GPIO18` PWMA), `Pin 15` (`GPIO22` AIN2), `Pin 11` (`GPIO17` AIN1), `Pin 16` (`GPIO23` STBY), `Pin 18` (`GPIO24` BIN1), `Pin 22` (`GPIO25` BIN2), `Pin 13` (`GPIO27` PWMB) |
| **Siêu âm HC-SR04** | `Pin 38` (`GPIO20` TRIG), `Pin 40` (`GPIO21` ECHO — qua cầu phân áp 1k/2k nếu dùng 5V), `Pin 39` (GND) |

---

## 5. Chạy Kiểm Thử

```bash
# Kiểm thử logic điều khiển cánh tay 3 Servo
python -m unittest robot/test_arm.py -v

# Test trực tiếp từng phần cứng trên Raspberry Pi
python3 test_arm_only.py          # Test riêng PCA9685 CH0..CH2
python3 test_hcsr04_3v3.py        # Test riêng cảm biến siêu âm HC-SR04
python3 test_pi_hardware.py       # Kiểm tra tổng hợp phần cứng Pi
```
