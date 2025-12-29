import socket
import cv2
import base64
import time
import json

HOST = 'localhost'
PORT = 9999

def start_camera_server():
    # 1. Khởi tạo Socket Server
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.bind((HOST, PORT))
    server_socket.listen(1)
    
    print(f"Camera Server đang chờ kết nối tại {HOST}:{PORT}...")
    
    # 2. Chấp nhận kết nối từ Spark (Receiver)
    conn, addr = server_socket.accept()
    print(f"Đã kết nối với: {addr}")

    # 3. Mở Camera
    cap = cv2.VideoCapture(0)
    
    try:
        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize nhỏ lại để gửi cho nhanh
            frame = cv2.resize(frame, (640, 480))

            # 4. Mã hóa ảnh thành Base64 để gửi qua Socket (dạng Text)
            _, buffer = cv2.imencode('.jpg', frame)
            jpg_as_text = base64.b64encode(buffer).decode('utf-8')            
            message = jpg_as_text + "\n"
            conn.sendall(message.encode('utf-8'))
            print(f"Sent frame {frame_id}")
            frame_id += 1
            
            # Giả lập delay stream
            time.sleep(0.05) 

    except BrokenPipeError:
        print("Kết nối bị ngắt.")
    except Exception as e:
        print(f"Lỗi: {e}")
    finally:
        cap.release()
        conn.close()
        server_socket.close()

if __name__ == "__main__":
    start_camera_server()