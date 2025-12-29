import sys
import os

os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable

from pyspark import SparkContext
from pyspark.streaming import StreamingContext
import base64
import numpy as np
import cv2
import time
from background_remover import remove_background 

# Cấu hình Output folder
OUTPUT_DIR = "outputs"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def process_batch(rdd):
    if not rdd.isEmpty():
        # Lấy dữ liệu từ RDD về driver để xử lý
        data_list = rdd.collect()
        
        for index, base64_string in enumerate(data_list):
            try:
                if not base64_string: continue

                # 1. Giải mã Base64 thành ảnh
                img_bytes = base64.b64decode(base64_string)
                np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                if frame is None: continue

                # 2. Gọi module tách nền
                processed_frame = remove_background(frame)

                # 3. Lưu thành file
                timestamp = int(time.time() * 1000)
                filename = os.path.join(OUTPUT_DIR, f"frame_{timestamp}_{index}.jpg")
                cv2.imwrite(filename, processed_frame)
                print(f"--> Đã lưu: {filename}")

            except Exception as e:
                print(f"Lỗi xử lý frame: {e}")

def main():
    # 1. Khởi tạo Spark Context
    sc = SparkContext("local[2]", "ImageBackgroundRemover")
    sc.setLogLevel("ERROR") 
    
    # 2. Khởi tạo Streaming Context với chu kỳ 1 giây
    ssc = StreamingContext(sc, 1)

    # 3. Kết nối đến Sender (Camera Server)
    lines = ssc.socketTextStream("localhost", 9999)

    # 4. Xử lý dữ liệu
    lines.foreachRDD(process_batch)

    # 5. Bắt đầu Streaming
    print("Spark Streaming đang lắng nghe tại port 9999")
    ssc.start()
    ssc.awaitTermination()

if __name__ == "__main__":
    main()