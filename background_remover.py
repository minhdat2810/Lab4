import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os

# Cấu hình màu sắc
BG_COLOR = (192, 192, 192) # Màu xám
MASK_COLOR = (255, 255, 255) # Màu trắng

current_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(current_dir, "models", "selfie_segmenter.tflite")

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.ImageSegmenterOptions(base_options=base_options, output_category_mask=True)
segmenter = vision.ImageSegmenter.create_from_options(options)

def remove_background(frame: np.ndarray) -> np.ndarray:
    try: 
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        segmentation_result = segmenter.segment(mp_image)
        category_mask = segmentation_result.category_mask

        image_data = mp_image.numpy_view()
        mask_array = category_mask.numpy_view().squeeze()
        
        bg_image = np.zeros(image_data.shape, dtype=np.uint8)
        bg_image[:] = BG_COLOR
        
        # Điều kiện gốc: > 0.1 là Người
        condition = np.stack((mask_array,) * 3, axis=-1) > 0.1
        output_frame = np.where(condition, bg_image, image_data)

        return output_frame
    except Exception as e:
        import traceback
        traceback.print_exc()
        return frame