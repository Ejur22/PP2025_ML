import cv2
import numpy as np
from ultralytics import YOLO

# Загружаем модели
room_model = YOLO("runs/train/room_model4/weights/best.pt")
window_model = YOLO("runs/train/window_model/weights/best.pt")
door_model = YOLO("runs/train/door_model2/weights/best.pt")

# Цвета классов
COLOR_MAP = {
    "floor": (0, 255, 0),
    "ceiling": (255, 0, 0),
    "wall": (0, 0, 255),
    "0": (0, 255, 255),  # window
    "- label-color_rgb-parts-actions": (255, 255, 0)  # door
}

def apply_segmentation_masks(image, results_list):
    overlay = image.copy()

    for res in results_list:
        if res is None or res.masks is None:
            continue

        names = res.names

        for mask, cls in zip(res.masks.xy, res.boxes.cls):
            cls_name = names[int(cls)]
            color = COLOR_MAP.get(cls_name, (255, 255, 255))

            polygon = np.array(mask, dtype=np.int32)
            cv2.fillPoly(overlay, [polygon], color)

    return cv2.addWeighted(image, 0.6, overlay, 0.4, 0)

def main(image_path, output_path="uni2_out5.png"):
    img = cv2.imread(image_path)

    # Получаем результаты от всех моделей
    room_res = room_model(img, conf=0.01)[0]
    window_res = window_model(img, conf=0.1)[0]
    door_res = door_model(img, conf = 0.7)[0]

    # Накладываем маски
    masked = apply_segmentation_masks(
        img,
        [room_res, window_res, door_res]
    )

    cv2.imwrite(output_path, masked)
    print(f"✅ Маска сохранена: {output_path}")

if __name__ == "__main__":
    main("uni2.jpg")



'''
import cv2
import numpy as np
from ultralytics import YOLO

# Загружаем обученные модели
room_model = YOLO("runs/train/room_model4/weights/best.pt")
door_window_model = YOLO("runs/train/window_model/weights/best.pt")

# Цвета для классов
COLOR_MAP = {
    "floor": (0, 255, 0),
    "ceiling": (255, 0, 0),
    "wall": (0, 0, 255),
    "door": (255, 255, 0),
    "window": (0, 255, 255)
}

def apply_segmentation_masks(image, results):
    overlay = image.copy()
    
    for res in results:
        names = res.names
        
        # res.masks.xy — список numpy-полигонов
        if res.masks is None:
            continue

        for mask, cls in zip(res.masks.xy, res.boxes.cls):
            cls_name = names[int(cls)]
            color = COLOR_MAP.get(cls_name, (255, 255, 0))

            # mask — набор точек полигона
            polygon = np.array(mask, dtype=np.int32)
            cv2.fillPoly(overlay, [polygon], color)

    # Прозрачность
    return cv2.addWeighted(image, 0.6, overlay, 0.4, 0)

def main(image_path, output_path="uni1-out4.png"):
    img = cv2.imread(image_path)

    # Получаем сегментацию от обеих моделей
    room_res = room_model(img, conf = 0.01)[0]
    dw_res = door_window_model(img, conf=0.1)[0]

    # Накладываем маски
    # masked = apply_segmentation_masks(img, [dw_res])
    masked = apply_segmentation_masks(img, [room_res, dw_res])

    cv2.imwrite(output_path, masked)
    print(f"✅ Маска сохранена: {output_path}")

if __name__ == "__main__":
    main("uni1.jpg")
'''