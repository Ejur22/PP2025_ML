import cv2
import numpy as np
from ultralytics import YOLO

# Загружаем модели
room_model = YOLO("runs/train/room_model4/weights/best.pt")      # сегментация
window_model = YOLO("runs/train/window_model/weights/best.pt")  # сегментация
door_model = YOLO("runs/train/door2_model2/weights/best.pt")     # ДЕТЕКЦИЯ

# Цвета классов (НЕ МЕНЯЕМ)
COLOR_MAP = {
    "floor": (0, 255, 0),
    "ceiling": (255, 0, 0),
    "wall": (0, 0, 255),
    "0": (0, 255, 255),  # window
    "Door": (255, 255, 0)
}

# ===== СЕГМЕНТАЦИЯ (room + window) =====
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

# ===== ДЕТЕКЦИЯ ДВЕРЕЙ =====
def apply_door_detection(image, door_result):
    if door_result is None or door_result.boxes is None:
        return image

    names = door_result.names
    output = image.copy()

    for box, cls in zip(door_result.boxes.xyxy, door_result.boxes.cls):
        cls_name = names[int(cls)]

        if cls_name != "Door":
            continue

        x1, y1, x2, y2 = map(int, box)
        color = COLOR_MAP["Door"]

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(output, "Door", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return output

# ===== ОСНОВНАЯ ЛОГИКА =====
def main(image_path, output_path="uni2_out6.png"):
    img = cv2.imread(image_path)

    # Сегментация
    room_res = room_model(img, conf=0.01)[0]
    window_res = window_model(img, conf=0.1)[0]

    # Детекция дверей
    door_res = door_model(img, conf=0.3)[0]

    # Маски
    masked = apply_segmentation_masks(img, [room_res, window_res])

    # Двери (bbox)
    final = apply_door_detection(masked, door_res)

    cv2.imwrite(output_path, final)
    print(f"✅ Результат сохранён: {output_path}")

if __name__ == "__main__":
    main("uni2.jpg")
