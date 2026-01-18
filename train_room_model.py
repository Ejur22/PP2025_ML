from ultralytics import YOLO
import torch
# Путь к YAML-файлу датасета (пример: datasets/room_dataset/data.yaml)
dataset_path = "datasets/small_room_dataset/data.yaml"

# Загружаем базовую модель YOLO11 (можно заменить на yolov8n.pt или yolov11s.pt)
model = YOLO("yolo11n.pt")

# Обучение модели
model.train(
    data=dataset_path,
    epochs=100,          # количество эпох
    imgsz=640,           # размер изображений
    batch=16,            # размер батча
    name="room_model",   # имя эксперимента
    project="runs/train",# куда сохранять
    device=0,
    workers=0,
    save_period=1,  # Сохранять каждые 5 эпох
    resume=True 
    )           

# Сохраняем финальную модель
model.export(format="pt")
print("✅ Обучение модели для пола, потолка и стен завершено!")
