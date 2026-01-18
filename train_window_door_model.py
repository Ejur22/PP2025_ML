from ultralytics import YOLO

# Путь к YAML-файлу датасета
dataset_path = "datasets/door_window_dataset/data.yaml"

model = YOLO("yolo11s-seg.pt")

model.train(
    data=dataset_path,
    epochs=100,
    imgsz=640,
    batch=16,
    name="door_window_model",
    project="runs/train",
    device=0
)

model.export(format="pt")
print("✅ Обучение модели для дверей и окон завершено!")
