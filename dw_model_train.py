from ultralytics import YOLO
import torch
import os
import gc

# Очистка памяти
torch.cuda.empty_cache()
gc.collect()

# Отключение многопроцессорности для PyTorch
#torch.set_num_threads(1)

def main():
    dataset_path = "datasets/door2_dataset/data.yaml"
    
    # Проверяем существование чекпоинта
    # checkpoint_path = "runs/train/room_model/weights/last.pt"
    # if os.path.exists(checkpoint_path) and os.path.getsize(checkpoint_path) > 0:
    #     print("🔄 Продолжаем с чекпоинта...")
    #     model = YOLO(checkpoint_path)
    # else:
    #     print("🚀 Начинаем новое обучение...")
    #     model = YOLO("yolo11s-seg.pt")

    #model = YOLO("./model/yolo11s-seg.pt")
    model = YOLO("./model/yolo11s.pt")
    print(model.task)
    print(model.model.yaml.get("task"))
    # Обучение с минимальными процессами
    model.train(        
        data=dataset_path,
        epochs=20,
        imgsz=640,
        batch=16,           # 🚨 Уменьшите batch size
        name="door2_model",
        project="runs/train", 
        device=0,          
        #workers=0,
        save_period=10,
        #task="segment",
        resume=False,
        verbose=True       # Для отладки
    )
    
    model.export(format="pt")
    print("✅ Обучение завершено!")

if __name__ == "__main__":
    main()