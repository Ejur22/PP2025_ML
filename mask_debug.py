from ultralytics import YOLO
import cv2
import torch

def main(image_path):
    # Загружаем модель
    model = YOLO("runs/train/room_model3/weights/best.pt")
    print(model.model.task)
    print(model.model)
    try:
        # Предсказание с отладкой
        with torch.no_grad():
            results = model.predict(
                source=image_path,
                conf=0.3,
                imgsz=640,
                device=0,  # Используем GPU
                verbose=True  # Подробный вывод
            )
        
        result = results[0]
        
        # Детальная диагностика
        print("=== ДИАГНОСТИКА ===")
        print(f"Boxes: {result.boxes}")
        print(f"Masks: {result.masks}")
        print(f"Количество детекций: {len(result) if result.boxes else 0}")
        
        if result.masks is not None:
            print(f"Количество масок: {len(result.masks)}")
            print(f"Shape прототипов: {result.masks.data.shape}")
            
            # Визуализация
            output_img = result.plot()
            cv2.imshow("Segmentation", output_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
        else:
            print("⚠️ Маски не найдены. Возможные причины:")
            print("   - Модель не обнаружила объекты с достаточной уверенностью")
            print("   - Проблема с обучением модели")
            print("   - Неправильная конфигурация модели")
            
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        print("Попробуйте уменьшить conf или изменить параметры")

if __name__ == "__main__":
    main("test_image.jpg")