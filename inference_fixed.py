import cv2
import numpy as np
from ultralytics import YOLO

class YOLOSegmentation:
    def __init__(self, model_path):
        """
        Инициализация модели YOLO для сегментации
        
        Args:
            model_path (str): путь к файлу модели (.pt)
        """
        self.model = YOLO(model_path)
    
    def process_image(self, image_path, conf_threshold=0.5, output_path=None, alpha=0.5):
        """
        Обработка изображения и наложение масок сегментации
        
        Args:
            image_path (str): путь к исходному изображению
            conf_threshold (float): порог уверенности (0-1)
            output_path (str): путь для сохранения результата
            alpha (float): прозрачность масок (0-1)
        
        Returns:
            tuple: (изображение с масками, список результатов)
        """
        # Загрузка изображения
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Не удалось загрузить изображение: {image_path}")
        
        # Выполнение сегментации
        results = self.model(image, conf=conf_threshold)
        
        # Цвета для разных классов
        colors = {
            'window': (0, 255, 0),    # Зеленый для окон
            'door': (255, 0, 0),      # Синий для дверей
        }
        
        # Копия изображения для наложения масок
        overlay = image.copy()
        result_image = image.copy()
        
        # Обработка результатов
        for result in results:
            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()
                boxes = result.boxes.data.cpu().numpy()
                
                for i, (mask, box) in enumerate(zip(masks, boxes)):
                    conf = box[4]
                    class_id = int(box[5])
                    class_name = self.model.names[class_id]
                    
                    # Пропускаем если уверенность ниже порога
                    if conf < conf_threshold:
                        continue
                    
                    # Получаем цвет для класса
                    color = colors.get(class_name.lower(), (0, 255, 255))  # Желтый по умолчанию
                    
                    # Преобразуем маску
                    mask = (mask > 0.5).astype(np.uint8) * 255
                    mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
                    
                    # Создаем цветную маску
                    colored_mask = np.zeros_like(image)
                    colored_mask[mask_resized > 0] = color
                    
                    # Накладываем маску
                    cv2.addWeighted(colored_mask, alpha, overlay, 1 - alpha, 0, overlay)
                    
                    # Добавляем контур
                    contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(result_image, contours, -1, color, 2)
                    
                    # Добавляем подпись с уверенностью
                    x1, y1, x2, y2 = map(int, box[:4])
                    label = f"{class_name} {conf:.2f}"
                    cv2.putText(result_image, label, (x1, y1 - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Смешиваем исходное изображение с наложенными масками
        result_image = cv2.addWeighted(overlay, alpha, result_image, 1 - alpha, 0)
        
        # Сохраняем результат если указан путь
        if output_path:
            cv2.imwrite(output_path, result_image)
            print(f"Результат сохранен в: {output_path}")
        
        return result_image, results

def main():
    # Конфигурация
    MODEL_PATH = "best.pt"  # путь к вашей модели
    IMAGE_PATH = "test_image.jpg"  # путь к тестовому изображению
    OUTPUT_PATH = "result.jpg"
    
    # Параметры которые можно изменять
    CONF_THRESHOLD = 0.5  # порог уверенности
    ALPHA = 0.5  # прозрачность масок
    
    # Инициализация модели
    segmentator = YOLOSegmentation(MODEL_PATH)
    
    try:
        # Обработка изображения
        result_img, results = segmentator.process_image(
            image_path=IMAGE_PATH,
            conf_threshold=CONF_THRESHOLD,
            output_path=OUTPUT_PATH,
            alpha=ALPHA
        )
        
        print(f"Обработано обнаружений: {len(results[0]) if results[0].boxes else 0}")
        print(f"Порог уверенности: {CONF_THRESHOLD}")
        
        # Показываем результат
        cv2.imshow('Segmentation Result', result_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Ошибка: {e}")

if __name__ == "__main__":
    main()