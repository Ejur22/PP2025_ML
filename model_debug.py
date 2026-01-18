from ultralytics import YOLO


model1 = YOLO("runs/train/room_model5/weights/best.pt")
model2 = YOLO("runs/train/window_model/weights/best.pt")
model3 = YOLO("runs/train/door2_model2/weights/best.pt")
# print(model.model)
# print(model2.model)
print(model1.model.names)
print(model2.model.names)
print(model3.model.names)