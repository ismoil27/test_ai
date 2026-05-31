# from ultralytics import YOLO
# import cv2

# model = YOLO("yolo26n.pt")

# results = model("bear.jpeg", show=True)

# cv2.waitKey(0)
# cv2.destroyAllWindows()

# # print(results)



# from ultralytics import YOLO
# import cv2

# model = YOLO("yolo11n.pt")

# cap = cv2.VideoCapture(0)

# while True:
#     ret, frame = cap.read()

#     results = model(frame)

#     annotated = results[0].plot()

#     cv2.imshow("YOLO", annotated)

#     if cv2.waitKey(1) == ord("q"):
#         break

# cap.release()
# cv2.destroyAllWindows()


from ultralytics import YOLO
import cv2

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    results = model(frame, classes=[0])

    annotated = results[0].plot()

    cv2.imshow("YOLO Person Detection", annotated)

    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()