#The following code tracks moving objects on a conveyor belt.
#It uses YOLO and a homography matrix to segment the object and calculate its centre
#Importing necessary libraries
import cv2
from ultralytics import YOLO
import numpy as np
import warnings
import logging
# In case the center isn't enclosed by the contour(for example Vilya or Nenya)...
# The closest point to the center on the contour is found
# The code achieves this by looping through the points of the contour
# The code doesn't take square root to calculate the real distance, in order to maximize efficiency
def drawCenterCase2(points, cX, cY):
    minPoint = points[0]
    minPointDSquared = (minPoint[0] - cX) * (minPoint[0] - cX) + (minPoint[1] - cY) * (minPoint[1] - cY)
    for i in range(1, len(points)):
        disSquared = (cX - points[i][0]) * (cX - points[i][0]) + (cY - points[i][1]) * (cY - points[i][1])
        if disSquared < minPointDSquared:
            minPoint = points[i]
            minPointDSquared = disSquared
    return (minPoint[0], minPoint[1])

def CalibrationAndHomography():
    CalibrationData = np.load(r'CalData.npz')
    mtx = CalibrationData['mtx']
    dist = CalibrationData['dist']
    PixelArray = np.array([[344, 135], [260, 221], [436, 226], [261, 439]], dtype=np.float32)
    RealArray = np.array([[4, 1.5], [3, 2.5], [5, 2.5], [3, 5]], dtype=np.float32)
    PixelArray_Undistored = cv2.undistortPoints(PixelArray, mtx, dist, None, None)
    H, _ = cv2.findHomography(PixelArray_Undistored, RealArray, cv2.RANSAC)
    return H, mtx, dist

def Transformation(PixPoint, width, H, mtx, dist):
    PixPoint_Undistorted = cv2.undistortPoints(
        np.array([[[PixPoint[1], width - PixPoint[0]]]], dtype=np.float32), mtx, dist, None,
        None).reshape(-1, 1, 2)
    RealX, RealY = cv2.perspectiveTransform(PixPoint_Undistorted, H)[0][0].tolist()
    return RealX, RealY

def FireUpModels():
    modelSeg = YOLO(r"SEGMENT.pt", task="segment")
    modelSeg.to("cuda:0")
    modelClass = YOLO(r"CLASSIFY.pt")
    modelClass.to("cuda:0")
    return modelSeg, modelClass

def FindCenter(height, width, contour):
    # Contours will be used to calculate objects' centers via moments
    M = cv2.moments(contour)
    if M["m00"] > 0.5 * height * width:
        return None
    cX = -1
    cY = -1
    if M["m00"] != 0:
        cX = int(M["m10"] / M["m00"])
        cY = int(M["m01"] / M["m00"])
        return (cX, cY)
    return None

def ClassificationElection(frame, box, contour, modelClass, trackID, votes, decided, height, width):
    if not trackID in votes:
        votes[trackID] = {}
    min_y = np.min(contour[:, 1])
    max_y = np.max(contour[:, 1])
    if height * 0.9 > max_y and min_y > 0.1 * height:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size > 0:
            cls_results = modelClass(crop, verbose=False)
            classId = int(cls_results[0].probs.top1)
            className = modelClass.names[classId]
            conf = float(cls_results[0].probs.top1conf)
            if conf > 0.5:
                votes[trackID][className] = votes[trackID].get(className, 0) + conf
    if height * 0.9 <= max_y and not trackID in decided and len(
            votes[trackID]) > 0:
        winner = max(votes[trackID], key=votes[trackID].get)
        print(f"Final decision: {winner} | votes: {votes[trackID]}")
        decided.append(trackID)

warnings.filterwarnings("ignore")
logging.getLogger("ultralytics").setLevel(logging.CRITICAL)
modelSeg, modelClass = FireUpModels()
H, mtx, dist = CalibrationAndHomography()
cap = cv2.VideoCapture(r"RANDOM.mp4")
counter = 0
votes={}
decided = []
#Loading necessities and enabling the use of graphics card to enhance speed finished
while True:
    ret, frame = cap.read()
    if ret == False:
        print("Video over")
        break # Necessary to avoid infinite loops
    counter += 1
    # Analyzing every 2nd frame to keep up with the webcam
    if counter % 2 != 0:
        continue
    height, width, _ = frame.shape
    results = modelSeg.track(frame, persist=True, tracker="customTracker.yaml", conf=0.25, iou=0.45, show=False, boxes=False, verbose=False, agnostic_nms=True)
    for result in results:
        if result.masks is None or result.boxes is None:
            continue
        for mask, box in zip(result.masks.xy, result.boxes):
            if mask is None or box.id is None:
                continue
            # The YOLO model tracks objects and finds their contours by using a binary mask to distinguish objects
            contour = np.array(mask, dtype=np.int32)
            PixPoint = FindCenter(height, width, contour)
            if PixPoint is None:
                continue
            cX, cY = PixPoint
            trackID = int(box.id[0])
            ClassificationElection(frame, box, contour, modelClass, trackID, votes, decided, height, width)
            r = cv2.pointPolygonTest(contour, PixPoint, False)
            cv2.drawContours(frame, [contour], -1, (0, 0, 0), 2)
            # Using moments of the image to calculate the center
            # A real life analogy to this approach could be the calculation of the center of mass
            # The difference is that CV can't discern pixels by mass, since a binary mask is used
            if r < 0:
                PixPoint = drawCenterCase2(contour, cX, cY)
            cv2.circle(frame, PixPoint, 5, (0, 0, 0), -1)
            RealX, RealY = Transformation(PixPoint, width, H, mtx, dist)
            cv2.putText(frame, f"({round(RealX * 10)}, {round(RealY * 10)})        {trackID}", (cX, cY + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.imshow("Frame", frame)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break
    #Showing the results and increasing counter value
cap.release()
cv2.destroyAllWindows()
