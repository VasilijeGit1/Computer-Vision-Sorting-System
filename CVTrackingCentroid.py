#The following code tracks moving objects on a conveyor belt.
#The loaded models are trained on a custom dataset. They are used to segment and classify items.
#A homography matrix is used to calculate coordinates on the conveyor.
#Importing necessary libraries
import cv2
from ultralytics import YOLO
import numpy as np
import warnings
import logging
import time
# In case the center isn't enclosed by the contour(for example a banana)...
def drawCenterCase2(points, cX, cY):
    # The closest point to the center on the contour is found
    minPoint = points[0]
    minPointDSquared = (minPoint[0] - cX) * (minPoint[0] - cX) + (minPoint[1] - cY) * (minPoint[1] - cY)
    # The code achieves this by looping through the points of the contour
    for i in range(1, len(points)):
        # The code doesn't take square root to calculate the real distance, in order to maximize efficiency
        disSquared = (cX - points[i][0]) * (cX - points[i][0]) + (cY - points[i][1]) * (cY - points[i][1])
        if disSquared < minPointDSquared:
            minPoint = points[i]
            minPointDSquared = disSquared
    return (minPoint[0], minPoint[1])

def CalibrationAndHomography():
    #Computing a homography using webcam's intrinsic parameters and chosen points
    CalibrationData = np.load(r'CalibData.npz')
    mtx = CalibrationData['mtx']
    dist = CalibrationData['dist']
    PixelArray = np.array([[31, 31], [354, 25], [349, 583], [26, 571]], dtype=np.float32)
    RealArray = np.array([[5, 5], [55, 4], [55, 89], [5, 89]], dtype=np.float32)
    PixelArray_Undistored = cv2.undistortPoints(PixelArray, mtx, dist, None, None)
    H, _ = cv2.findHomography(PixelArray_Undistored, RealArray, cv2.RANSAC)
    return H, mtx, dist

def Transformation(PixPoint, H, mtx, dist):
    PixPoint_Undistorted = cv2.undistortPoints(np.array([[[PixPoint[0], PixPoint[1]]]], dtype=np.float32), mtx, dist, None, None).reshape(-1, 1, 2)
    RealX, RealY = cv2.perspectiveTransform(PixPoint_Undistorted, H)[0][0].tolist()
    return RealX, RealY

def FireUpModels():
    #Using CUDA cores to enhance speed
    modelSeg = YOLO(r"SEGMENT.pt", task="segment")
    modelSeg.to("cuda:0")
    modelClass = YOLO(r"CLASSIFY.pt")
    modelClass.to("cuda:0")
    return modelSeg, modelClass

def FindCenter(height, width, contour):
    # Contours will be used to calculate objects' centers via moments
    # A real life analogy to this approach could be the calculation of the center of mass
    # The difference is that CV can't discern pixels by mass, since a binary mask is used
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
    if trackID not in votes:
        votes[trackID] = {}
    min_y = np.min(contour[:, 1])
    X, max_y = contour[np.argmax(contour[:, 1])]
    #Defining the interest zone
    if height * 0.9 > max_y and min_y > 0.1 * height:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        #Cropping the frame to make the job of classification model easier
        crop = frame[y1:y2, x1:x2]
        if crop.size > 0:
            cls_results = modelClass(crop, verbose=False)
            classId = int(cls_results[0].probs.top1)
            className = modelClass.names[classId]
            conf = float(cls_results[0].probs.top1conf)
            if conf > 0.5:
                votes[trackID][className] = votes[trackID].get(className, 0) + conf
    if height * 0.9 <= max_y:
        winner = None
        if len(votes[trackID]) > 0:
            winner = max(votes[trackID], key=votes[trackID].get)
            if trackID not in decided:
                print(f"Final decision for {trackID}: {winner} | votes: {votes[trackID]}")
                decided.append(trackID)
        return winner, trackID, max_y, X
    return None, None, max_y, X

def VelocityEstimation(X, max_y, height, H, mtx, dist, trackID, firstMaxY, firstTime, velPrinted, velocities, framesPassed):
    _, RealMaxY = Transformation((X, max_y), H, mtx, dist)
    now = time.perf_counter()
    if trackID not in firstMaxY:
        firstMaxY[trackID] = RealMaxY
        firstTime[trackID] = now
    elif trackID in firstTime and max_y >= 0.75 * height and trackID not in velPrinted:
        dt = now - firstTime[trackID]
        if dt > 0:
            #Calculating the average velocity using a standard formula
            avg_Vel = abs(RealMaxY - firstMaxY[trackID])/dt
            velocities.append(avg_Vel)
            print(avg_Vel)
            framesPassed = 0
        velPrinted.append(trackID)
    return framesPassed

#Cleaning the console to make the observations easier
warnings.filterwarnings("ignore")
logging.getLogger("ultralytics").setLevel(logging.CRITICAL)
modelSeg, modelClass = FireUpModels()
H, mtx, dist = CalibrationAndHomography()
#Webcam feed
cap = cv2.VideoCapture(1)
votes={}
decided = []
firstMaxY = {}
firstTime = {}
velPrinted = []
velocities = []
framesPassed = 0
cv2.namedWindow("Computer Vision View", cv2.WINDOW_NORMAL)
cv2.namedWindow("Real World View", cv2.WINDOW_NORMAL)
while True:
    ret, frame = cap.read()
    if not ret:
        print("Video over")
        break
    #Rotating the frame, because the models were trained on vertical images
    frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    copy = frame.copy()
    framesPassed += 1
    height, width, _ = frame.shape
    #Implementing tracking
    results = modelSeg.track(frame, persist=True, tracker="customTracker.yaml", conf=0.25, iou=0.45, show=False, boxes=False, verbose=False, agnostic_nms=True)
    for result in results:
        if result.masks is None or result.boxes is None:
            continue
        for mask, box in zip(result.masks.xy, result.boxes):
            if mask is None or box.id is None:
                continue
            #Finding contours by using a binary mask to distinguish objects
            contour = np.array(mask, dtype=np.int32)
            PixPoint = FindCenter(height, width, contour)
            if PixPoint is None:
                continue
            cX, cY = PixPoint
            trackID = int(box.id[0])
            win, ID, max_y, X = ClassificationElection(frame, box, contour, modelClass, trackID, votes, decided, height, width)
            #Checking if the center is enclosed by the contour
            r = cv2.pointPolygonTest(contour, PixPoint, False)
            cv2.drawContours(frame, [contour], -1, (255, 0, 0), 2)
            if r < 0:
                PixPoint = drawCenterCase2(contour, cX, cY)
            cv2.circle(frame, PixPoint, 5, (0, 0, 0), -1)
            #Calculating coordinates on the conveyor
            RealX, RealY = Transformation(PixPoint, H, mtx, dist)
            if ID == trackID:
                cv2.putText(frame, f"({round(RealX)}, {round(RealY)})    {trackID}   {win}", (cX, cY + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(frame, f"{win}", (0, 630), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 2)
            else:
                cv2.putText(frame, f"({round(RealX)}, {round(RealY)})    {trackID}", (cX, cY + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            framesPassed = VelocityEstimation(X, max_y, height, H, mtx, dist, trackID, firstMaxY, firstTime, velPrinted, velocities, framesPassed)
    if framesPassed < 60 and len(velocities) > 0:
        #Velocity is tied to the conveyor, not the object
        cv2.putText(frame, f"{round(velocities[-1])} mm/s", (0, 570), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 2)
    #Showing the results
    cv2.imshow("Computer Vision View", frame)
    cv2.imshow("Real World View", copy)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
