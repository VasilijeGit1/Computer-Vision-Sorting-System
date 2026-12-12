#Written with AI assistance
import numpy as np
import cv2
import glob
CHECKERBOARD = (6, 7)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objpoints = []
imgpoints = []
images = glob.glob(r'IMAGES\*.JPG')
cnt1, cnt2 = 0, 0
if not images:
    print("Error: No images found.")
    exit()
for fname in images:
    cnt1 += 1
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)
    if ret == True:
        objpoints.append(objp)
        cnt2 += 1
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)
        cv2.drawChessboardCorners(img, CHECKERBOARD, corners2, ret)
        cv2.imshow('Detection', img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
cv2.destroyAllWindows()
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)
print("Reprojection error:", ret)
print("Camera matrix:\n", mtx)
print("Distortion coefficients:\n", dist)
print(str(cnt2) + " " + str(cnt1))
np.savez('CalibData.npz', mtx=mtx, dist=dist)
