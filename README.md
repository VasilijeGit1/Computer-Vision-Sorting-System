
## First Version (Wrong Coordinates; Resolution Mismatch Between the Feed and Image Used For Homography)
https://github.com/user-attachments/assets/75f8d754-f64c-40e1-96b9-06030aa77a24
## System in Real Time (With Corrected Coordinates and Velocity Added)
https://github.com/user-attachments/assets/b09e7748-ebf3-4d76-b492-76bec5d61412
## MITMakerPortfolio
https://github.com/user-attachments/assets/daf52d69-1a7b-48c0-8c30-8ed879427f4b

## Festo's XYZ System
<img width="1200" height="1600" alt="XYZ_IMG1" src="https://github.com/user-attachments/assets/dc4af9d4-681a-4b62-accb-6c0fbe21ccc3" />

## Festo's Gripper
<img width="1600" height="1200" alt="XYZ_IMG2" src="https://github.com/user-attachments/assets/697cd655-c198-4d6f-9ff7-f2faab072429" />

# Computer Vision Sorting System

## What It Does
It tracks objects moving on the conveyor belt, performs instance segmentation with a custom-trained model, classifies the objects with another custom-trained model, calculates the center of the object using its contours, uses a camera calibration file when computing a homography matrix to extract the object's physical coordinates, and estimates the velocity of the conveyor belt using the lowest point of the tracked object (the real velocity in FullSystemRecording.mp4 and the stress-test part of the main video is 93 mm/s). 

## How It Works
Object tracking: Uses a custom tracker to track objects on the conveyor belt.

Instance segmentation: Uses a Google Colab-trained model on a custom dataset of 2000+ images to find object contours with improved speed and metrics.

Object classification and voting: A recycling classification model (paper, glass, plastics, aluminium), also trained in Google Colab, delivers high validation accuracy (95%) and aggregates predictions across tracked frames.

Centroid calculation: After contour detection, image moments are used to calculate the center, similar to calculating the center of mass.

Camera calibration and homography matrix: The script extracts optical distortion parameters using checkerboard images, achieving a 0.261 px mean reprojection error. The main script then undistorts image points using this data along with 4 points of known pixel and millimeter coordinates to compute a 3x3 matrix that transforms image coordinates into physical ones.

Conveyor velocity estimation: The script uses a standard velocity formula and the lowest point of the tracked object to estimate the conveyor velocity (mm/s). 

Final result: Real-time object class, 2D coordinates, and conveyor velocity. 


## Repository Files
- `IMAGES/` - Folder containing images used in calibration script
- `OutputIMAGES/` - Folder containing calibration outputs
- `classificationMetrics/` - Folder containing the confusion matrix and training validation metrics
- `CLASSIFY.pt` - Classification model
- `CVTrackingCentroid.py` - The main script
- `CalibData.npz` - File containing the intrinsic matrix and distortion coefficients
- `Calibration.py` - Camera calibration script
- `ClassificationTraining.ipynb` - Google Colab script for training a classification model
- `FinalVersion` - Link towards the final version (FullSystemRecording.mp4)
- `FirstVersion` - Link towards the first version containing a resolution mismatch (demo1.mp4)
- `MITMakerPortfolio` - Link towards the project overview video
- `NEXT_STEP.md` - The plan to solve the parallax error
- `SEGMENT.pt` - Segmentation model
- `SegmentationTraining.ipynb` - Google Colab script for training a segmentation model
- `customTracker.yaml` - Custom tracker with appearance Re-Identification and an increased memory buffer

## Industry Collaboration
Developed with mentorship from an engineer at Festo Serbia to supply real-time object coordinates and material classes for a picking gripper.

## Versions
- **FirstVersion:** Without velocity estimation, containing a resolution mismatch
- **FinalVersion:** With velocity estimation and resolution mismatch corrected
- **MITMakerPortfolio-compressed:** Final summary of the project
