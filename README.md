

https://github.com/user-attachments/assets/b09e7748-ebf3-4d76-b492-76bec5d61412





https://github.com/user-attachments/assets/75f8d754-f64c-40e1-96b9-06030aa77a24


# Computer Vision Sorting System

## What It Does
It tracks objects moving on the conveyor belt, performs instance segmentation with a custom-trained model, classifies the objects with another custom-trained model, calculates the center of the object using its contours, and uses a camera calibration file when computing a homography matrix to extract the object's physical coordinates.

## How It Works
Object tracking: Uses a custom tracker to track objects on the conveyor belt.

Instance segmentation: Uses a Google Colab-trained model on a custom dataset of 2000+ images to find object contours with improved speed and metrics.

Object classification and voting: A recycling classification model (paper, glass, plastics, aluminium), also trained in Google Colab, delivers high validation accuracy (95%) and aggregates predictions across tracked frames.

Centroid calculation: After contour detection, image moments are used to calculate the center, similar to calculating the center of mass.

Camera calibration and homography matrix: The script extracts optical distortion parameters using checkerboard images. The main script then uses this data along with 4 points of known pixel and millimeter coordinates to compute a 3x3 matrix that transforms image coordinates into physical ones. 

Final result: Real-time object class and 2D coordinates. 


## Repository Files
- `IMAGES/` - Folder containing images used in calibration script
- `classificationMetrics/` - Folder containing the confusion matrix and training validation metrics
- `CLASSIFY.pt` - Classification model
- `CVTrackingCentroid.py` - The main script
- `CalData.npz` - File containing the intrinsic matrix and distortion coefficients
- `Calibration.py` - Camera calibration script
- `ClassificationTraining.ipynb` - Google Colab script for training a classification model
- `SEGMENT.pt` - Segmentation model
- `SegmentationTraining.ipynb` - Google Colab script for training a segmentation model
- `customTracker.yaml` - Custom tracker with appearance Re-Identification and an increased memory buffer

## Industry Collaboration
Developed with mentorship from an engineer at Festo Serbia to supply real-time object coordinates and material classes for a picking gripper.
