# Computer Vision Sorting System

## What It Does
It tracks objects moving on the conveyor belt, performs instance segmentation with a custom-trained model, classifies the objects with another custom-trained model, calculates the center of the object using its contours, and uses a camera calibration file when computing a homography matrix to extract the object's physical coordinates.

## How It Works
Object tracking: Uses a custom tracker to track objects on the conveyor belt.

Instance segmentation: Uses a Google Colab-trained model on a custom dataset of 2000+ images to find object contours with improved speed and metrics.

Object classification and voting: A recycling classification model (paper, glass, plastics, aluminium), also trained in Google Colab, delivers high validation accuracy(95%).

Centroid calculation: After contour detection, image moments are used to calculate the center, similar to calculating the center of mass.

Camera calibration and homography matrix: The script extracts optical distortion parameters using checkerboard images. The main script then uses this data along with 4 points of known pixel and millimeter coordinates to compute a 3x3 matrix that transforms image coordinates into physical ones. 

Final result: Real-time object class and 2D coordinates. 


## Repository Files

## How To Run

## Industry Collaboration
Developed with mentorship from an engineer at Festo Serbia to supply real-time object coordinates and material classes for a picking gripper.
