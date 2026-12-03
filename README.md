# Computer Vision Sorting System

## What It Does
It tracks objects moving on the conveyor belt, performs instance segmentation with a custom-trained model, classifies the objects with another custom-trained model, calculates the center of the object using its contours, and uses a camera calibration file when computing a spatial transformation matrix to extract the object's physical coordinates.

## How It Works
Object tracking: Uses a custom tracker to track objects on the conveyor belt.

Instance segmentation: The script uses a model trained in Google Colab, for better training speed and metrics returns. The model is trained on a custom data set of over 2000 images. The model's job is finding object contours.

Object classification and voting: A model trained specially for object classification(paper, glass, plastics, aluminium) is used to distinguish recycling materials. This model was also trained in Google Colab, and has impressive validation accuracy(95.7%). 


## Repository Files

## How To Run

## Industry Collaboration
