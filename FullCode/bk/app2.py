import os
import math
import threading
from datetime import datetime
import torch

import cv2 as cv
import numpy as np
import pickle
import pyttsx3

from ultralytics import YOLO
from shapely.geometry import Polygon, Point
# from sound_alert.sound_alert_api import tts_and_play
from speed_limit.speed_limit_api import get_speed_limit

import queue
import threading

prev_alert = None
first_alert = True


# Known average dimensions (in centimeters) for common classes
KNOWN_DIMENSIONS = {
    'person': {'height': 175, 'width': 50},  # Average human height 175cm
    'car': {'height': 150, 'width': 180},    # Average car height/width
    'truck': {'height': 350, 'width': 250},
    'bus': {'height': 320, 'width': 250},
    'motorcycle': {'height': 140, 'width': 80},
    'bicycle': {'height': 120, 'width': 60}
}

# Camera calibration parameters
FOCAL_LENGTH = 800  # Focal length in pixels
CAMERA_HEIGHT = 120  # Camera height from ground in cm (typical dashcam height)
PITCH_ANGLE = 5  # Camera pitch angle in degrees (slight downward tilt)

model = YOLO("yolov8n.pt")  # Load YOLO model

region_of_interest_vertices = None
polygon = None
frame_count = 0
prev_distances = {}  # Store previous distances for smoothing

def detect_lane_region(image, use_advanced=True):
    """
    Detect lane region in an image, optimized to work on roads with or without lane markings.
    
    Args:
        image: Input BGR image
        use_advanced: Whether to use advanced detection techniques
        
    Returns:
        List of points representing lane region polygon
    """
    height, width = image.shape[:2]
    
    # Default region if all else fails - more conservative estimate
    def get_default_region():
        # Wider trapezoid for better coverage of potential road area
        return [
            (int(0.2 * width), height),
            (int(0.45 * width), int(0.6 * height)),
            (int(0.55 * width), int(0.6 * height)),
            (int(0.8 * width), height)
        ]
    
    if not use_advanced:
        return get_default_region()
    
    # Convert to grayscale for processing
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    
    # Apply bilateral filter to reduce noise while preserving edges
    filtered = cv.bilateralFilter(gray, 9, 75, 75)
    
    # Edge detection using Canny
    edges = cv.Canny(filtered, 50, 150)
    
    # Create mask for region of interest (focus on bottom portion of image)
    roi_mask = np.zeros_like(edges)
    roi_vertices = np.array([[
        (0, height),
        (0, int(0.6 * height)),
        (width, int(0.6 * height)),
        (width, height)
    ]], dtype=np.int32)
    cv.fillPoly(roi_mask, roi_vertices, 255)
    
    # Apply ROI mask
    masked_edges = cv.bitwise_and(edges, roi_mask)
    
    # Enhance edges for roads without clear markings by adding intensity-based segmentation
    _, thresh = cv.threshold(filtered, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    thresh_masked = cv.bitwise_and(thresh, roi_mask)
    
    # Combine edge and intensity information
    combined_mask = cv.bitwise_or(masked_edges, thresh_masked)
    
    # Apply closing operation to connect nearby edges
    kernel = np.ones((5, 5), np.uint8)
    combined_mask = cv.morphologyEx(combined_mask, cv.MORPH_CLOSE, kernel)
    
    # Detect lines using probabilistic Hough transform
    lines = cv.HoughLinesP(
        combined_mask, 
        rho=1, 
        theta=np.pi/180, 
        threshold=30,  # Lower threshold to detect more lines
        minLineLength=30,  # Shorter lines allowed
        maxLineGap=250  # Larger gap tolerance for discontinuous roads
    )
    
    # Separate lines into left and right
    left_lines = []
    right_lines = []
    mid_x = width // 2
    
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Skip if line is too short (likely noise)
            if np.sqrt((x2-x1)**2 + (y2-y1)**2) < 25:
                continue
                
            # Calculate slope
            if x2 - x1 == 0:  # Avoid division by zero
                continue
                
            slope = (y2 - y1) / (x2 - x1)
            
            # Filter based on slope (exclude nearly horizontal/vertical lines)
            if abs(slope) < 0.1 or abs(slope) > 10:
                continue
                
            # Categorize as left or right based on position and slope
            # More relaxed conditions for roads without clear markings
            if slope < 0 and (x1 < mid_x or x2 < mid_x):
                left_lines.append(line[0])
            elif slope > 0 and (x1 > mid_x * 0.8 or x2 > mid_x * 0.8):
                right_lines.append(line[0])
    
    # If few lines detected, use texture-based segmentation
    if len(left_lines) < 2 or len(right_lines) < 2:
        # Apply texture-based detection for roads without markings
        # Convert to LAB color space which better separates road from surroundings
        lab = cv.cvtColor(image, cv.COLOR_BGR2Lab)
        l_channel = lab[:, :, 0]
        
        # Apply adaptive thresholding to identify road surface
        road_mask = cv.adaptiveThreshold(
            l_channel, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv.THRESH_BINARY_INV, 21, 4
        )
        
        # Apply ROI mask
        road_mask = cv.bitwise_and(road_mask, roi_mask)
        
        # Find contours in the road mask
        contours, _ = cv.findContours(road_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Find the largest contour (likely the road)
            largest_contour = max(contours, key=cv.contourArea)
            
            # Approximate the contour to simplify
            epsilon = 0.01 * cv.arcLength(largest_contour, True)
            approx = cv.approxPolyDP(largest_contour, epsilon, True)
            
            # If we have a reasonable approximation, use it to define the lane
            if len(approx) >= 4:
                # Extract leftmost and rightmost points at different heights
                y_bottom = height
                y_top = int(0.6 * height)
                
                # Find points near these y-coordinates
                bottom_points = [pt[0] for pt in approx if abs(pt[0][1] - y_bottom) < height * 0.1]
                top_points = [pt[0] for pt in approx if abs(pt[0][1] - y_top) < height * 0.1]
                
                if bottom_points and top_points:
                    # Get leftmost and rightmost points
                    bottom_x_sorted = sorted(bottom_points, key=lambda p: p[0])
                    top_x_sorted = sorted(top_points, key=lambda p: p[0])
                    
                    if len(bottom_x_sorted) >= 2 and len(top_x_sorted) >= 2:
                        left_x_bottom = bottom_x_sorted[0][0]
                        right_x_bottom = bottom_x_sorted[-1][0]
                        left_x_top = top_x_sorted[0][0]
                        right_x_top = top_x_sorted[-1][0]
                        
                        # Create polygon points
                        lane_polygon = [
                            (left_x_bottom, y_bottom),
                            (left_x_top, y_top),
                            (right_x_top, y_top),
                            (right_x_bottom, y_bottom)
                        ]
                        
                        # Ensure points are within image bounds
                        lane_polygon = [(max(0, min(width-1, x)), max(0, min(height-1, y))) 
                                       for x, y in lane_polygon]
                        
                        return lane_polygon
    
    # Process detected lines if we have enough
    if len(left_lines) >= 2 and len(right_lines) >= 2:
        # Extract points from lines
        left_x, left_y = [], []
        right_x, right_y = [], []
        
        for x1, y1, x2, y2 in left_lines:
            left_x.extend([x1, x2])
            left_y.extend([y1, y2])
            
        for x1, y1, x2, y2 in right_lines:
            right_x.extend([x1, x2])
            right_y.extend([y1, y2])
        
        # Calculate polynomial fits
        left_fit = np.polyfit(left_y, left_x, 1)
        right_fit = np.polyfit(right_y, right_x, 1)
        
        # Generate points for polygon
        y_bottom = height
        y_top = int(0.6 * height)
        
        # Calculate x-coordinates at top and bottom
        left_x_bottom = int(left_fit[0] * y_bottom + left_fit[1])
        left_x_top = int(left_fit[0] * y_top + left_fit[1])
        
        right_x_bottom = int(right_fit[0] * y_bottom + right_fit[1])
        right_x_top = int(right_fit[0] * y_top + right_fit[1])
        
        # Create polygon points
        lane_polygon = [
            (left_x_bottom, y_bottom),
            (left_x_top, y_top),
            (right_x_top, y_top),
            (right_x_bottom, y_bottom)
        ]
        
        # Validate the lane width
        top_width = right_x_top - left_x_top
        bottom_width = right_x_bottom - left_x_bottom
        
        # Check if lane width is reasonable (not too narrow or wide)
        if (0.2 * width < top_width < 0.8 * width and 
            0.2 * width < bottom_width < 0.9 * width):
            # Ensure points are within image bounds
            lane_polygon = [(max(0, min(width-1, x)), max(0, min(height-1, y))) 
                           for x, y in lane_polygon]
            return lane_polygon
    
    # Fallback to default region if all other methods fail
    return get_default_region()

def is_in_lane(box, min_iou=0.05):
    """Check if a bounding box is in the detected lane"""
    x1, y1, x2, y2 = box
    box_poly = Polygon([
        (x1, y1),
        (x2, y1),
        (x2, y2),
        (x1, y2)
    ])
    if not box_poly.is_valid or not polygon.is_valid:
        return False
        
    # Calculate bottom center point of the box (where it touches the ground)
    bottom_center = Point((x1 + x2) / 2, y2)
    
    # Check if bottom center is in lane
    if polygon.contains(bottom_center):
        return True
        
    # Check overlap area ratio as a backup
    inter_area = polygon.intersection(box_poly).area
    box_area = box_poly.area
    iou = inter_area / box_area if box_area > 0 else 0
    return iou > min_iou

def change_cords_boxes(box):
    """Convert center format to corner format"""
    x, y, w, h = box
    w, h = w // 2, h // 2
    x1, y1, x2, y2 = int(abs(x - w)), int(abs(y - h)), int(abs(x + w)), int(abs(y + h))
    return (x1, y1, x2, y2)

def get_objects_in_lane(output):
    """Filter detected objects to those in the lane and exclude people overlapping with vehicles"""
    # Convert tensor to numpy array properly
    bbox = output[0].boxes.xywh.cpu().numpy() if output[0].boxes.xywh.is_cuda else output[0].boxes.xywh.numpy()
    classnames = output[0].names
    confidence = output[0].boxes.conf.cpu().numpy() if output[0].boxes.conf.is_cuda else output[0].boxes.conf.numpy()
    predicted_cls_id = output[0].boxes.cls.cpu().numpy() if output[0].boxes.cls.is_cuda else output[0].boxes.cls.numpy()
    
    # Filter by lane position
    filtered_ids = [i for i in range(len(bbox)) if is_in_lane(change_cords_boxes(bbox[i]), min_iou=0.10)]
    
    # Filter by confidence (at least 0.4)
    filtered_ids = [i for i in filtered_ids if confidence[i] > 0.4]
    
    # Identify person and vehicle indices
    person_indices = [i for i in filtered_ids if classnames[int(predicted_cls_id[i])] == 'person']
    vehicle_indices = [i for i in filtered_ids if classnames[int(predicted_cls_id[i])] in ['car', 'truck', 'bus', 'motorcycle']]
    
    # Filter out people who overlap with vehicles more than 10%
    eligible_persons = []
    for person_idx in person_indices:
        person_box = bbox[person_idx]
        is_eligible = True
        
        for vehicle_idx in vehicle_indices:
            vehicle_box = bbox[vehicle_idx]
            iou_value = calculate_iou(person_box, vehicle_box)
            
            if iou_value > 0.10:  # If IoU > 10%, person is not eligible
                is_eligible = False
                break
                
        if is_eligible:
            eligible_persons.append(person_idx)
    
    # Final filtered list includes all vehicles and eligible persons
    final_filtered_ids = [i for i in filtered_ids if i in vehicle_indices or i in eligible_persons]
    
    return {
        "class_names": classnames,
        "confidents": confidence[final_filtered_ids],
        "predicted class ids": predicted_cls_id[final_filtered_ids],
        "bbox": bbox[final_filtered_ids]
    }

def calculate_iou(box1, box2):
    """
    Calculate IoU between two boxes
    Each box is in [x_center, y_center, width, height] format
    """
    # Convert from [x_center, y_center, width, height] to [x1, y1, x2, y2]
    box1_x1 = box1[0] - box1[2]/2
    box1_y1 = box1[1] - box1[3]/2
    box1_x2 = box1[0] + box1[2]/2
    box1_y2 = box1[1] + box1[3]/2
    
    box2_x1 = box2[0] - box2[2]/2
    box2_y1 = box2[1] - box2[3]/2
    box2_x2 = box2[0] + box2[2]/2
    box2_y2 = box2[1] + box2[3]/2
    
    # Calculate area of each box
    box1_area = box1[2] * box1[3]
    box2_area = box2[2] * box2[3]
    
    # Calculate coordinates of intersection
    x1 = max(box1_x1, box2_x1)
    y1 = max(box1_y1, box2_y1)
    x2 = min(box1_x2, box2_x2)
    y2 = min(box1_y2, box2_y2)
    
    # Calculate area of intersection
    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)
    intersection_area = intersection_width * intersection_height
    
    # Calculate IoU
    union_area = box1_area + box2_area - intersection_area
    iou = intersection_area / union_area if union_area > 0 else 0
    
    return iou

def calculate_distance(bbox, class_id, class_names, frame_width, frame_height, object_id=None):
    """
    Calculate distance using triangle similarity with temporal smoothing
    """
    global prev_distances
    
    x, y, w, h = bbox
    class_name = class_names[int(class_id)]
    
    # Default to car if class not in our known dimensions
    if class_name not in KNOWN_DIMENSIONS:
        class_name = 'car'
    
    # Get real-world dimensions
    real_width = KNOWN_DIMENSIONS[class_name]['width']
    real_height = KNOWN_DIMENSIONS[class_name]['height']
    
    # Calculate distance using triangle similarity
    distance_by_width = (real_width * FOCAL_LENGTH) / w
    distance_by_height = (real_height * FOCAL_LENGTH) / h
    
    # Improved weighting based on position in frame
    # Objects at the center are more reliable for width-based distance
    # Objects at the sides are more reliable for height-based distance
    center_x = x
    center_weight = 1.0 - min(abs(center_x - frame_width/2) / (frame_width/2), 1.0)
    
    # Adjusted weighting
    if class_name in ['car', 'truck', 'bus']:
        # For vehicles
        width_weight = 0.7 + (center_weight * 0.2)  # 0.7-0.9 based on position
        height_weight = 1.0 - width_weight
    else:
        # For people and other objects
        width_weight = 0.5
        height_weight = 0.5
    
    # Calculate weighted distance
    distance = (distance_by_width * width_weight) + (distance_by_height * height_weight)
    
    # Account for camera pitch and height
    # The ground plane distance is different from the direct distance
    # This is more accurate for objects on the road
    bottom_y = y + h/2  # bottom center of object
    
    # Calculate ground plane distance using camera height and pitch
    if bottom_y < frame_height:  # Avoid division by zero
        # Calculate angle from camera to object bottom in the vertical plane
        angle_in_vertical_plane = math.atan((frame_height/2 - bottom_y) / FOCAL_LENGTH)
        angle_to_ground = angle_in_vertical_plane + math.radians(PITCH_ANGLE)
        
        # Calculate ground distance based on camera height
        if angle_to_ground > 0:  # Avoid division by zero or negative values
            ground_distance = CAMERA_HEIGHT / math.tan(angle_to_ground) / 100  # Convert to meters
            
            # Use ground distance if reasonable, otherwise use the original distance
            if 0.5 < ground_distance < distance * 1.5:
                distance = ground_distance
    
    # Convert to meters
    distance_meters = distance / 100
    
    # Apply temporal smoothing if we have previous distance for this object
    if object_id is not None and object_id in prev_distances:
        prev_dist = prev_distances[object_id]
        # Weighted average with more weight to current measurement
        smoothed_distance = 0.3 * prev_dist + 0.7 * distance_meters
        prev_distances[object_id] = smoothed_distance
        return smoothed_distance
    elif object_id is not None:
        # Store current distance for future smoothing
        prev_distances[object_id] = distance_meters
        
    return distance_meters

def assign_object_ids(current_objects, prev_objects, iou_threshold=0.5):
    """
    Track objects across frames based on IoU overlap
    Returns a list of object IDs corresponding to the current objects
    """
    # Fix the empty check - check if it's None or if it's an empty list/array
    if prev_objects is None or len(prev_objects) == 0:
        # Initial frame - assign new IDs to all objects
        return list(range(len(current_objects)))
    
    current_boxes = [change_cords_boxes(box) for box in current_objects]
    prev_boxes = [change_cords_boxes(box) for box in prev_objects]
    
    # Calculate IoU matrix
    iou_matrix = np.zeros((len(current_boxes), len(prev_boxes)))
    for i, current_box in enumerate(current_boxes):
        for j, prev_box in enumerate(prev_boxes):
            # Calculate overlap area
            x_overlap = max(0, min(current_box[2], prev_box[2]) - max(current_box[0], prev_box[0]))
            y_overlap = max(0, min(current_box[3], prev_box[3]) - max(current_box[1], prev_box[1]))
            overlap_area = x_overlap * y_overlap
            
            # Calculate union area
            current_area = (current_box[2] - current_box[0]) * (current_box[3] - current_box[1])
            prev_area = (prev_box[2] - prev_box[0]) * (prev_box[3] - prev_box[1])
            union_area = current_area + prev_area - overlap_area
            
            # Calculate IoU
            iou_matrix[i, j] = overlap_area / union_area if union_area > 0 else 0
    
    # Assign IDs based on maximum IoU
    assigned_ids = []
    for i in range(len(current_boxes)):
        if np.max(iou_matrix[i]) > iou_threshold:
            # Assign the ID of the previous object with highest IoU
            prev_idx = np.argmax(iou_matrix[i])
            assigned_ids.append(prev_idx)
        else:
            # Assign a new ID
            assigned_ids.append(len(prev_boxes) + i)
    
    return assigned_ids

def draw_lane_overlay(image, lane_vertices, show_debug=False, show_lane=False):

    if not show_lane: 
        return image

    """Draw lane overlay with gradient color indicating safe distance zones"""
    height, width = image.shape[:2]
    
    # Create overlay images
    lane_overlay = image.copy()
    debug_overlay = image.copy() if show_debug else None
    
    # Draw lane polygon
    lane_poly = np.array([lane_vertices], dtype=np.int32)
    
    # Create gradient overlay for lane
    gradient_overlay = np.zeros_like(image)
    
    # Define distance zones (in pixels from bottom of image)
    near_zone = int(0.7 * height)  # Red zone - close to camera
    mid_zone = int(0.5 * height)   # Yellow zone - medium distance
    
    # Create gradient mask
    for y in range(mid_zone, height):
        # Calculate gradient: red for near, yellow for mid, green for far
        if y > near_zone:
            # Red zone (close to camera)
            alpha = 0.3  # Higher transparency
            color = (0, 0, 255)  # Red
        else:
            # Transition from yellow to green
            normalized_pos = (y - mid_zone) / (near_zone - mid_zone)
            g = int(255 - normalized_pos * 90)  # Green decreases as we move down
            alpha = 0.2  # Lower transparency
            color = (0, g, 255)  # Yellow to orange
            
        # Draw horizontal line with calculated color
        cv.line(gradient_overlay, (0, y), (width, y), color, 1)
    
    # Apply gradient overlay inside lane polygon
    mask = np.zeros((height, width), dtype=np.uint8)
    cv.fillPoly(mask, lane_poly, 255)
    
    # Apply mask to gradient overlay
    masked_overlay = cv.bitwise_and(gradient_overlay, gradient_overlay, mask=mask)
    
    # Blend overlay with original image
    cv.addWeighted(masked_overlay, 0.3, lane_overlay, 1, 0, lane_overlay)
    
    # Draw lane polygon outline
    cv.polylines(lane_overlay, lane_poly, isClosed=True, color=(0, 255, 0), thickness=2)
    
    # Add debug information if requested
    if show_debug:
        # Draw distance markers
        for dist in range(5, 30, 5):  # 5m, 10m, 15m, 20m, 25m
            # Approximate pixel y-position for this distance
            # Using inverse triangle similarity: pixel_height = (FOCAL_LENGTH * real_height) / distance
            marker_y = height - int((FOCAL_LENGTH * 150) / (dist * 100))  # Height of 150cm object
            
            if 0 < marker_y < height:
                cv.line(debug_overlay, (0, marker_y), (width, marker_y), (255, 0, 0), 1)
                cv.putText(debug_overlay, f"{dist}m", (10, marker_y - 5), 
                           cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Blend debug info with lane overlay
        cv.addWeighted(debug_overlay, 0.7, lane_overlay, 0.3, 0, lane_overlay)
    
    return lane_overlay

def speed_reduction_for_safe_distance(current_speed, current_distance, second_rule=2):
    # Convert current speed to meters per second
    speed_m_per_s = current_speed * 0.27778
    
    # Calculate the required safe distance using the 2-second rule
    required_safe_distance = speed_m_per_s * second_rule
    
    # Check if the current distance is less than the safe distance
    if current_distance < required_safe_distance:
        # Calculate the new speed to maintain the safe distance
        new_speed_m_per_s = current_distance / second_rule
        new_speed_kmh = new_speed_m_per_s / 0.27778
        
        # Calculate how much to reduce speed
        # speed_reduction = current_speed - new_speed_kmh
        
        # return round(required_safe_distance, 2), round(new_speed_kmh, 2), round(speed_reduction, 2)
        return round(required_safe_distance), round(new_speed_kmh)
    else:
        return required_safe_distance, None

def draw_results_and_safe_speed(image, result_dict, lane_vertices, prev_boxes=None, current_speed=30, show_lane=False):
    """Draw results with distance estimation and tracking info"""
    height, width = image.shape[:2]
    
    # Draw lane overlay first
    output_image = draw_lane_overlay(image.copy(), lane_vertices, show_debug=False, show_lane=show_lane)
    
    # Get detection info
    bbox = result_dict['bbox']
    conf = result_dict['confidents']
    class_names = result_dict['class_names']
    classes = result_dict['predicted class ids']
    
    # Track objects across frames
    object_ids = assign_object_ids(bbox, prev_boxes) if prev_boxes is not None else list(range(len(bbox)))
    
    distances = []
    for i, (box, obj_id) in enumerate(zip(bbox, object_ids)):
        clas = class_names[int(classes[i])]
        x1, y1, x2, y2 = change_cords_boxes(box)
        
        # Calculate distance with temporal smoothing
        distance = calculate_distance(box, classes[i], class_names, width, height, obj_id)
        
        # Color code based on distance
        if distance < 10:  # Less than 10 meters
            color = (0, 0, 255)  # Red - danger
            thickness = 3
        elif distance < 20:  # Less than 20 meters
            color = (0, 165, 255)  # Orange - caution
            thickness = 2
        else:
            color = (0, 255, 0)  # Green - safe
            thickness = 2
        
        # Draw bounding box
        cv.rectangle(output_image, (x1, y1), (x2, y2), color, thickness)
        
        # Calculate time-to-collision (simplified)
        ttc = "N/A"
        if obj_id in prev_distances:
            prev_dist = prev_distances[obj_id]
            # If getting closer (negative speed)
            speed = distance - prev_dist  # m/frame
            if speed < 0:
                # Convert to m/s assuming 30 fps
                speed_mps = speed * 30  # m/s
                if speed_mps < 0:
                    ttc = f"{-distance / speed_mps:.1f}s"
        
        # Display class, confidence, distance and ttc
        distance_text = f"{distance:.1f}m"
        label_text = f"{clas} | {distance_text}"
        
        if width*0.2<=x1+(abs(x1-x2)/2)<=width*0.8:
            distances.append(distance)
        # Draw background rectangle for text
        text_size = cv.getTextSize(label_text, cv.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        cv.rectangle(output_image, (x1-2, y1 - 25), (x1 + text_size[0], y1), color, -1)
        
        # Draw text
        cv.putText(output_image, label_text, (x1, y1 - 7), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        # cv.putText(output_image, distance_text, (x1, y1+20), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show TTC if available
        if ttc != "N/A":
            cv.putText(output_image, f"TTC: {ttc}", (x1, y2 + 50), cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw distance line from bottom center to object
        bottom_center = (width // 2, height)
        object_bottom = (x1 + (x2 - x1) // 2, y2)
        cv.line(output_image, bottom_center, object_bottom, color, 1)

    safe_speed = 0
    if len(distances)>0 and current_speed>0:
        min_distance = min(distances)
        safe_distance_required, safe_speed = speed_reduction_for_safe_distance(current_speed, min_distance, 1)

        # cv.putText(output_image, "Safe Speed: "+str(safe_speed)+" k/h", (1000, 30), cv.FONT_HERSHEY_COMPLEX, 0.7, (0,0,255), 2)
        if safe_speed:
            cv.putText(output_image, "Safe Speed: "+str(safe_speed)+" km/hr" if current_speed>0 else "Your Vehicle is stopped!", (int(output_image.shape[1]*0.5), 30), cv.FONT_HERSHEY_COMPLEX, 1, (100, 0, 255), 2)
    
    return output_image, bbox, safe_speed

# Global variables
prev_alert = None
first_alert = True
polygon = None
region_of_interest_vertices = None
frame_count = 0


# Global queue and control event
tts_queue = queue.Queue()
tts_event = threading.Event()

def tts_and_play(text):
    """Your actual TTS playback function here."""
    print(f"[TTS SPEAK] {text}")
    # put your pyttsx3 or gTTS + playsound code here
    # Example with pyttsx3:
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

def tts_worker():
    while True:
        text = tts_queue.get()
        if text is None:
            break  # exit thread if None is pushed
        print(f"[TTS Worker] Playing: {text}")
        tts_and_play(text)
        tts_event.clear()  # Reset after completion

def safe_tts_play(text):
    if not tts_event.is_set():
        print(f"[TTS Queue Put]: {text}")
        tts_event.set()
        tts_queue.put(text)

# # Function for object detection and video playback
# def detect_objects(file_path_demo, show_lane=False, save_output=True):
#     global prev_alert, first_alert

#     speed_limit_default = get_speed_limit("Rue Sherbrooke Ouest (West Sherbrooke Street), Montreal, Quebec, Canada")
    
#     video_path = None
#     speed_path = None
#     files = os.listdir(file_path_demo)

#     for file in files: 
#         if file.endswith('.pkl'):
#             speed_path = os.path.join(file_path_demo, file)
#         else: 
#             video_path = os.path.join(file_path_demo, file)

#     """Main function to detect objects and estimate distances"""
#     global polygon, region_of_interest_vertices, frame_count
    
#     with open(speed_path, "rb") as file: 
#         speed_per_frame = pickle.load(file)

#     cap = cv.VideoCapture(video_path)
    
#     # Get video properties for output
#     frame_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
#     frame_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
#     fps = int(cap.get(cv.CAP_PROP_FPS))
    
#     # Calculate the output dimensions consistently
#     scale_factor = 0.4
#     output_height = int(frame_height * scale_factor)
#     output_width = int(frame_width * scale_factor)
    
#     if save_output:
#         # Create output video writer
#         fourcc = cv.VideoWriter_fourcc(*'XVID')
#         out = cv.VideoWriter('output_with_distance_improved.avi', fourcc, fps, (output_width, output_height))
        
#     prev_boxes = None  # Store previous frame's bounding boxes for tracking
#     lane_update_interval = 10  # Update lane every 10 frames
#     i_for_speed = 0
    
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
            
#         if frame.shape[0] > 1000 or frame.shape[0] > 1000:
#             frame = cv.resize(frame, (output_width, output_height))
            
#         frame_count += 1
        
#         output = model(frame)

#         if region_of_interest_vertices is None or frame_count % lane_update_interval == 0:
#             new_roi = detect_lane_region(frame, use_advanced=True)
#             top_left = new_roi[1]
#             top_right = new_roi[2]
#             new_roi[1] = [min(top_left[0], top_right[0]), top_left[1]]
#             new_roi[2] = [max(top_left[0], top_right[0]), top_right[1]]

#             if region_of_interest_vertices is not None:
#                 alpha = 0.3  # Weight for new ROI
#                 smoothed_roi = []
#                 for i in range(len(region_of_interest_vertices)):
#                     old_x, old_y = region_of_interest_vertices[i]
#                     new_x, new_y = new_roi[i]
#                     smoothed_x = int((1-alpha) * old_x + alpha * new_x)
#                     smoothed_y = int((1-alpha) * old_y + alpha * new_y)
#                     smoothed_roi.append((smoothed_x, smoothed_y))
#                 region_of_interest_vertices = smoothed_roi
#             else:
#                 region_of_interest_vertices = new_roi

#         if polygon is None or frame_count % lane_update_interval == 0:
#             polygon = Polygon(region_of_interest_vertices)
        
#         result_filtered = get_objects_in_lane(output)
        
#         if i_for_speed < len(speed_per_frame):
#             frame_speed = speed_per_frame[i_for_speed]

#             now_time = datetime.now()

#             if int(frame_speed) > int(speed_limit_default):
#                 if prev_alert is None or (now_time - prev_alert).seconds > 30:
#                     tts_queue.put(f"Restricted Speed Limit Exceeded")
#                     print("TTS Queue Put:", "Restricted Speed Limit Exceeded")
#                     prev_alert = now_time


#         drawn_frame, current_boxes, safe_speed = draw_results_and_safe_speed(frame.copy(), result_filtered, region_of_interest_vertices, prev_boxes, frame_speed, show_lane=show_lane)
        
#         prev_boxes = current_boxes if len(current_boxes) > 0 else None

#         if i_for_speed < len(speed_per_frame):
#             frame_speed = speed_per_frame[i_for_speed]
#             cv.putText(drawn_frame, f'Actual speed : {int(frame_speed)} km/hr', (0, 30), cv.FONT_HERSHEY_COMPLEX, 1, (255, 50, 0), 2)
#             cv.putText(drawn_frame, f'Speed Limit : {speed_limit_default} km/hr', (0, 80), cv.FONT_HERSHEY_COMPLEX, 1, (0,255, 255), 2)
#             i_for_speed += 1

#         if drawn_frame.shape[:2] != (output_height, output_width):
#             drawn_frame = cv.resize(drawn_frame, (output_width, output_height))

#         if drawn_frame.size > 0 and save_output:
#             out.write(drawn_frame)

#         if drawn_frame is not None:
#             cv.imshow("Improved Distance Estimation", drawn_frame)

#         if cv.waitKey(5) & 0xFF == ord('q'):
#             break

#         now_time = datetime.now()
#         is_one_minute = None
#         if prev_alert is not None: 
#             is_one_minute = (now_time-prev_alert).seconds>3

#         if safe_speed and safe_speed*1.5<frame_speed and (is_one_minute or first_alert): 
#             tts_queue.put(f"Over speed, Safe speed {safe_speed} Kilometer per hour")
#             if first_alert: 
#                 first_alert = False
#             prev_alert = now_time


#     cap.release()
#     out.release()
#     cv.destroyAllWindows()


# if __name__ == "__main__":
#     # Start TTS worker thread
#     tts_thread = threading.Thread(target=tts_worker, daemon=True)
#     tts_thread.start()
#     print(f"{os.getcwd() = }")
#     demo_path = os.path.join(os.getcwd(), r"video_files_demo", r"sample_dashcam")
#     # Start your main object detection logic (via multiprocessing or thread)
#     Main_Thread = threading.Thread(
#         target=detect_objects,
#         args=(demo_path,),
#         kwargs={'show_lane': False, "save_output":False}
#     )
#     Main_Thread.start()



#----------------------------------


import cv2 as cv
import os
import pickle
import threading
import queue
from datetime import datetime
from shapely.geometry import Polygon

# Global states
prev_alert = None
first_alert = True
polygon = None
region_of_interest_vertices = None
frame_count = 0

# Communication queues
frame_queue = queue.Queue()
stop_event = threading.Event()


import os
import cv2 as cv
import torch
import pickle
import threading
from datetime import datetime
from pathlib import Path
from queue import Queue
import time

# Global variables for alerting and speed
prev_alert, first_alert = None, True

# Function to simulate text-to-speech processing (for alert notifications)
def tts_worker():
    while True:
        # Simulate TTS queue processing
        message = tts_queue.get()
        if message:
            print(f"ALERT: {message}")
            # Here you would invoke your TTS system to speak the message.
            # For now, we just print it.
        time.sleep(1)

# Renderer class to display images safely in the main thread
class Renderer(threading.Thread):
    def __init__(self, image_queue):
        threading.Thread.__init__(self)
        self.image_queue = image_queue

    def run(self):
        while True:
            # If there's an image in the queue, process and show it
            if not self.image_queue.empty():
                image = self.image_queue.get()
                print('Showing image in main thread...')
                cv.imshow('Improved Distance Estimation', image)
                cv.waitKey(1)  # Process the event queue (refresh window)
            else:
                time.sleep(0.1)  # Avoid busy-waiting, sleep for a bit


def detect_objects(file_path_demo, show_lane=False, save_output=True):
    global prev_alert, first_alert, polygon

    speed_limit_default = get_speed_limit("Rue Sherbrooke Ouest (West Sherbrooke Street), Montreal, Quebec, Canada")
    
    video_path = None
    speed_path = None
    files = os.listdir(file_path_demo)

    for file in files:
        if file.endswith('.pkl'):
            speed_path = os.path.join(file_path_demo, file)
        else:
            video_path = os.path.join(file_path_demo, file)

    with open(speed_path, "rb") as file: 
        speed_per_frame = pickle.load(file)

    cap = cv.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("Error: Could not open video file.")
        return
    
    frame_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv.CAP_PROP_FPS))
    
    scale_factor = 0.4
    output_height = int(frame_height * scale_factor)
    output_width = int(frame_width * scale_factor)
    
    if save_output:
        fourcc = cv.VideoWriter_fourcc(*'XVID')
        out = cv.VideoWriter('output_with_distance_improved.avi', fourcc, fps, (output_width, output_height))

    prev_boxes = None  
    lane_update_interval = 10  
    i_for_speed = 0

    # Initialize frame_count and region_of_interest_vertices
    frame_count = 0  # Initialize frame_count
    region_of_interest_vertices = None  # Initialize region_of_interest_vertices

    # Initialize the image queue for thread communication
    image_queue = Queue()

    # Create and start the renderer thread
    render_thread = Renderer(image_queue)
    render_thread.start()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame.")
            break
            
        frame_count += 1  # Now frame_count is initialized and can be used
        
        frame = cv.resize(frame, (output_width, output_height))
        
        output = model(frame)

        # Ensure region_of_interest_vertices is initialized
        if region_of_interest_vertices is None or frame_count % lane_update_interval == 0:
            new_roi = detect_lane_region(frame, use_advanced=True)
            top_left = new_roi[1]
            top_right = new_roi[2]
            new_roi[1] = [min(top_left[0], top_right[0]), top_left[1]]
            new_roi[2] = [max(top_left[0], top_right[0]), top_right[1]]

            if region_of_interest_vertices is not None:
                alpha = 0.3
                smoothed_roi = []
                for i in range(len(region_of_interest_vertices)):
                    old_x, old_y = region_of_interest_vertices[i]
                    new_x, new_y = new_roi[i]
                    smoothed_x = int((1-alpha) * old_x + alpha * new_x)
                    smoothed_y = int((1-alpha) * old_y + alpha * new_y)
                    smoothed_roi.append((smoothed_x, smoothed_y))
                region_of_interest_vertices = smoothed_roi
            else:
                region_of_interest_vertices = new_roi

        if polygon is None or frame_count % lane_update_interval == 0:
            polygon = Polygon(region_of_interest_vertices)
        
        result_filtered = get_objects_in_lane(output)
        
        if i_for_speed < len(speed_per_frame):
            frame_speed = speed_per_frame[i_for_speed]
            now_time = datetime.now()

            if int(frame_speed) > int(speed_limit_default):
                if prev_alert is None or (now_time - prev_alert).seconds > 30:
                    tts_queue.put(f"Restricted Speed Limit Exceeded")
                    print("TTS Queue Put:", "Restricted Speed Limit Exceeded")
                    prev_alert = now_time

        drawn_frame, current_boxes, safe_speed = draw_results_and_safe_speed(frame.copy(), result_filtered, region_of_interest_vertices, prev_boxes, frame_speed, show_lane=show_lane)
        
        prev_boxes = current_boxes if len(current_boxes) > 0 else None

        if i_for_speed < len(speed_per_frame):
            frame_speed = speed_per_frame[i_for_speed]
            cv.putText(drawn_frame, f'Actual speed : {int(frame_speed)} km/hr', (0, 30), cv.FONT_HERSHEY_COMPLEX, 1, (255, 50, 0), 2)
            cv.putText(drawn_frame, f'Speed Limit : {speed_limit_default} km/hr', (0, 80), cv.FONT_HERSHEY_COMPLEX, 1, (0,255, 255), 2)
            i_for_speed += 1

        if drawn_frame.shape[:2] != (output_height, output_width):
            drawn_frame = cv.resize(drawn_frame, (output_width, output_height))

        if drawn_frame.size > 0 and save_output:
            out.write(drawn_frame)

        # Put the frame in the image queue for rendering
        if drawn_frame is not None:
            image_queue.put(drawn_frame)

        if cv.waitKey(5) & 0xFF == ord('q'):
            break

        now_time = datetime.now()
        is_one_minute = None
        if prev_alert is not None: 
            is_one_minute = (now_time-prev_alert).seconds>3

        if safe_speed and safe_speed*1.5<frame_speed and (is_one_minute or first_alert): 
            tts_queue.put(f"Over speed, Safe speed {safe_speed} Kilometer per hour")
            if first_alert: 
                first_alert = False
            prev_alert = now_time

    cap.release()
    if save_output:
        out.release()
    cv.destroyAllWindows()


# Main function to initiate the threads and start object detection
if __name__ == "__main__":
    # Start the TTS worker thread
    tts_queue = Queue()  # Queue for text-to-speech messages
    tts_thread = threading.Thread(target=tts_worker, daemon=True)
    tts_thread.start()

    print(f"{os.getcwd() = }")
    demo_path = os.path.join(os.getcwd(), r"video_files_demo", r"sample_dashcam")
    
    # Start the main detection thread
    Main_Thread = threading.Thread(
        target=detect_objects,
        args=(demo_path, ),
        kwargs={'show_lane': False, "save_output": False}
    )
    Main_Thread.start()
    Main_Thread.join()  # Wait for the detection thread to finish
    cv.destroyAllWindows()  # Ensure any OpenCV windows are closed

