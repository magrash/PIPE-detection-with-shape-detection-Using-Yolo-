import cv2
import numpy as np
import time

# --- Configuration for Pipe Detection ---
# These parameters would need tuning based on the actual video feed
MIN_PIPE_AREA = 1000      # Minimum pixel area for a detected shape to be considered a pipe
MAX_ASPECT_RATIO = 0.5   # Maximum width/height ratio (pipes are tall and thin, so ratio is low)
IMAGE_PATH = r"D:\shape detection\s.png" # Path to the user's static image file

# The generate_simulated_frame function is removed as we are now processing a static image.

def detect_and_count_pipes(frame):
    """
    Applies classic computer vision techniques (Thresholding, Contours) to count pipes.
    """
    # Check if the frame is valid
    if frame is None:
        return None, 0

    # 1. Preprocessing: Convert to grayscale and apply Gaussian blur for noise reduction
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. Binarization: Use adaptive thresholding to separate pipes from the background
    # Adaptive thresholding is robust to changes in lighting (like shadows on the pipes)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 11, 2
    )

    # 3. Morphological Operations: Close small gaps and smooth shapes
    kernel = np.ones((5, 5), np.uint8)
    # Closing (dilation followed by erosion) is good for filling holes
    mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # 4. Find Contours: Identify all distinct shapes in the processed image
    # cv2.RETR_EXTERNAL retrieves only the outer contours (we don't want holes inside pipes)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    pipe_count = 0
    
    # 5. Contour Filtering and Counting
    for contour in contours:
        # Calculate bounding rectangle properties
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        
        # Calculate aspect ratio (width / height)
        aspect_ratio = w / h if h > 0 else 0
        
        # Filter 1: Area Filter (eliminate noise and very small objects)
        if area < MIN_PIPE_AREA:
            continue
        
        # Filter 2: Aspect Ratio Filter (pipes are tall and thin)
        if aspect_ratio > MAX_ASPECT_RATIO:
            continue

        # If it passes both filters, it is counted as a pipe
        pipe_count += 1
        
        # Optional: Draw a green box around the detected pipe for visualization
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
    # Put the count text on the frame
    cv2.putText(frame, f"Pipes: {pipe_count}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
    return frame, pipe_count

def process_static_image():
    """
    Loads a static image from the defined path, processes it, and displays the result.
    """
    print(f"Starting object counter for image: {IMAGE_PATH}")
    
    # 1. Read the image from the specified path
    # Using cv2.IMREAD_COLOR to ensure the image is read in color
    frame = cv2.imread(IMAGE_PATH, cv2.IMREAD_COLOR)

    if frame is None:
        print(f"Error: Could not read image at path: {IMAGE_PATH}")
        print("Please ensure the file path is correct and the image file exists.")
        return

    # 2. Process the frame
    processed_frame, count = detect_and_count_pipes(frame)
    
    # 3. Display the result
    print(f"Detection Complete: Detected {count} pipes.")
    print("Displaying image with detected contours. Press any key to close the window...")
    
    window_name = 'Pipe Detection Result'
    cv2.imshow(window_name, processed_frame)
    
    # Wait for a key press indefinitely and then destroy the window
    cv2.waitKey(0) 
    cv2.destroyAllWindows()
    
    print("Image processing finished.")

# Execute the main function
if __name__ == "__main__":
    process_static_image()
