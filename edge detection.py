import cv2
import numpy as np
from datetime import datetime
import os

class TrapezoidDetector:
    def __init__(self, image_path=None):
        """
        Initialize the trapezoid/cone shape detector for image processing.
        
        Args:
            image_path: Path to the image file to process
        """
        self.image_path = image_path
        
        # Detection parameters
        self.blur_kernel = (5, 5)
        self.canny_low = 50
        self.canny_high = 150
        self.min_area = 500  # Minimum contour area to consider
        self.epsilon_factor = 0.04  # Approximation accuracy as fraction of perimeter
        
    def is_trapezoid(self, approx, contour):
        """
        Check if a contour approximation represents a trapezoid/cone shape.
        
        Args:
            approx: Approximated polygon
            contour: Original contour
            
        Returns:
            Boolean indicating if shape is a trapezoid
        """
        # Must have exactly 4 corners
        if len(approx) != 4:
            return False
        
        # Check minimum area
        area = cv2.contourArea(contour)
        if area < self.min_area:
            return False
        
        # Get the four points
        points = approx.reshape(4, 2)
        
        # Sort points by y-coordinate (top to bottom)
        points = points[np.argsort(points[:, 1])]
        
        # Get top two and bottom two points
        top_points = points[:2]
        bottom_points = points[2:]
        
        # Sort top and bottom points by x-coordinate (left to right)
        top_points = top_points[np.argsort(top_points[:, 0])]
        bottom_points = bottom_points[np.argsort(bottom_points[:, 0])]
        
        # Calculate widths
        top_width = np.linalg.norm(top_points[1] - top_points[0])
        bottom_width = np.linalg.norm(bottom_points[1] - bottom_points[0])
        
        # For a trapezoid/cone shape, one width should be significantly different from the other
        if top_width == 0 or bottom_width == 0:
            return False
        
        width_ratio = max(top_width, bottom_width) / min(top_width, bottom_width)
        
        # Check if it's a trapezoid (width ratio should be > 1.2 and < 5)
        if not (1.2 < width_ratio < 5.0):
            return False
        
        # Calculate the angles to ensure it's not too skewed
        # Get side lengths
        left_height = np.linalg.norm(bottom_points[0] - top_points[0])
        right_height = np.linalg.norm(bottom_points[1] - top_points[1])
        
        # Heights should be relatively similar (not too skewed)
        if left_height == 0 or right_height == 0:
            return False
        
        height_ratio = max(left_height, right_height) / min(left_height, right_height)
        
        if height_ratio > 2.0:  # Too skewed
            return False
        
        return True
    
    def detect_shapes(self, image):
        """
        Detect trapezoid/cone shapes in an image.
        
        Args:
            image: Input image
            
        Returns:
            Processed image with detected shapes drawn and shape information
        """
        output = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, self.blur_kernel, 0)
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        trapezoid_count = 0
        
        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            epsilon = self.epsilon_factor * perimeter
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            if self.is_trapezoid(approx, contour):
                trapezoid_count += 1
                
                # Draw the shape outline (cyan color)
                color = (255, 255, 0)  # Cyan
                cv2.drawContours(output, [approx], -1, color, 3)
                
                x, y, w, h = cv2.boundingRect(approx)
                label = "Trapezoid"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                label_y = max(y - 10, label_size[1] + 10)
                
                cv2.rectangle(output, 
                            (x, label_y - label_size[1] - 5),
                            (x + label_size[0] + 5, label_y + 5),
                            color, -1)
                
                cv2.putText(output, label, (x, label_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
                # Draw corner points
                for point in approx:
                    pt = tuple(point[0])
                    cv2.circle(output, pt, 5, color, -1)
        
        # Display count on image
        count_text = f"Trapezoids: {trapezoid_count}"
        cv2.putText(output, count_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        print("\nShape Detection Results:")
        print("-" * 30)
        print(f"Trapezoids: {trapezoid_count}")
        
        return output, trapezoid_count
    
    def process_image(self, image_path=None):
        """Process a single image file for trapezoid detection."""
        if image_path is None:
            image_path = self.image_path
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Unable to read image: {image_path}")
        
        print(f"Processing image: {image_path}")
        print(f"Image dimensions: {image.shape[1]}x{image.shape[0]}")
        
        processed_image, trapezoid_count = self.detect_shapes(image)
        
        output_path = f"detected_trapezoids_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(output_path, processed_image)
        print(f"Processed image saved as: {output_path}")
        
        cv2.imshow('Trapezoid Detection Results', processed_image)
        print("\nPress any key to close the image window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        return processed_image, trapezoid_count


class VideoTrapezoidDetector:
    def __init__(self, video_source=0, save_output=False):
        """
        Initialize the trapezoid detector for video.
        
        Args:
            video_source: 0 for webcam, or path to video file
            save_output: Boolean to save processed video
        """
        self.video_source = video_source
        self.save_output = save_output
        self.cap = None
        self.out = None
        
        # Detection parameters
        self.blur_kernel = (5, 5)
        self.canny_low = 50
        self.canny_high = 150
        self.min_area = 1000
        self.epsilon_factor = 0.04
        
    def initialize_video(self):
        """Initialize video capture and writer if needed."""
        self.cap = cv2.VideoCapture(self.video_source)
        
        if not self.cap.isOpened():
            raise ValueError(f"Unable to open video source: {self.video_source}")
        
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30
        
        print(f"Video initialized: {width}x{height} @ {fps} FPS")
        
        if self.save_output:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_file = f"trapezoid_detection_{timestamp}.avi"
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            self.out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
            print(f"Saving output to: {output_file}")
    
    def is_trapezoid(self, approx, contour):
        """Check if a contour approximation represents a trapezoid/cone shape."""
        if len(approx) != 4:
            return False
        
        area = cv2.contourArea(contour)
        if area < self.min_area:
            return False
        
        points = approx.reshape(4, 2)
        points = points[np.argsort(points[:, 1])]
        
        top_points = points[:2]
        bottom_points = points[2:]
        
        top_points = top_points[np.argsort(top_points[:, 0])]
        bottom_points = bottom_points[np.argsort(bottom_points[:, 0])]
        
        top_width = np.linalg.norm(top_points[1] - top_points[0])
        bottom_width = np.linalg.norm(bottom_points[1] - bottom_points[0])
        
        if top_width == 0 or bottom_width == 0:
            return False
        
        width_ratio = max(top_width, bottom_width) / min(top_width, bottom_width)
        
        if not (1.2 < width_ratio < 5.0):
            return False
        
        left_height = np.linalg.norm(bottom_points[0] - top_points[0])
        right_height = np.linalg.norm(bottom_points[1] - top_points[1])
        
        if left_height == 0 or right_height == 0:
            return False
        
        height_ratio = max(left_height, right_height) / min(left_height, right_height)
        
        if height_ratio > 2.0:
            return False
        
        return True
    
    def detect_shapes(self, frame):
        """Detect trapezoid/cone shapes in a frame."""
        output = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, self.blur_kernel, 0)
        edges = cv2.Canny(blurred, self.canny_low, self.canny_high)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        trapezoid_count = 0
        
        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            epsilon = self.epsilon_factor * perimeter
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            if self.is_trapezoid(approx, contour):
                trapezoid_count += 1
                
                color = (255, 255, 0)  # Cyan
                cv2.drawContours(output, [approx], -1, color, 3)
                
                x, y, w, h = cv2.boundingRect(approx)
                label = "Trapezoid"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                label_y = max(y - 10, label_size[1] + 10)
                
                cv2.rectangle(output, 
                            (x, label_y - label_size[1] - 5),
                            (x + label_size[0] + 5, label_y + 5),
                            color, -1)
                
                cv2.putText(output, label, (x, label_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                
                for point in approx:
                    pt = tuple(point[0])
                    cv2.circle(output, pt, 5, color, -1)
        
        count_text = f"Trapezoids: {trapezoid_count}"
        cv2.putText(output, count_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        return output, trapezoid_count
    
    def run(self):
        """Main loop for processing video frames."""
        try:
            self.initialize_video()
            
            print("\nTrapezoid Detection Started")
            print("Press 'q' to quit")
            print("Press 's' to save current frame")
            print("-" * 50)
            
            frame_count = 0
            
            while True:
                ret, frame = self.cap.read()
                
                if not ret:
                    print("End of video stream or unable to read frame")
                    break
                
                frame_count += 1
                
                processed_frame, trapezoid_count = self.detect_shapes(frame)
                
                if self.save_output and self.out is not None:
                    self.out.write(processed_frame)
                
                cv2.imshow('Trapezoid Detection', processed_frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\nExiting...")
                    break
                elif key == ord('s'):
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"frame_{timestamp}.jpg"
                    cv2.imwrite(filename, processed_frame)
                    print(f"Frame saved: {filename}")
        
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Release resources."""
        if self.cap is not None:
            self.cap.release()
        if self.out is not None:
            self.out.release()
        cv2.destroyAllWindows()
        print("\nResources released successfully")


def main():
    """Main function to run trapezoid detection."""
    print("=" * 60)
    print("Trapezoid/Cone Shape Detection System")
    print("=" * 60)
    print("\nChoose detection mode:")
    print("1. Image processing")
    print("2. Video file processing")
    print("3. Webcam processing")
    
    choice = input("\nEnter your choice (1, 2, or 3): ").strip()
    
    if choice == "1":
        IMAGE_PATH = r"D:\shape detection\basic-geometric-outline-flat-shapes-educational-geometry-vector-diagram-for-kids-vector-square-and-rectangle-ellipse-and-triangle-illustration-2BGGR3R.jpg"
        
        try:
            detector = TrapezoidDetector(image_path=IMAGE_PATH)
            processed_image, trapezoid_count = detector.process_image()
            
            print("\n" + "=" * 60)
            print(f"Trapezoid detection completed! Total: {trapezoid_count}")
            print("=" * 60)
            
        except FileNotFoundError as e:
            print(f"Error: {e}")
            print("Please check if the image file exists at the specified path.")
        except Exception as e:
            print(f"Error: {e}")
    
    elif choice == "2":
        VIDEO_PATH = r"D:\shape detection\VID20250928114659.mp4"
        
        try:
            save_output = input("Save output video? (y/n): ").strip().lower() == 'y'
            detector = VideoTrapezoidDetector(video_source=VIDEO_PATH, save_output=save_output)
            detector.run()
            
            print("\n" + "=" * 60)
            print("Video trapezoid detection completed!")
            print("=" * 60)
            
        except Exception as e:
            print(f"Error: {e}")
    
    elif choice == "3":
        try:
            save_output = input("Save output video? (y/n): ").strip().lower() == 'y'
            detector = VideoTrapezoidDetector(video_source=0, save_output=save_output)
            detector.run()
            
            print("\n" + "=" * 60)
            print("Webcam trapezoid detection completed!")
            print("=" * 60)
            
        except Exception as e:
            print(f"Error: {e}")
    
    else:
        print("Invalid choice. Please run the program again.")


if __name__ == "__main__":
    main()