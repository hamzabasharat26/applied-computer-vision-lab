import cv2
import depthai as dai
import numpy as np
from collections import deque

# Configuration
NUM_SAMPLES = 10  # Number of points to average for higher accuracy

class DepthAIMeasurement:
    def __init__(self):
        self.clicked_points = []
        self.measured_points = []  # Stores averaged 3D points
        self.depth_data = None
        self.point_history = deque(maxlen=NUM_SAMPLES)
        self.setup_pipeline()
        
    def setup_pipeline(self):
        print("Setting up OAK-D Pro W pipeline...")
        self.pipeline = dai.Pipeline()
        
        # Color camera
        self.cam_rgb = self.pipeline.create(dai.node.ColorCamera)
        self.cam_rgb.setBoardSocket(dai.CameraBoardSocket.CAM_A)
        self.cam_rgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        self.cam_rgb.setPreviewSize(640, 400)
        self.cam_rgb.setInterleaved(False)
        
        # Mono cameras for depth
        self.mono_left = self.pipeline.create(dai.node.MonoCamera)
        self.mono_right = self.pipeline.create(dai.node.MonoCamera)
        self.mono_left.setBoardSocket(dai.CameraBoardSocket.CAM_B)
        self.mono_right.setBoardSocket(dai.CameraBoardSocket.CAM_C)
        self.mono_left.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        self.mono_right.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        
        # Stereo depth with highest accuracy settings
        self.stereo = self.pipeline.create(dai.node.StereoDepth)
        self.stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_ACCURACY)
        self.stereo.initialConfig.setMedianFilter(dai.MedianFilter.KERNEL_7x7)
        self.stereo.setLeftRightCheck(True)
        self.stereo.setSubpixel(True)
        self.stereo.setExtendedDisparity(False)
        self.stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
        
        # Spatial location calculator for precise 3D coordinates
        self.spatial_calc = self.pipeline.create(dai.node.SpatialLocationCalculator)
        
        # Outputs
        self.xout_rgb = self.pipeline.create(dai.node.XLinkOut)
        self.xout_rgb.setStreamName("rgb")
        
        self.xout_depth = self.pipeline.create(dai.node.XLinkOut)
        self.xout_depth.setStreamName("depth")
        
        self.xout_spatial = self.pipeline.create(dai.node.XLinkOut)
        self.xout_spatial.setStreamName("spatial")
        
        # Config input for spatial calculator
        self.xin_spatial_config = self.pipeline.create(dai.node.XLinkIn)
        self.xin_spatial_config.setStreamName("spatialConfig")
        
        # Linking
        self.cam_rgb.preview.link(self.xout_rgb.input)
        self.mono_left.out.link(self.stereo.left)
        self.mono_right.out.link(self.stereo.right)
        self.stereo.depth.link(self.xout_depth.input)
        self.stereo.depth.link(self.spatial_calc.inputDepth)
        
        self.spatial_calc.out.link(self.xout_spatial.input)
        self.xin_spatial_config.out.link(self.spatial_calc.inputConfig)

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.clicked_points) < 2:
                self.clicked_points.append((x, y))
                print(f"Point {len(self.clicked_points)} selected at ({x}, {y})")
                
                # Configure spatial calculation for this point
                config = dai.SpatialLocationCalculatorConfigData()
                config.depthThresholds.lowerThreshold = 100
                config.depthThresholds.upperThreshold = 10000
                
                # Create a small ROI around the clicked point
                topLeft = dai.Point2f(x-2, y-2)
                bottomRight = dai.Point2f(x+2, y+2)
                config.roi = dai.Rect(topLeft, bottomRight)
                
                # Send configuration
                cfg = dai.SpatialLocationCalculatorConfig()
                cfg.addROI(config)
                self.spatial_config_queue.send(cfg)
                
            else:
                print("Maximum 2 points reached. Press 'c' to clear.")

    def process_spatial_data(self, spatial_data):
        """Process spatial data to get 3D coordinates"""
        for depth_data in spatial_data:
            x_m = depth_data.spatialCoordinates.x
            y_m = depth_data.spatialCoordinates.y
            z_m = depth_data.spatialCoordinates.z
            
            # Convert to millimeters
            point_mm = (x_m * 1000, y_m * 1000, z_m * 1000)
            self.point_history.append(point_mm)
            
            if len(self.point_history) >= NUM_SAMPLES:
                avg_point = np.mean(list(self.point_history), axis=0)
                if len(self.measured_points) < len(self.clicked_points):
                    self.measured_points.append(avg_point)
                    print(f"3D Point: X={avg_point[0]:.1f}mm, Y={avg_point[1]:.1f}mm, Z={avg_point[2]:.1f}mm")

    def calculate_distance(self, point1, point2):
        """Calculate Euclidean distance between two 3D points"""
        return np.linalg.norm(np.array(point1) - np.array(point2))

    def run(self):
        print("Connecting to OAK-D Pro W...")
        with dai.Device(self.pipeline) as device:
            print("Device connected. Starting measurement...")
            
            # Queues
            q_rgb = device.getOutputQueue("rgb", 4, False)
            q_depth = device.getOutputQueue("depth", 4, False)
            q_spatial = device.getOutputQueue("spatial", 4, False)
            self.spatial_config_queue = device.getInputQueue("spatialConfig")
            
            cv2.namedWindow("RGB View")
            cv2.setMouseCallback("RGB View", self.mouse_callback)
            
            print("Controls:")
            print("- Click two points to measure distance")
            print("- Press 'c' to clear points")
            print("- Press 'q' to quit")
            print("- Press 'z' to zoom around clicked points")
            
            zoom_factor = 1.0
            zoom_center = (320, 200)
            
            while True:
                # Get frames
                in_rgb = q_rgb.tryGet()
                in_depth = q_depth.tryGet()
                in_spatial = q_spatial.tryGet()
                
                frame = None
                depth_vis = None
                
                if in_rgb is not None:
                    frame = in_rgb.getCvFrame()
                    
                    # Apply zoom
                    if zoom_factor != 1.0:
                        h, w = frame.shape[:2]
                        center_x, center_y = zoom_center
                        size = int(min(h, w) / zoom_factor)
                        x1 = max(0, center_x - size//2)
                        y1 = max(0, center_y - size//2)
                        x2 = min(w, center_x + size//2)
                        y2 = min(h, center_y + size//2)
                        
                        if x2 > x1 and y2 > y1:
                            zoomed = frame[y1:y2, x1:x2]
                            frame = cv2.resize(zoomed, (w, h))
                
                if in_depth is not None:
                    self.depth_data = in_depth.getFrame()
                    depth_vis = cv2.normalize(self.depth_data, None, 0, 255, cv2.NORM_MINMAX)
                    depth_vis = cv2.applyColorMap(depth_vis.astype(np.uint8), cv2.COLORMAP_JET)
                
                if in_spatial is not None:
                    spatial_data = in_spatial.get().getSpatialLocations()
                    self.process_spatial_data(spatial_data)
                
                # Draw UI elements
                if frame is not None:
                    # Draw crosshair for precision
                    h, w = frame.shape[:2]
                    cv2.line(frame, (w//2, 0), (w//2, h), (0, 255, 0), 1)
                    cv2.line(frame, (0, h//2), (w, h//2), (0, 255, 0), 1)
                    
                    # Draw clicked points
                    for i, (x, y) in enumerate(self.clicked_points):
                        color = (0, 255, 0) if i == 0 else (0, 0, 255)
                        cv2.circle(frame, (x, y), 8, color, 2)
                        cv2.circle(frame, (x, y), 2, (255, 255, 255), -1)
                        cv2.putText(frame, f"P{i+1}", (x+10, y-5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    # Draw measurement line and result
                    if len(self.measured_points) >= 2:
                        pt1, pt2 = self.clicked_points[0], self.clicked_points[1]
                        cv2.line(frame, pt1, pt2, (0, 255, 255), 2)
                        
                        distance_mm = self.calculate_distance(self.measured_points[0], self.measured_points[1])
                        mid_x = (pt1[0] + pt2[0]) // 2
                        mid_y = (pt1[1] + pt2[1]) // 2
                        
                        cv2.putText(frame, f"{distance_mm:.1f} mm", 
                                   (mid_x, mid_y - 15), cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.7, (0, 255, 255), 2)
                        cv2.putText(frame, f"{distance_mm/10:.2f} cm", 
                                   (mid_x, mid_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.7, (0, 255, 255), 2)
                    
                    cv2.imshow("RGB View", frame)
                
                if depth_vis is not None:
                    cv2.imshow("Depth Map", depth_vis)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    self.clicked_points.clear()
                    self.measured_points.clear()
                    self.point_history.clear()
                    print("Points cleared.")
                elif key == ord('z') and self.clicked_points:
                    zoom_factor = 2.0 if zoom_factor == 1.0 else 1.0
                    zoom_center = self.clicked_points[-1]
                    print(f"Zoom {'enabled' if zoom_factor > 1 else 'disabled'}")
                elif key == ord('+'):
                    zoom_factor = min(4.0, zoom_factor * 1.2)
                    print(f"Zoom: {zoom_factor:.1f}x")
                elif key == ord('-'):
                    zoom_factor = max(1.0, zoom_factor / 1.2)
                    print(f"Zoom: {zoom_factor:.1f}x")
            
            cv2.destroyAllWindows()

if __name__ == "__main__":
    try:
        measurement_system = DepthAIMeasurement()
        measurement_system.run()
    except Exception as e:
        print(f"Error: {e}")