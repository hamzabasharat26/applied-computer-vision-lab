########################################################################
#
# Copyright (c) 2022, STEREOLABS.
#
# All rights reserved.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
########################################################################

"""
    This sample demonstrates how to capture a live 3D point cloud   
    with the ZED SDK and display the result in an OpenGL window.    
    Modified to include real-time measurement of 19 points.
"""

import sys
import ogl_viewer.viewer as gl
import pyzed.sl as sl
import argparse
import cv2
import numpy as np

def parse_args(init, opt):
    if len(opt.input_svo_file)>0 and opt.input_svo_file.endswith((".svo", ".svo2")):
        init.set_from_svo_file(opt.input_svo_file)
        print("[Sample] Using SVO File input: {0}".format(opt.input_svo_file))
    elif len(opt.ip_address)>0 :
        ip_str = opt.ip_address
        if ip_str.replace(':','').replace('.','').isdigit() and len(ip_str.split('.'))==4 and len(ip_str.split(':'))==2:
            init.set_from_stream(ip_str.split(':')[0],int(ip_str.split(':')[1]))
            print("[Sample] Using Stream input, IP : ",ip_str)
        elif ip_str.replace(':','').replace('.','').isdigit() and len(ip_str.split('.'))==4:
            init.set_from_stream(ip_str)
            print("[Sample] Using Stream input, IP : ",ip_str)
        else :
            print("Unvalid IP format. Using live stream")
    if ("HD2K" in opt.resolution):
        init.camera_resolution = sl.RESOLUTION.HD2K
        print("[Sample] Using Camera in resolution HD2K")
    elif ("HD1200" in opt.resolution):
        init.camera_resolution = sl.RESOLUTION.HD1200
        print("[Sample] Using Camera in resolution HD1200")
    elif ("HD1080" in opt.resolution):
        init.camera_resolution = sl.RESOLUTION.HD1080
        print("[Sample] Using Camera in resolution HD1080")
    elif ("HD720" in opt.resolution):
        init.camera_resolution = sl.RESOLUTION.HD720
        print("[Sample] Using Camera in resolution HD720")
    elif ("SVGA" in opt.resolution):
        init.camera_resolution = sl.RESOLUTION.SVGA
        print("[Sample] Using Camera in resolution SVGA")
    elif ("VGA" in opt.resolution):
        init.camera_resolution = sl.RESOLUTION.VGA
        print("[Sample] Using Camera in resolution VGA")
    elif len(opt.resolution)>0: 
        print("[Sample] No valid resolution entered. Using default")
    else : 
        print("[Sample] Using default resolution")

def display_rgb_image(image_mat, measurements, window_name="RGB Image"):
    """Display RGB image with measurement points using OpenCV"""
    # Convert sl.Mat to numpy array
    image_data = image_mat.get_data()
    # Convert from RGBA to BGR for OpenCV
    image_bgr = cv2.cvtColor(image_data, cv2.COLOR_RGBA2BGR)
    
    # Draw measurement points on the image
    for i, (u, v, x, y, z) in enumerate(measurements):
        if not np.isnan(x) and not np.isnan(y) and not np.isnan(z):
            # Draw circle at the point
            cv2.circle(image_bgr, (int(u), int(v)), 5, (0, 255, 0), -1)
            # Add point number
            cv2.putText(image_bgr, str(i+1), (int(u)+10, int(v)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Resize for better display if needed
    height, width = image_bgr.shape[:2]
    if width > 1280:
        scale = 1280 / width
        new_width = int(width * scale)
        new_height = int(height * scale)
        image_bgr = cv2.resize(image_bgr, (new_width, new_height))
    
    # Convert to RGB for display
    rgb_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    cv2.imshow(window_name, rgb_image)
    return cv2.waitKey(1)

def measure_points(point_cloud, res, num_points=19):
    """Measure 3D coordinates of specific points in the point cloud"""
    measurements = []
    height, width = res.height, res.width
    
    # Define 19 points distributed across the image
    # You can adjust these coordinates based on your needs
    points_u = np.linspace(0.1, 0.9, 4)  # 4 columns
    points_v = np.linspace(0.1, 0.9, 5)  # 5 rows
    
    # Create grid of points (will give us 20 points, we'll use 19)
    u_coords, v_coords = np.meshgrid(points_u, points_v)
    u_coords = u_coords.flatten()
    v_coords = v_coords.flatten()
    
    # Remove the center point to get 19 points
    center_idx = len(u_coords) // 2
    u_coords = np.delete(u_coords, center_idx)
    v_coords = np.delete(v_coords, center_idx)
    
    # Get point cloud data - fixed this line
    point_cloud_data = point_cloud.get_data()
    
    for i in range(min(num_points, len(u_coords))):
        u = int(u_coords[i] * width)
        v = int(v_coords[i] * height)
        
        # Ensure coordinates are within bounds
        u = max(0, min(u, width-1))
        v = max(0, min(v, height-1))
        
        # Get 3D coordinates
        point3d = point_cloud_data[v, u]
        x, y, z = point3d[0], point3d[1], point3d[2]
        
        # Check if the point is valid (not NaN or infinity)
        if np.isfinite(x) and np.isfinite(y) and np.isfinite(z):
            measurements.append((u, v, x, y, z))
            print(f"Point {i+1}: UV({u}, {v}) -> XYZ({x:.3f}, {y:.3f}, {z:.3f}) m")
        else:
            measurements.append((u, v, np.nan, np.nan, np.nan))
            print(f"Point {i+1}: UV({u}, {v}) -> Invalid measurement")
    
    return measurements

def main(opt):
    print("Running Depth Sensing sample ... Press 'Esc' to quit\nPress 's' to save the point cloud")

    init = sl.InitParameters(depth_mode=sl.DEPTH_MODE.NEURAL,
                                 coordinate_units=sl.UNIT.METER,
                                 coordinate_system=sl.COORDINATE_SYSTEM.RIGHT_HANDED_Y_UP)
    parse_args(init, opt)
    zed = sl.Camera()
    status = zed.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        print(repr(status))
        exit()

    res = sl.Resolution()
    res.width = 1920
    res.height = 1200

    # Create OpenGL viewer for point cloud
    viewer = gl.GLViewer()
    viewer.init(1, sys.argv, res)

    # Create matrices for point cloud and RGB image
    point_cloud_mat = sl.Mat(res.width, res.height, sl.MAT_TYPE.F32_C4, sl.MEM.CPU)
    rgb_image = sl.Mat(res.width, res.height, sl.MAT_TYPE.U8_C4, sl.MEM.CPU)

    # Create OpenCV window for RGB image
    cv2.namedWindow("RGB Image", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("RGB Image", res.width, res.height)

    print("Press 'Esc' to exit, 's' to save point cloud")
    
    # Measurement frequency counter
    measure_counter = 0
    measure_interval = 10  # Measure points every 10 frames
    measurements = []

    while viewer.is_available():
        if zed.grab() == sl.ERROR_CODE.SUCCESS:
            # Retrieve point cloud
            zed.retrieve_measure(point_cloud_mat, sl.MEASURE.XYZRGBA, sl.MEM.CPU, res)
            viewer.updateData(point_cloud_mat)
            
            # Retrieve aligned RGB image
            zed.retrieve_image(rgb_image, sl.VIEW.LEFT, sl.MEM.CPU, res)
            
            # Measure points at regular intervals
            if measure_counter % measure_interval == 0:
                print("\n--- Measuring 19 points ---")
                measurements = measure_points(point_cloud_mat, res, num_points=19)
                print("---------------------------\n")
            
            # Display RGB image with measurement points
            key = display_rgb_image(rgb_image, measurements)
            
            # Handle key presses
            if key == 27:  # ESC key
                break
            elif key == ord('s') or viewer.save_data:
                point_cloud_to_save = sl.Mat()
                zed.retrieve_measure(point_cloud_to_save, sl.MEASURE.XYZRGBA, sl.MEM.CPU)
                err = point_cloud_to_save.write('Pointcloud.ply')
                if err == sl.ERROR_CODE.SUCCESS:
                    print("Point cloud saved as Pointcloud.ply")
                else:
                    print("Failed to save point cloud")
                viewer.save_data = False
            
            # Increment counter
            measure_counter += 1
    
    # Cleanup
    cv2.destroyAllWindows()
    viewer.exit()
    zed.close()

if _name_ == "_main_":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_svo_file', type=str, help='Path to an .svo file, if you want to replay it', default='')
    parser.add_argument('--ip_address', type=str, help='IP Address, in format a.b.c.d:port or a.b.c.d, if you have a streaming setup', default='')
    parser.add_argument('--resolution', type=str, help='Resolution, can be either HD2K, HD1200, HD1080, HD720, SVGA or VGA', default='')
    opt = parser.parse_args()
    if len(opt.input_svo_file) > 0 and len(opt.ip_address) > 0:
        print("Specify only input_svo_file or ip_address, or none to use wired camera, not both. Exit program")
        exit()
    main(opt)