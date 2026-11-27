import cv2
import depthai as dai
import numpy as np

# Create pipeline
pipeline = dai.Pipeline()

# Define a depth camera node
depth = pipeline.create(dai.node.StereoDepth)
monoLeft = pipeline.create(dai.node.MonoCamera)
monoRight = pipeline.create(dai.node.MonoCamera)

# Set camera resolution
monoLeft.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
monoRight.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)

# Linking cameras to depth
monoLeft.setBoardSocket(dai.CameraBoardSocket.LEFT)
monoRight.setBoardSocket(dai.CameraBoardSocket.RIGHT)
depth.setLeftRightCheck(True)
depth.setSubpixel(True)

monoLeft.out.link(depth.left)
monoRight.out.link(depth.right)

# Create XLink output
xoutDepth = pipeline.create(dai.node.XLinkOut)
xoutDepth.setStreamName("depth")
depth.depth.link(xoutDepth.input)

# Start pipeline
with dai.Device(pipeline) as device:
    depthQueue = device.getOutputQueue(name="depth", maxSize=4, blocking=False)

    while True:
        depthFrame = depthQueue.get().getFrame()
        depthFrame = (depthFrame * (255 / depthFrame.max())).astype(np.uint8)  # Normalize

        # Show Depth Map
        cv2.imshow("Depth Map", depthFrame)

        # Capture depth map on key press
        key = cv2.waitKey(1)
        if key == ord('c'):  # Press 'c' to capture
            cv2.imwrite("depth_map.png", depthFrame)
            print("Depth map saved as 'depth_map.png'")

        if key == 27:  # Press 'Esc' to exit
            break

cv2.destroyAllWindows()
