import cv2
import depthai as dai

pipeline = dai.Pipeline()
camRgb = pipeline.create(dai.node.ColorCamera)
xout = pipeline.create(dai.node.XLinkOut)
xout.setStreamName("video")

camRgb.setBoardSocket(dai.CameraBoardSocket.RGB)
camRgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
camRgb.video.link(xout.input)

with dai.Device(pipeline) as device:
    queue = device.getOutputQueue(name="video", maxSize=4, blocking=False)

    while True:
        frame = queue.get().getCvFrame()
        cv2.imshow("RGB Camera", frame)
        if cv2.waitKey(1) == 27:
            break

cv2.destroyAllWindows()
