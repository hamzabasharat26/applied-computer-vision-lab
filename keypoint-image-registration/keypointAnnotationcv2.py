import cv2
import matplotlib.pyplot as plt

# Global list to store keypoints
keypoints = []

def click_event(event, x, y, flags, param):
    """
    Callback function for mouse events.
    Appends clicked coordinates to the global keypoints list.
    """
    if event == cv2.EVENT_LBUTTONDOWN:
        keypoints.append((x, y))
        print(f"Keypoint added: ({x}, {y})")
        # Draw a circle at the clicked point
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow('Image Annotation', img)

def annotate_image(image_path):
    """
    Loads an image, allows user to annotate keypoints, and saves them.
    """
    global img, keypoints
    keypoints = [] # Reset keypoints for each new image

    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return

    cv2.imshow('Image Annotation', img)
    cv2.setMouseCallback('Image Annotation', click_event)

    print("Click on the image to add keypoints. Press 'q' to finish annotation.")

    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cv2.destroyAllWindows()
    return keypoints

if __name__ == "__main__":
    image_file = 'labeled_keypoints/frame9.jpg' # Replace with your image file path
    # Create a dummy image for demonstration if 'your_image.jpg' doesn't exist
    try:
        with open(image_file, 'rb') as f: pass
    except FileNotFoundError:
        dummy_image = (255 * (255 - 0.5 * (255 - 0.5 * (255 - 0.5 * 255)))).astype('uint8')
        plt.imsave(image_file, dummy_image, cmap='gray')


    annotated_keypoints = annotate_image(image_file)

    if annotated_keypoints:
        print("\nAnnotated Keypoints:")
        for kp in annotated_keypoints:
            print(kp)

        # You can save these keypoints to a file, e.g., a CSV or JSON
        # import json
        # with open('keypoints.json', 'w') as f:
        #     json.dump(annotated_keypoints, f)
        # print("Keypoints saved to keypoints.json")