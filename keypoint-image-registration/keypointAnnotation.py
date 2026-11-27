import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

class KeypointAnnotator:
    """
    Keypoint annotation tool for large images using Matplotlib.
    Left-click to add a point.
    Press 's' to save the keypoints.
    Press 'q' to quit.
    """
    def __init__(self, image_path,annotations_file):
        self.image_path = image_path
        self.annotations_file = annotations_file
        self.keypoints = []
        
        # Open image using Pillow to handle large files efficiently
        self.image = Image.open(image_path)
        self.image_arr = np.array(self.image)
        
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        self.ax.imshow(self.image_arr)
        self.ax.set_title("Annotate Keypoints: Left-click, 's' to save, 'q' to quit")

        # Create a line object to hold the keypoints
        self.line, = self.ax.plot([], [], 'ro', markersize=5)

        # Set the window title using fig.canvas.manager
        # This is the correct method for recent Matplotlib versions.
        self.fig.canvas.manager.set_window_title('Keypoint Annotator')
        
        # Connect the event handlers
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        
        print("Use mouse to pan and zoom. Left-click to add keypoints.")
        
    def on_click(self, event):
        """Handle mouse clicks."""
        if event.button == 1 and event.inaxes:  # Left mouse button and inside axes
            x, y = int(round(event.xdata)), int(round(event.ydata))
            self.keypoints.append((x, y))
            print(f"Keypoint annotated at: ({x}, {y})")
            self.update_plot()
            
    def update_plot(self):
        """Update the plot with new keypoints."""
        xs, ys = zip(*self.keypoints) if self.keypoints else ([], [])
        self.line.set_xdata(xs)
        self.line.set_ydata(ys)
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        """Handle key presses."""
        if event.key == 's':
            self.save_keypoints()
            plt.close(self.fig)
        elif event.key == 'q':
            print("Quitting without saving.")
            plt.close(self.fig)
            
    def save_keypoints(self):
        """Save keypoints to a text file."""
        if self.keypoints:
            np.savetxt(self.annotations_file, self.keypoints, fmt='%d', delimiter=',', header='x,y', comments='')
            print("Keypoints saved to annotations.txt")
        else:
            print("No keypoints to save.")
            
    def run(self):
        """Run the application."""
        plt.show()
def display_keypoints_annotations(image_path, annotations_path):
    """
    Loads an image and its corresponding keypoint annotations from a text file,
    then displays the keypoints on the image using Matplotlib.
    """
    # Load the image
    try:
        image = Image.open(image_path)
    except FileNotFoundError:
        print(f"Error: Image file not found at {image_path}")
        return
        
    # Load the annotations from the text file
    try:
        keypoints = np.loadtxt(annotations_path, delimiter=',', skiprows=1)
        if keypoints.ndim == 1:
            # Handle the case of a single keypoint (loadtxt returns a 1D array)
            keypoints = keypoints.reshape(1, -1)
    except FileNotFoundError:
        print(f"Error: Annotations file not found at {annotations_path}")
        return
    except Exception as e:
        print(f"Error loading annotations: {e}")
        return

    # Create a Matplotlib figure and axes
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Display the image
    ax.imshow(image)
    
    # Check if any keypoints were loaded
    if keypoints.size > 0:
        # Separate the x and y coordinates
        xs = keypoints[:, 0]
        ys = keypoints[:, 1]
        
        # Plot the keypoints on the image
        ax.plot(xs, ys, 'ro', markersize=5, label='Keypoints')
        ax.legend()
    else:
        print("No keypoints found in the annotations file.")
        
    ax.set_title("Image with Loaded Keypoints")
    plt.show()
    return keypoints

if __name__ == '__main__':
    # Replace with the path to your large image file
    image_file = 'labeled_keypoints/frame47.png'
    annotations_file = "labeled_keypoints/frame47_annotations.txt"
    annotator = KeypointAnnotator(image_file,annotations_file)
    annotator.run()

    annotations_file = "labeled_keypoints/frame9_annotations.txt"
    
    keypoints=display_keypoints_annotations(image_file, annotations_file)
