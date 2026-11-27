# image_registration.py

import cv2
import numpy as np
import sys
import matplotlib.pyplot as plt

def convert_corners_to_keypoints(corners):
    """
    Converts corner points from goodFeaturesToTrack into cv2.KeyPoint objects.
    
    Args:
        corners (np.ndarray): Array of corner points from cv2.goodFeaturesToTrack.

    Returns:
        list: A list of cv2.KeyPoint objects.
    """
    if corners is None:
        return []
    keypoints = [cv2.KeyPoint(x=c[0][0], y=c[0][1], size=20) for c in corners]
    return keypoints


def check_corners_and_reorder(corners, pattern_size = (5, 5)):

    '''
        Other possible manual fixes
        If reversing the array doesn't work for all cases, more complex logic may be needed. 
        You can analyze the position of the first few corners to determine the correct top-left corner
         and then reshape and reorder the array accordingly.
    '''
     
    rows=pattern_size[0]
    cols = pattern_size[1]

    # Reshape the corners into a 2D grid
    corners = corners.reshape(rows, cols, 2)

    # Check if the top-left corner is correct
    #corners = np.fliplr(corners)
    
    # Example: If the first point is in the top-right
    if (corners[0, 0][0] > corners[-1, -1][0]) and (corners[0, 0][1] < corners[-1, -1][1]):
        # rotate counter clock wise 90 once
        print(1)
        corners = np.rot90(corners,k=-1)
        corners = corners.reshape(-1, 1, 2)
        #return corners
        

     # Reorder the corners if necessary
    # Example: If the first point is in the bottom-right, 
    if (corners[0, 0][0] > corners[-1, -1][0]) and (corners[0, 0][1] > corners[-1, -1][1]):
        # rotate counter clock wise 90 twice
        print(2)
        corners = np.rot90(corners,k=-2)

    # Example: If the first point is in the bottom-right   
    if (corners[0, 0][0] < corners[-1, -1][0]) and (corners[0, 0][1] > corners[-1, -1][1]):
        # rotate  clock wise 90
        print(3)
        corners = np.rot90(corners,k=1)
    # Reshape back to the original format for use with other OpenCV functions
    corners = corners.reshape(-1, 1, 2)
    

    return corners

def register_images(img_to_register, img_reference, points_to_transform):
    """
    Performs image registration by first mapping chess board corners from the image_to_register to chess board cornerns in the reference image
    and returns the transformation matrix
    and transformed points.

    Args:
        img_to_register : the image that will be warped and mapped, this image should contain 6x6 chessboard corners
        img_reference: the image on which the manual labeled points from img_to_register will be mapped,
                          this is is the live depth camera rgb image.
                          This image must also contain 6x6 chessboard corners, present in the scene
        points_to_transform : A NumPy array of shape (N, 2) containing
                                          (x, y) coordinates of points in the
                                          'img_to_register' coordinate system.
                             

    Returns:
        tuple: 
            
            - transformed_points (np.ndarray): The input points transformed to the
                                              'reference_image' coordinate system.
            A tuple containing:
            - M (np.ndarray): The 3x3 homography matrix or transformation matrix,
             used for transoformation from img_to_register coordinate sys to 
             img_reference coordinate sys.
            
            - the rest of the following are for visualization purposes
           - img_to_register_chess_corners,
           - img_reference_chess_corners, 
           - img_to_register_chess_ret,
           -  img_reference_chess_ret
    """
    
    img_to_register_gray = cv2.cvtColor(img_to_register, cv2.COLOR_BGR2GRAY)
    img_reference_gray= cv2.cvtColor(img_reference, cv2.COLOR_BGR2GRAY)
    

    #img_to_register = cv2.medianBlur(img_to_register, 5) # 5x5 kernel size (must be odd)
    #img_reference = cv2.medianBlur(img_reference, 5) # 5x5 kernel size (must be odd)

    # Denoising
    # Use non-local means denoising for effective noise removal while
    # preserving details.
    #img_to_register_gray = cv2.fastNlMeansDenoising(img_to_register_gray, None, 10, 7, 21)
    #img_reference_gray = cv2.fastNlMeansDenoising(img_reference_gray, None, 10, 7, 21)

   

    # 4. Intensity Normalization
    # Rescale pixel values to a standard range.
    """ img_to_register = cv2.normalize(img_to_register, None, alpha=0, beta=255, 
                                   norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    img_reference = cv2.normalize(img_reference, None, alpha=0, beta=255, 
                                      norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U) """
    

    # 5. Contrast Enhancement
    # Use Contrast Limited Adaptive Histogram Equalization (CLAHE) for robust
    # contrast enhancement that avoids over-amplifying noise.
    #clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    #img_to_register = clahe.apply(img_to_register)
    #img_reference = clahe.apply(img_reference)


    pattern_size = (5, 5) # Example for an 6x6 chessboard (5x5 inner corners)
     # Find the chessboard corners
    print("Finding the chessboard corners in both images")
    img_to_register_chess_ret, img_to_register_chess_corners = cv2.findChessboardCorners(img_to_register_gray, pattern_size, flags=cv2.CALIB_CB_FAST_CHECK)

    img_reference_chess_ret, img_reference_chess_corners = cv2.findChessboardCorners(img_reference_gray, pattern_size, flags=cv2.CALIB_CB_FAST_CHECK)
    print("found")


    if img_to_register_chess_ret and img_reference_chess_ret:
        

        # check and correct orientation and order of chess pattern
        img_to_register_chess_corners = check_corners_and_reorder(corners=img_to_register_chess_corners, pattern_size= pattern_size)
        img_reference_chess_corners = check_corners_and_reorder(corners=img_reference_chess_corners, pattern_size= pattern_size)

        # Refine corner locations for sub-pixel accuracy (optional but recommended)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
        img_to_register_chess_corners = cv2.cornerSubPix(img_to_register_gray, img_to_register_chess_corners, (11, 11), (-1, -1), criteria)

        img_reference_chess_corners = cv2.cornerSubPix(img_reference_gray, img_reference_chess_corners, (11, 11), (-1, -1), criteria)

        
        # Find the homography matrix
        # The homography maps points from image2 (source) to image1 (target)
        M, mask = cv2.findHomography(img_to_register_chess_corners,
                                  img_reference_chess_corners,
                                 cv2.RANSAC, 5.0)

        if M is None:
            print("Error: Could not compute homography.")
            return None
  
    
    # # --- 5. Image Warping (Registration) ---
    # print("\nWarping image...")
    # h, w = img_to_register_gray.shape
    # # Use the homography matrix to warp the 'image_to_register' to align with 'img_reference'.
    # # The size of the output image is set to be the same as the reference image.
    # registered_image = cv2.warpPerspective(img_to_register, M, (img_reference.shape[1], img_reference.shape[0]))

    # --- 6. Transform Custom Points ---
    #print("Transforming custom points...")
    # The input points are of shape (N, 2). We need to convert them to (N, 1, 2) for perspectiveTransform.
    points_to_transform_reshaped = np.float32(points_to_transform).reshape(-1, 1, 2)

    # Apply the perspective transformation to the points.
    transformed_points = cv2.perspectiveTransform(points_to_transform_reshaped, M)

    # Reshape the output back to (N, 2) for easier use.
    transformed_points = transformed_points.reshape(-1, 2)
    """ print("\nOriginal Points:")
    print(points_to_transform)
    print("\nTransformed Points:")
    print(transformed_points) """

    return transformed_points, M, img_to_register_chess_corners, img_reference_chess_corners, img_to_register_chess_ret, img_reference_chess_ret




def visualize_results(original_img, reference_img, registered_img,
                      original_points, transformed_points):
    """Helper function to visualize the registration results."""
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    reference_img = cv2.cvtColor(reference_img, cv2.COLOR_BGR2RGB)
    registered_img_rgb = cv2.cvtColor(registered_img, cv2.COLOR_BGR2RGB)
    #matches_img_rgb = cv2.cvtColor(matches_img, cv2.COLOR_BGR2RGB)

    # Draw original points on the original image
    for point in original_points:
        cv2.circle(original_img, tuple(point.astype(int)), 10, (255, 0, 0), -1) # Blue circles

    # Draw transformed points on the reference image
    for point in transformed_points:
        cv2.circle(reference_img, tuple(point.astype(int)), 10, (0, 255, 0), -1) # Green circles

    # Draw transformed points on the registered image
    for point in transformed_points:
        cv2.circle(registered_img_rgb, tuple(point.astype(int)), 10, (255, 255, 0), -1) # yellow circles


    # Create a combined image to draw lines on
    h1, w1 = original_img.shape[:2]
    h2, w2 = reference_img.shape[:2]
    combined_image = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    combined_image[:h1, :w1] = original_img[:,:,::-1]
    combined_image[:h2, w1:w1+w2] = reference_img[:,:,::-1]

    # Draw lines
    for i in range(len(original_points)):
        # Original keypoint in img1
        pt1_orig = tuple(map(int, np.float32(original_points[i])))
        # Transformed keypoint in img2's coordinate system (adjusted for combined image)
        pt2_transformed = tuple(map(int, np.float32(transformed_pts[i] + [w1, 0]))) # Add w1 to x-coordinate

        cv2.line(combined_image, pt1_orig, pt2_transformed, (0, 0, 255), 2) # red line
        
    combined_image = cv2.cvtColor(combined_image, cv2.COLOR_BGR2RGB)

    # --- Plotting ---
    # Create a figure with a 2x2 grid of subplots
    fig, axs = plt.subplots(2, 2)

    # Plot data on each subplot and add titles/labels
    axs[0, 0].imshow(original_img)
    axs[0, 0].set_title('Reference Image(with manually labeled points in img_labeled_kpts_to_register coord)')
    axs[0, 0].axis('off')

    axs[0, 1].imshow(reference_img)
    axs[0, 1].set_title('Live Depth Camera Image(with points transformend from img_labeled_kpts_to_register image)')
    axs[0, 1].axis('off')


    axs[1, 0].imshow(registered_img_rgb)
    axs[1, 0].set_title('Registered Image(img_labeled_kpts_to_regist) aligned to reference image shape (depth_cam_img_reference.shape)')
    axs[1, 0].axis('off')

    axs[1, 1].imshow(combined_image)
    axs[1, 1].set_title('Keypoint Matches from original_points to  transformed_points')
    axs[1, 1].axis('off')
    


    """ plt.figure(figsize=(20, 15))

    plt.subplot(2, 2, 1)
    plt.title("Image to Register (with original points)")
    plt.imshow(original_img)
    plt.axis('off')

    plt.subplot(2, 2, 2)
    plt.title("Reference Image (with transformed points)")
    plt.imshow(reference_img)
    plt.axis('off')

    plt.subplot(2, 2, 3)
    plt.title("Registered Image (aligned to reference)")
    plt.imshow(registered_img_rgb)
    plt.axis('off') """

    

    plt.tight_layout()
    plt.show()

def get_labeled_keypoints(image_path, label_path):

    img = cv2.imread(image_path)
    if img is None:
        print(f"Warning: Could not read image {image_path}")
        return
    org_img_h, org_img_w, _ = img.shape


    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Warning: Label file not found for {image_path}")
        return 
    
    for line in lines:
        parts = list(map(float, line.strip().split()))
        class_id = int(parts[0])

        # Original bbox and keypoints
        original_bbox_normalized = np.array(parts[1:5])
        original_keypoints_normalized = np.array(parts[5:]).reshape(-1, 3)

        org_bbx_x = original_bbox_normalized[0] * org_img_w 
        org_bbx_y = original_bbox_normalized[1] * org_img_h
        org_bbx_w = original_bbox_normalized[2] * org_img_w
        org_bbx_h = original_bbox_normalized[3] * org_img_h

        org_bbox_center = (org_bbx_x + org_bbx_w // 2, org_bbx_y + org_bbx_h // 2)


        # Convert original normalized keypoints to pixel coordinates
        org_keypoints = original_keypoints_normalized.copy()
        org_keypoints[:, 0] *= org_img_w # x    
        org_keypoints[:, 1] *= org_img_h # y


    xy_kepoints = np.delete(org_keypoints, 2, axis=1)
    return xy_kepoints


    

if __name__ == '__main__':
    # --- Configuration ---
    # Define the paths to your images
    #image_labeled_kpts_path = 'labeled_keypoints/ref-chess-2.jpg'
    #label_path = 'labeled_keypoints/ref-chess-2.txt'

    #image_labeled_kpts_path = 'labeled_keypoints/frame36.jpg'
    #label_path = 'labeled_keypoints/frame36.txt'

   
    #depth_cam_image_rgb_path = 'Newfolder/frame41.png'



    image_labeled_kpts_path = 'labeled_keypoints/ref-chess-1.jpg'
    label_path = 'labeled_keypoints/ref-chess-1.txt'

    #image_labeled_kpts_path = 'labeled_keypoints/frame9.jpg'
    #label_path = 'labeled_keypoints/frame9.txt'

   
    depth_cam_image_rgb_path = r"C:\Users\DELL LATITUDE\Downloads\final2\final\Newfolder\frame8.png"
    

    

    # Define some points in the coordinate system of 'image_to_register.jpg'.
    # These are the points we want to map to the reference image.
    # For example, let's mark the corners of an object.
    # Replace these with actual coordinates from your image.
    """ POINTS_TO_TRANSFORM = np.array([
        [250, 250],
        [600, 250],
        [600, 600],
        [250, 600]
    ]) 
    """
    POINTS_TO_TRANSFORM= get_labeled_keypoints(image_labeled_kpts_path , label_path)

    
    print("Reading images...")
    # Load the images in grayscale, as SIFT works on intensity values.
    #img_to_register = cv2.imread(image_to_register_path, cv2.IMREAD_GRAYSCALE)
    #img_reference = cv2.imread(reference_image_path, cv2.IMREAD_GRAYSCALE)

    img_labeled_kpts_to_register = cv2.imread(image_labeled_kpts_path)
    
    depth_cam_img_reference = cv2.imread(depth_cam_image_rgb_path)
    

    if img_labeled_kpts_to_register is None or depth_cam_img_reference is None:
        print("Error: Could not read one or both images. Check the file paths.")
        sys.exit(1)
    


    # --- Execution --- transformed_points, M, corners1, corners2
    transformed_pts, homography_matrix, chessboard_corners_img_labeled_kpts, chessboard_corners_depth_cam_img_reference, chessboard_corners_img_labeled_kpts_ret,chessboard_corners_depth_cam_img_reference_ret = register_images(
        img_labeled_kpts_to_register,
        depth_cam_img_reference,
        POINTS_TO_TRANSFORM
    )


    # visualization of chessboard corners detected
    # high light chess board detection in both input images
    pattern_size=(5,5)
    cv2.drawChessboardCorners(img_labeled_kpts_to_register,
                              pattern_size,
                              chessboard_corners_img_labeled_kpts, 
                              chessboard_corners_img_labeled_kpts_ret)
    cv2.drawChessboardCorners(depth_cam_img_reference,
                              pattern_size,
                              chessboard_corners_depth_cam_img_reference,
                              chessboard_corners_depth_cam_img_reference_ret )
    
    
    # --- 5. Image Warping (Registration) ---
    print("\nWarping image...")
    
    # Use the homography matrix to warp the 'image_to_register' to align with 'img_reference'.
    # The size of the output image is set to be the same as the reference image.
    registered_image = cv2.warpPerspective(img_labeled_kpts_to_register,
                                            homography_matrix,
                                             (depth_cam_img_reference.shape[1], depth_cam_img_reference.shape[0]))



    if homography_matrix is not None:
        visualize_results(
            img_labeled_kpts_to_register,
            depth_cam_img_reference,
            registered_image,
            POINTS_TO_TRANSFORM,
            transformed_pts
            
        )

