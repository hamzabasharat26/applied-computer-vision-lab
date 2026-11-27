# image_registration.py

import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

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
    keypoints = [cv2.KeyPoint(x=c[0][0], y=c[0][1], size=32) for c in corners]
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

def register_images(image_to_register_path, reference_image_path, points_to_transform):
    """
    Performs image registration using SIFT keypoints and returns the transformation matrix
    and transformed points.

    Args:
        image_to_register_path (str): Path to the image that will be warped.
        reference_image_path (str): Path to the template/reference image.
        points_to_transform (np.ndarray): A NumPy array of shape (N, 2) containing
                                          (x, y) coordinates of points in the
                                          'image_to_register' coordinate system.

    Returns:
        tuple: A tuple containing:
            - M (np.ndarray): The 3x3 homography matrix.
            - registered_image (np.ndarray): The warped 'image_to_register'.
            - transformed_points (np.ndarray): The input points transformed to the
                                              'reference_image' coordinate system.
            - img_matches (np.ndarray): An image showing the keypoint matches.
    """
    print("Reading images...")
    # Load the images in grayscale, as SIFT works on intensity values.
    img_to_register = cv2.imread(image_to_register_path, cv2.IMREAD_GRAYSCALE)
    img_reference = cv2.imread(reference_image_path, cv2.IMREAD_GRAYSCALE)

    if img_to_register is None or img_reference is None:
        print("Error: Could not read one or both images. Check the file paths.")
        return None, None, None, None
    

    #img_to_register = cv2.medianBlur(img_to_register, 5) # 5x5 kernel size (must be odd)
    #img_reference = cv2.medianBlur(img_reference, 5) # 5x5 kernel size (must be odd)

     # Denoising
    # Use non-local means denoising for effective noise removal while
    # preserving details.
    #img_to_register = cv2.fastNlMeansDenoising(img_to_register, None, 10, 7, 21)
    #img_reference = cv2.fastNlMeansDenoising(img_reference, None, 10, 7, 21)
    #img_to_register = cv2.fastNlMeansDenoising(img_to_register, None, 10, 5, 11)
    #img_reference = cv2.fastNlMeansDenoising(img_reference, None, 10, 5, 11)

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


    # --- Keypoint Detection and Descriptor Extraction ---
    print("Detecting features points and Extractiong desrriptors...")
    
    sift = cv2.SIFT_create()

    #corners1 = cv2.goodFeaturesToTrack(img_to_register, maxCorners=200, qualityLevel=0.001, minDistance=10, corners=None, mask=None,\
    #    blockSize=5, gradientSize=3, useHarrisDetector=False, k=0.04)
    
    #kp1 = convert_corners_to_keypoints(corners1)
    kp1=[]
    print(f"Found {len(kp1)} keypoints goodfeaturestotrack in the image to register.")
    # append also the handlabeled a keypoints 
    for c in points_to_transform: kp1.append(cv2.KeyPoint(x=c[0], y=c[1], size=32)) 

    

    print(f"{len(kp1)} keypoints after adding manual labeled points in the image to register.")


    corners2 = cv2.goodFeaturesToTrack(img_reference, maxCorners=2000, qualityLevel=0.01, minDistance=20, corners=None, mask=None,\
        blockSize=5, gradientSize=3, useHarrisDetector=False, k=0.04)
    
    kp2 = convert_corners_to_keypoints(corners2)

    #kp2 = sift.detect(img_reference, None)

    

    """ orb = cv2.ORB_create(10000)
    kpts2 = orb.detect(img_reference, None)

    kp2=kpts2 """
    
   

    #kp2=kp1
    """ harris = cv2.cornerHarris(img_reference, blockSize=2, ksize=3, k=0.04)
    harris = cv2.dilate(harris, None)

    #print("max point",harris.max())
    # Threshold to get corner points
    threshold = 0.01 * harris.max()
    kp3= np.argwhere(harris > threshold)
    #print("no keypoints",len(kp1))
    kp3 = [cv2.KeyPoint(float(pt[1]), float(pt[0]), 1) for pt in kp3] 

    kp2 = np.append(kp2,kp3,axis=0) """
    """ img2= img_reference.copy()
    img2= cv2.drawKeypoints(img_reference,kpts2,0,(255,0,0),flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)
    plt.figure(figsize=(20, 15))

    plt.title("Keypoints-> img_reference")
    plt.imshow(img2)#[:,:,::-1])
    plt.axis('off')
    plt.tight_layout()
    plt.show() """


    img2= img_reference.copy()
    img2= cv2.drawKeypoints(img_reference,kp2,0,(255,0,0),flags=cv2.DrawMatchesFlags_DRAW_RICH_KEYPOINTS)
    plt.figure(figsize=(20, 15))

    plt.title("Keypoints-> img_reference")
    plt.imshow(img2)#[:,:,::-1])
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    
    
    #mser = cv2.MSER_create()
    
    #kp2, _ = mser.detectAndCompute(img_reference, None)

    kp1, des1= sift.compute(img_to_register, kp1)
    kp2, des2= sift.compute(img_reference, kp2)

    #descriptor = cv2.xfeatures2d.BEBLID_create(0.75)
    #descriptor = cv2.ORB_create()
    #kp1, des1 = descriptor.compute(img_to_register, kp1)
    #kp2, des2 = descriptor.compute(img_reference, kp2)

    

    
    des1= des1.astype(np.float32)
    des2= des2.astype(np.float32)

    
    print(f"Found {len(kp2)} keypoints goodfeaturestotrack in the reference image.")

    # --- 2. Keypoint Matching ---
    print("Matching keypoints...")
    # Create a BFMatcher (Brute-Force Matcher) object.
    # cv2.NORM_L2 is used because it is the standard for SIFT/SURF.
    #bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    # Find the k best matches for each descriptor. We use k=2 to apply the ratio test.
    #matches = bf.knnMatch(des1, des2, k=2)

    #bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    matches = bf.match(des1, des2)
    #matches = sorted(matches, key=lambda x: x.distance)

    #bf = cv2.DescriptorMatcher_create(cv2.DescriptorMatcher_BRUTEFORCE_HAMMING)
    #matches = bf.knnMatch(des1, des2, 2)

    good_matches = []
    #for m,n in matches:
    for m in matches:
        #print(m.distance)
        #if m.distance < 0.85:
        #if m.distance < 0.95 * n.distance:
            good_matches.append(m)
   
    
    #Match Descriptors using a FLANN-based Matcher ---
    # FLANN is faster than brute-force for large datasets of features.
    """ index_params = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)
    
    


    
    print(f"Found {len(matches)}  matches.")

    # --- 3. Filter Matches using Lowe's Ratio Test ---
    print("Filtering matches using the ratio test...")
    good_matches = []
    for m, n in matches:
        # If the distance to the closest match is significantly smaller than
        # the distance to the second-closest match, then it's a good match.
        #if m.distance < 0.75 * n.distance:
        if m.distance < 0.75 * n.distance:
        #if m.distance < 0.98 * n.distance:
            good_matches.append(m) """

    print(f"Found {len(good_matches)} good matches.") 

   
    # Draw the matches for visualization
    """ img_matches = cv2.drawMatches(
        cv2.imread(image_to_register_path), kp1,
        cv2.imread(reference_image_path), kp2,
        good_matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    """
    """ pattern_size = (5, 5) # Example for an 6x6 chessboard (5x5 inner corners)
     # Find the chessboard corners
    print("Finding the chessboard corners in both images")
    img_to_register_chess_ret, img_to_register_chess_corners = cv2.findChessboardCorners(img_to_register, pattern_size, flags=cv2.CALIB_CB_FAST_CHECK)

    img_reference_chess_ret, img_reference_chess_corners = cv2.findChessboardCorners(img_reference, pattern_size, flags=cv2.CALIB_CB_FAST_CHECK)
    print("found")


    if img_to_register_chess_ret and img_reference_chess_ret:
        

        # check and correct orientation and order of chess pattern
        img_to_register_chess_corners = check_corners_and_reorder(corners=img_to_register_chess_corners, pattern_size= pattern_size)
        img_reference_chess_corners = check_corners_and_reorder(corners=img_reference_chess_corners, pattern_size= pattern_size)

        # Refine corner locations for sub-pixel accuracy (optional but recommended)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
        img_to_register_chess_corners = cv2.cornerSubPix(img_to_register, img_to_register_chess_corners, (11, 11), (-1, -1), criteria)

        img_reference_chess_corners = cv2.cornerSubPix(img_reference, img_reference_chess_corners, (11, 11), (-1, -1), criteria) """


    # --- 4. Homography Estimation ---
    # We need at least 4 good matches to find the homography.
    MIN_MATCH_COUNT = 5
    if len(good_matches) > MIN_MATCH_COUNT:
        # Extract the coordinates of the good matches from both images
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # append known chess board corners
        #for c in img_to_register_chess_corners: src_pts=np.append(src_pts,[c], axis=0) 
        #for c in img_reference_chess_corners: dst_pts=np.append(dst_pts,[c], axis=0) 

        # Find the homography matrix 'M' using RANSAC.
        # RANSAC is a robust method that can handle outliers (bad matches).
        #M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 45.0)
        print("\nHomography or Transformation Matrix found:")
        print(M)
        
        # Filter inliers
        inliers_src = src_pts[mask.ravel() == 1]
        inliers_dst = dst_pts[mask.ravel() == 1]

        # Recalculate homography using only inliers
        #M, _ = cv2.findHomography(inliers_src, inliers_dst, 0)
        #print("\nRefined using only inliers Transformation Matrix found:")
        #print(M)

        # Draw the matches for visualization
        matches_mask = mask.ravel().tolist()
        good_matches_filtered = [match for i, match in enumerate(good_matches) if matches_mask[i] == 1]
        print('Matches after RANSAC Filtering (inliers only)')
        print(len(good_matches_filtered))
        img_matches = cv2.drawMatches(
            cv2.imread(image_to_register_path), kp1,
            cv2.imread(reference_image_path), kp2,
            good_matches_filtered, None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,matchesThickness=10
        )

    else:
        print(f"Not enough good matches found - {len(good_matches)}/{MIN_MATCH_COUNT}")
        
        return None, None, None, img_matches
    
    #img_matches_ransac = cv2.drawMatches(img1_color, kp1, img2_color, kp2, good_matches_filtered, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,matchesThickness=10)

    # --- 5. Image Warping (Registration) ---
    print("\nWarping image...")
    h, w = img_to_register.shape
    # Use the homography matrix to warp the 'image_to_register' to align with 'img_reference'.
    # The size of the output image is set to be the same as the reference image.
    registered_image = cv2.warpPerspective(cv2.imread(image_to_register_path), M, (img_reference.shape[1], img_reference.shape[0]))

    # --- 6. Transform Custom Points ---
    print("Transforming custom points...")
    # The input points are of shape (N, 2). We need to convert them to (N, 1, 2) for perspectiveTransform.
    points_to_transform_reshaped = np.float32(points_to_transform).reshape(-1, 1, 2)

    # Apply the perspective transformation to the points.
    transformed_points = cv2.perspectiveTransform(points_to_transform_reshaped, M)

    # Reshape the output back to (N, 2) for easier use.
    transformed_points = transformed_points.reshape(-1, 2)
    print("\nOriginal Points:")
    print(points_to_transform)
    print("\nTransformed Points:")
    print(transformed_points)

    return M, registered_image, transformed_points, img_matches


def visualize_results(original_img_path, reference_img_path, registered_img,
                      original_points, transformed_points, matches_img):
    """Helper function to visualize the registration results."""
    original_img = cv2.cvtColor(cv2.imread(original_img_path), cv2.COLOR_BGR2RGB)
    reference_img = cv2.cvtColor(cv2.imread(reference_img_path), cv2.COLOR_BGR2RGB)
    registered_img_rgb = cv2.cvtColor(registered_img, cv2.COLOR_BGR2RGB)
    matches_img_rgb = cv2.cvtColor(matches_img, cv2.COLOR_BGR2RGB)

    # Draw original points on the original image
    for point in original_points:
        cv2.circle(original_img, tuple(point.astype(int)), 10, (255, 0, 0), -1) # Blue circles

    # Draw transformed points on the reference image
    for point in transformed_points:
        cv2.circle(reference_img, tuple(point.astype(int)), 10, (0, 255, 0), -1) # Green circles

    # Draw transformed points on the registered image
    for point in transformed_points:
        cv2.circle(registered_img_rgb, tuple(point.astype(int)), 10, (0, 255, 0), -1) # Green circles

    # --- Plotting ---
    plt.figure(figsize=(20, 15))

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
    plt.axis('off')

    plt.subplot(2, 2, 4)
    plt.title("Keypoint Matches")
    plt.imshow(matches_img_rgb)
    plt.axis('off')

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
    # --- Configuration ---
    # Define the paths to your images
    #IMAGE_TO_REGISTER_PATH = 'labeled_keypoints/ref-chess-1.jpg'
    IMAGE_TO_REGISTER_PATH = 'labeled_keypoints/frame47.png'

    

    #label_path ='labeled_keypoints/ref-chess-1.txt'
    #label_path ='labeled_keypoints/frame9.txt'
    annotations_file = "labeled_keypoints/frame47_annotations.txt"



    #REFERENCE_IMAGE_PATH = 'Newfolder/frame12.png'
    REFERENCE_IMAGE_PATH = 'Newfolder/frame35.png'
    #REFERENCE_IMAGE_PATH = 'Newfolder/frame123.png'
    
    #IMAGE_TO_REGISTER_PATH = 'labeled_keypoints/frame36.jpg'
    #annotations_file = "labeled_keypoints/frame36_annotations.txt"
    #REFERENCE_IMAGE_PATH = 'Newfolder/frame47.png'

    # Define some points in the coordinate system of 'image_to_register.jpg'.
    # These are the points we want to map to the reference image.
    # For example, let's mark the corners of an object.
    # Replace these with actual coordinates from your image.
    """ POINTS_TO_TRANSFORM = np.array([
        [250, 250],
        [600, 250],
        [600, 600],
        [250, 600]
    ]) """

    #POINTS_TO_TRANSFORM= get_labeled_keypoints(IMAGE_TO_REGISTER_PATH, label_path)

    
    
    POINTS_TO_TRANSFORM=display_keypoints_annotations(IMAGE_TO_REGISTER_PATH, annotations_file)

    


    # --- Execution ---
    homography_matrix, registered_img, transformed_pts, matches_visualization = register_images(
        IMAGE_TO_REGISTER_PATH,
        REFERENCE_IMAGE_PATH,
        POINTS_TO_TRANSFORM
    )

    

    if homography_matrix is not None:
        visualize_results(
            IMAGE_TO_REGISTER_PATH,
            REFERENCE_IMAGE_PATH,
            registered_img,
            POINTS_TO_TRANSFORM,
            transformed_pts[0:19,:],
            matches_visualization
        )

