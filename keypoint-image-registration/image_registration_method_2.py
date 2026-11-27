# image_registration.py

import cv2
import numpy as np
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
    keypoints = [cv2.KeyPoint(x=c[0][0], y=c[0][1], size=32) for c in corners]
    return keypoints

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
    img_to_register = cv2.fastNlMeansDenoising(img_to_register, None, 10, 7, 21)
    img_reference = cv2.fastNlMeansDenoising(img_reference, None, 10, 7, 21)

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

    corners1 = cv2.goodFeaturesToTrack(img_to_register, maxCorners=200, qualityLevel=0.008, minDistance=10, corners=None, mask=None,\
        blockSize=5, gradientSize=3, useHarrisDetector=False, k=0.04)
    
    kp1 = convert_corners_to_keypoints(corners1)
    
    print(f"Found {len(kp1)} keypoints goodfeaturestotrack in the image to register.")
    # append also the handlabeled a keypoints 
    for c in points_to_transform: kp1.append(cv2.KeyPoint(x=c[0], y=c[1], size=32)) 

    kp1, des1= sift.compute(img_to_register, kp1)

    print(f"{len(kp1)} keypoints after adding manual labeled points in the image to register.")


    corners2 = cv2.goodFeaturesToTrack(img_reference, maxCorners=2000, qualityLevel=0.01, minDistance=20, corners=None, mask=None,\
        blockSize=5, gradientSize=3, useHarrisDetector=False, k=0.04)
    
    kp2 = convert_corners_to_keypoints(corners2)
    
    
    kp2, des2= sift.compute(img_reference, kp2)



    
    print(f"Found {len(kp2)} keypoints goodfeaturestotrack in the reference image.")

    # --- 2. Keypoint Matching ---
    print("Matching keypoints...")
    # Create a BFMatcher (Brute-Force Matcher) object.
    # cv2.NORM_L2 is used because it is the standard for SIFT/SURF.
    #bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    # Find the k best matches for each descriptor. We use k=2 to apply the ratio test.
    #matches = bf.knnMatch(des1, des2, k=2)

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)
    good_matches = []
    for m in matches:
        #print(m.distance)
        #if m.distance < 0.85:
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
    img_matches = cv2.drawMatches(
        cv2.imread(image_to_register_path), kp1,
        cv2.imread(reference_image_path), kp2,
        good_matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    # --- 4. Homography Estimation ---
    # We need at least 4 good matches to find the homography.
    MIN_MATCH_COUNT = 6
    if len(good_matches) > MIN_MATCH_COUNT:
        # Extract the coordinates of the good matches from both images
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # Find the homography matrix 'M' using RANSAC.
        # RANSAC is a robust method that can handle outliers (bad matches).
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        print("\nHomography or Transformation Matrix found:")
        print(M)
        
        # Filter inliers
        inliers_src = src_pts[mask.ravel() == 1]
        inliers_dst = dst_pts[mask.ravel() == 1]

        # Recalculate homography using only inliers
        M, _ = cv2.findHomography(inliers_src, inliers_dst, 0)
        print("\nRefined using only inliers Transformation Matrix found:")
        print(M)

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


    

if __name__ == '__main__':
    # --- Configuration ---
    # Define the paths to your images
    IMAGE_TO_REGISTER_PATH = 'labeled_keypoints/ref-chess-1.jpg'

    

    label_path ='labeled_keypoints/ref-chess-1.txt'



    REFERENCE_IMAGE_PATH = 'Newfolder/frame15.png'
    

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

    POINTS_TO_TRANSFORM= get_labeled_keypoints(IMAGE_TO_REGISTER_PATH, label_path)

    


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
            transformed_pts,
            matches_visualization
        )

