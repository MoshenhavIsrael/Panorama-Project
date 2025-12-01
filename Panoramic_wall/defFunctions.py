import cv2
import numpy as np
import matplotlib.pyplot as plt


def calculate_matches(image1, image2):
    # Load the images
    img1 = cv2.imread(image1, cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(image2, cv2.IMREAD_GRAYSCALE)

    # Initialize the SIFT detector
    sift = cv2.SIFT_create()

    # Detect keypoints and compute descriptors for both images
    keypoints1, descriptors1 = sift.detectAndCompute(img1, None)
    keypoints2, descriptors2 = sift.detectAndCompute(img2, None)

    # Initialize the FLANN matcher
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict()
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    # Perform matching
    matches = flann.knnMatch(descriptors1, descriptors2, k=2)

    # Apply Lowe's ratio test to filter good matches
    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    return good_matches, keypoints1, keypoints2


def dlt(matrix1, matrix2):
    NUM_OF_PAIRS=np.shape(matrix1)[1]
    A=np.matrix(np.zeros([2*NUM_OF_PAIRS,9]))
    for match in range(NUM_OF_PAIRS):
        # we write the matrix Ai define 2 linear eqns gives by the homography relation we learned: "p' X Hp=0"
        zero3=np.array([0,0,0])
        pnt1=np.ravel(matrix1[:,match])
        x2,y2,z2=(np.ravel(matrix2[:,match]))
        # A_i=np.vstack((np.hstack([pnt1, zero3, -x2*pnt1]),np.hstack([zero3, pnt1, -y2*pnt1])))
        A_i=np.vstack((np.hstack([zero3, -pnt1, y2*pnt1]),np.hstack([pnt1, zero3, -x2*pnt1])))
        # coticate new eqns with other to one linear system
        A[match*2,:]=A_i[0,:]
        A[match * 2+1, :] = A_i[1, :]
    # solve system by SVD procedure to find the homography matrix
    # The system we solve is A*h=0. h is the homography as 9x1 vector.
    U, S, Vh = np.linalg.svd(A)
    h = Vh[-1, :]
    print(np.linalg.norm(h))
    # Check eigenvalues aren't zero
    Th=1e-4
    if (S[-2]<Th):
        return(np.eye(3))
    H=np.reshape(h,[3, 3])

    return H
# return homography 3X3 matrix, which transform matrix2 to the space of matrix1


def RANSAC(coordinates1, coordinates2, threshold, max_iterations=1000):

    # initial vars
    score_arr = []
    homography = np.eye(3)
    inliers = 0
    # we want represent points in matrix object, each point will be stored in column
    NUM_OF_MATCHES = len(coordinates1)
    X1_vec=np.zeros(NUM_OF_MATCHES)
    Y1_vec=np.zeros(NUM_OF_MATCHES)
    X2_vec=np.zeros(NUM_OF_MATCHES)
    Y2_vec=np.zeros(NUM_OF_MATCHES)
    for i in range(NUM_OF_MATCHES):
         X1_vec[i]=(coordinates1[i][0])
         Y1_vec[i]=(coordinates1[i][1])
         X2_vec[i]=(coordinates2[i][0])
         Y2_vec[i]=(coordinates2[i][1])
    # define z=1 for projective plane
    coordinates1 = np.matrix(np.vstack((X1_vec,Y1_vec,np.ones(NUM_OF_MATCHES))))
    coordinates2 = np.matrix(np.vstack((X2_vec,Y2_vec,np.ones(NUM_OF_MATCHES))))

    # do the RANSAC procedure for N iterations
    for itr in range(max_iterations):
        # take the points from 4 random indexes
        random_indices=np.random.randint(0,NUM_OF_MATCHES-1,size=4)
        matrix1=coordinates1[:,random_indices]
        matrix2=coordinates2[:,random_indices]
        # find the homography fit to chosen points
        H=dlt(matrix1, matrix2)
        # transform all points in coordinates2 to their representation in coordinates1's place
        transformed_points_2=np.dot(H, coordinates1)
        transformed_points_2= transformed_points_2 / transformed_points_2[2,]

        # calculate score for this iteration. We choose to define score = inlires.
        itr_inliers=sum(np.linalg.norm(transformed_points_2 - coordinates2, axis=0) < threshold)
        # build better model if number of inlieres is very big
        if(itr_inliers>700):
            itr_inliers_index = np.linalg.norm(transformed_points_2 - coordinates2, axis=0) < threshold
            H_1=dlt(coordinates1[:,itr_inliers_index],coordinates2[:,itr_inliers_index])
            transformed_points_2 = np.dot(H_1, coordinates1)
            transformed_points_2 = transformed_points_2 / transformed_points_2[2,]
            itr_inliers_1 = sum(np.linalg.norm(transformed_points_2 - coordinates2, axis=0) < threshold)
            if itr_inliers_1>itr_inliers:
                itr_inliers=itr_inliers_1
                H=H_1
        # update homography and inlires if this iteration better than former iterations
        if itr_inliers>inliers:
            inliers=itr_inliers
            homography=H
        # save all the itr_inlieres
        score_arr.append(itr_inliers)
    # For comparing the success model with other optional models we show distribution of iterations scores
    score_arr=np.array(score_arr)
    # np.histogram(score_arr)
    plt.hist(score_arr, bins='auto')  # arguments are passed to np.histogram
    plt.title("Histogram of iterations scores")
    plt.show()

    return homography, inliers
# return homography matrix 3X3, inliers (the best homography and number of its inliners)

def stitch_images(image1, image2, homography):
    # Get images height and width , turn them to 1X2 vectors
    h1, w1 = cv2.imread(image1).shape[:2]
    h2, w2 = cv2.imread(image2).shape[:2]
    corners1 = np.array([[0, 0], [0, h1], [w1, h1], [w1, 0]], dtype=np.float32).reshape(-1, 1, 2)
    corners2 = np.array([[0, 0], [0, h2], [w2, h2], [w2, 0]], dtype=np.float32).reshape(-1, 1, 2)
    # Translate the homography to take under account the field of view of the second image
    corners2_transformed = cv2.perspectiveTransform(corners2, np.linalg.inv(homography).astype(np.float32))
    all_corners = np.concatenate((corners1, corners2_transformed), axis=0)
    x, y, w, h = cv2.boundingRect(all_corners)

    # Adjust the homography matrix to map from img2 to img1
    H_adjusted = np.linalg.inv(homography)

    # Warp the images
    img1_warped = cv2.warpPerspective(cv2.imread(image1), np.eye(3), (w, h))
    img2_warped = cv2.warpPerspective(cv2.imread(image2), H_adjusted, (w, h))

    # Combine the warped images into a single output image
    output = cv2.addWeighted(img1_warped, 0.5, img2_warped, 0.5, 0)
    plt.imshow(img1_warped)
    plt.figure()
    plt.imshow(img2_warped)

    # Create a mask for the overlapping region
    mask1 = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask1, [np.int32(corners1)], (255))
    mask2 = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask2, [np.int32(corners2_transformed)], (255))
    overlap_mask = cv2.bitwise_and(mask1, mask2)
    not_overlap_img2_mask = cv2.bitwise_and(cv2.bitwise_not(overlap_mask), mask2)

    # Blend only the overlapping region

    blended = cv2.addWeighted(img1_warped, 0.5, img2_warped, 0.5, 0)

    # Copy img1_warped and img2_warped to blended using the overlap_mask
    blended = cv2.bitwise_and(blended, blended, mask=overlap_mask)
    blended += cv2.bitwise_and(img1_warped, img1_warped, mask=cv2.bitwise_not(overlap_mask))
    blended += cv2.bitwise_and(img2_warped, img2_warped, mask=not_overlap_img2_mask)

    plt.figure()
    plt.imshow(blended, cmap='gray')
    cv2.imwrite('panoramic_image.jpg', blended)
