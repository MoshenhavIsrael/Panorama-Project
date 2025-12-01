import numpy as np
from defFunctions import calculate_matches, RANSAC, stitch_images, dlt

# Make sure you use the right path
image1 = 'Wall1.jpeg'
image2 = 'Wall2.jpeg'

# Calculate good matches between the images and obtain keypoints
matches, keypoints1, keypoints2 = calculate_matches(image1, image2)

# Extract coordinates of the keypoints
coordinates1 = np.float32([keypoints1[match.queryIdx].pt for match in matches])
coordinates2 = np.float32([keypoints2[match.trainIdx].pt for match in matches])

# RANSAC to find the best homography
# define the requested probability of success for RANSAC
w=0.25 # we went on the worst case
p=0.99 # we want 99% of success
N=int(np.log(1-p)/np.log(1-w**4))+1 # the number of iterations needed for get our probability of success
homography, inliers = RANSAC(coordinates1, coordinates2, threshold=1,max_iterations=N)
print(inliers)

# Stitch the images together
stitch_images(image1, image2, homography)
