# Desunet
README for Wind Field Reconstruction Model Test Code
1. Project Introduction
This project code is designed to test the performance of three deep learning models (DenseUnet, UNet, ResUnet) in real-time wind field reconstruction tasks, verifying and reproducing the experimental results in the study Research on Real-Time Reconstruction Model of Wind Field Based on DenseUnet (hereafter referred to as "the article").

Traditional wind field reconstruction methods rely on physical modeling and iterative optimization, suffering from low efficiency and difficulty in handling large-scale data. The article proposes the DenseUnet model, which integrates dense connectivity (DenseBlock) and U-Net architecture. It improves reconstruction accuracy and efficiency through feature reuse and gradient optimization, and compares it with UNet and ResUnet. This code focuses on testing these three models, calculating key evaluation metrics (RMSE, MSE, R², Conditional Entropy Error (CondE)), and visualizing reconstruction results to verify the models' superiority in wind field (U-component, V-component) reconstruction.
2. Environment Dependencies
The following Python libraries (recommended versions) need to be installed:
    Python 3.7+
    PyTorch 1.8.0+ (CUDA-supported for accelerated model inference)
    NumPy 1.19.0+
    Matplotlib 3.3.0+ (for wind field visualization)
    scikit-learn 0.24.0+ (for calculating R² coefficient)
    tqdm 4.50.0+ (for displaying task progress)
    scipy 1.6.0+ (for interpolation and data processing)
3. File Description
test_DenseUNet_lr_RMSE.py	：Tests the wind field reconstruction performance of the DenseUnet model
Implements the DenseUnet architecture (DenseBlock + U-Net) proposed in the article, uses learnable convolutional downsampling (replacing pooling), calculates evaluation metrics, and visualizes U/V component reconstruction results

test_UNet_RMSE.py：Tests the wind field reconstruction performance of the traditional UNet model (as a baseline)
mplements the traditional U-Net encoder-decoder structure mentioned in the article, uses max-pooling downsampling, and serves as a comparison for DenseUnet's accuracy and efficiency

test_ResUNet_lr_RMSE.py：	Tests the wind field reconstruction performance of the ResUnet model (as a baseline)
Implements the ResUnet architecture (residual connection + U-Net) mentioned in the article, alleviates gradient vanishing, and serves as a comparison for DenseUnet's feature reuse capability

4. Data Preparation
Data Source：
The experimental data is from the Global Forecast System (GFS) dataset of the U.S. National Oceanic and Atmospheric Administration (NOAA), covering the China region (longitude 73°-136°, latitude 4°-54°) with a resolution of 0.25°. It includes 10-meter surface wind speed U-component (UGRD) and V-component (VGRD) data released at 6:00 daily from 2020 to 2023.
Data Processing：
  Format Conversion: Convert the original GRIB2 format data to JSON format using the grib2json tool for easy reading;
  Data Splitting: Split the data into training, validation, and test sets at a ratio of 6:2:2 (the code uses random seed 42 to ensure reproducible splitting);
  Preprocessing: Normalize the data to the range [-1, 1] via the NormalizeTransform class to avoid the impact of numerical distribution differences on model training; crop the model output (256×256) back to the original data size (201×253) using the crop_to_target function.
Path Configuration：
Modify the following paths in each test script to point to the actual data storage location:
  Ori_file_dir: Path to the original wind field data (JSON format);
  OriLine_u_dir/OriLine_v_dir: Paths to the original streamline U/V component data;
  reconstructed_u_dir/reconstructed_v_dir: Paths to the reconstructed U/V component data;
  model_path: Path to the pre-trained model weight file (.pth).
5. Usage Steps
Install Dependencies：
pip install torch numpy matplotlib scikit-learn tqdm scipy
Prepare Data：Process the GFS data according to the "Data Preparation" section, ensure that the data file names in each folder match, and place data_loader1.py in the same directory as the test scripts.
Modify Paths：Open the target test script (e.g., test_DenseUNet_lr_RMSE.py) and modify paths such as Ori_file_dir and model_path to local actual paths.
Run Tests:python test_DenseUNet_lr_RMSE.py
View Results:
The script records the average MSE, RMSE, R², and conditional entropy (CondE) of the test set in the console and the specified log file (e.g., DenseUnet_kfold_test.log);
Visualization Results: During operation, reconstruction result plots of U and V components are automatically displayed (based on the plot_flow_fields function), allowing intuitive comparison of model reconstruction accuracy.
6. Result Explanation
Evaluation Metrics
RMSE/MSE: The RMSE of DenseUnet is 34.1% lower than that of ResUnet, indicating smaller reconstruction errors;
R²: The R² of DenseUnet is close to 1, demonstrating stronger ability to model the nonlinear relationships of wind fields;
CondE: The CondE of DenseUnet is 92.1% lower than that of traditional methods, indicating better prediction stability.
Visualization Results
The wind field plots generated by the plot_flow_fields function (with latitude and longitude labels consistent with Figures 2.2 and 2.3 in the article) show:
UNet exhibits blurriness in areas with drastic numerical changes (e.g., vortices);
ResUnet improves detail retention but still has slight errors in low-frequency areas;
The reconstruction results of DenseUnet are highly consistent with the original wind field, especially with optimal accuracy in areas with complex structures.
