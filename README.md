
# GPU-Accelerated Image Processing Using CUDA

## 1. Introduction
This project demonstrates GPU-accelerated image processing
using NVIDIA CUDA and compares CPU and GPU performance.

## 2. Objectives
- Implement grayscale conversion.
- Apply Gaussian blur.
- Perform Sobel edge detection.
- Compare CPU and GPU execution times.
- Understand CUDA kernels and parallel processing.

## 3. Technologies Used
- C++
- NVIDIA CUDA
- Google Colab
- NVIDIA Tesla T4 GPU
- Python
- NumPy
- Matplotlib

## 4. Image Processing Operations

### Grayscale Conversion
Converts RGB images into grayscale using weighted
red, green and blue pixel values.

### Gaussian Blur
Applies a 3x3 Gaussian filter to smooth the image.

### Sobel Edge Detection
Uses horizontal and vertical Sobel operators
to identify image edges.

## 5. Performance Evaluation

GPU: NVIDIA Tesla T4
Image Resolution: 2048 x 2048

| Metric | Execution Time |
| CPU Average | 217.6056 ms |
| GPU Average | 155.0382 ms |
| Speedup | 1.40x |
| Improvement | 28.75% |

The GPU implementation achieved approximately 1.4x
speedup in the measured experiment.

## 6. Project Files
- main.cu - CUDA implementation
- cpu.cpp - CPU implementation
- input.png - Input image
- results/ - Processed images and benchmark reports

## 7. Execution

Compile CUDA:
nvcc main.cu -o image_processing

Run CUDA:
./image_processing

Compile CPU:
g++ -O2 cpu.cpp -o cpu_program

Run CPU:
./cpu_program

## 8. Conclusion
This project demonstrates the application of CUDA
parallel processing in image processing.

The experiment showed improved execution time
using GPU processing for the tested image size.
