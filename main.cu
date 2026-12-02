
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <cmath>
using namespace std;

#define CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        cerr << "CUDA Error: " << cudaGetErrorString(err) << endl; \
        return 1; \
    } \
} while(0)

__global__ void grayscale(unsigned char* input, unsigned char* output, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int r = input[3*i];
        int g = input[3*i+1];
        int b = input[3*i+2];
        output[i] = (unsigned char)(0.299f*r + 0.587f*g + 0.114f*b);
    }
}

__global__ void gaussian(unsigned char* input, unsigned char* output,
                         int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int kernel[3][3] = {
        {1,2,1},
        {2,4,2},
        {1,2,1}
    };

    int sum = 0;
    for (int dy=-1; dy<=1; dy++) {
        for (int dx=-1; dx<=1; dx++) {
            int px = min(max(x+dx,0),width-1);
            int py = min(max(y+dy,0),height-1);
            sum += input[py*width+px] * kernel[dy+1][dx+1];
        }
    }
    output[y*width+x] = (unsigned char)(sum/16);
}

__global__ void sobel(unsigned char* input, unsigned char* output,
                      int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int gx[3][3] = {
        {-1,0,1},
        {-2,0,2},
        {-1,0,1}
    };

    int gy[3][3] = {
        {-1,-2,-1},
        {0,0,0},
        {1,2,1}
    };

    int sx=0, sy=0;

    for (int dy=-1; dy<=1; dy++) {
        for (int dx=-1; dx<=1; dx++) {
            int px = min(max(x+dx,0),width-1);
            int py = min(max(y+dy,0),height-1);
            int pixel = input[py*width+px];
            sx += pixel * gx[dy+1][dx+1];
            sy += pixel * gy[dy+1][dx+1];
        }
    }

    output[y*width+x] =
        (unsigned char)min(255.0f, sqrtf((float)(sx*sx+sy*sy)));
}

int main() {
    ifstream file("input.ppm", ios::binary);
    if (!file) {
        cerr << "Cannot open input.ppm" << endl;
        return 1;
    }

    string magic;
    int width, height, maxValue;
    file >> magic >> width >> height >> maxValue;
    file.get();

    if (magic != "P6" || maxValue != 255) {
        cerr << "Unsupported image format" << endl;
        return 1;
    }

    int n = width * height;
    vector<unsigned char> rgb(3*n);
    file.read((char*)rgb.data(), 3*n);
    file.close();

    vector<unsigned char> gray(n), blur(n), edges(n);

    auto cpuStart = chrono::high_resolution_clock::now();

    for (int i=0; i<n; i++) {
        gray[i] = (unsigned char)(
            0.299f*rgb[3*i] +
            0.587f*rgb[3*i+1] +
            0.114f*rgb[3*i+2]);
    }

    auto cpuEnd = chrono::high_resolution_clock::now();

    unsigned char *d_rgb, *d_gray, *d_blur, *d_edges;

    auto gpuStart = chrono::high_resolution_clock::now();

    CHECK(cudaMalloc(&d_rgb, 3*n));
    CHECK(cudaMalloc(&d_gray, n));
    CHECK(cudaMalloc(&d_blur, n));
    CHECK(cudaMalloc(&d_edges, n));

    CHECK(cudaMemcpy(d_rgb, rgb.data(), 3*n, cudaMemcpyHostToDevice));

    dim3 block(16,16);
    dim3 grid((width+15)/16, (height+15)/16);

    grayscale<<<(n+255)/256,256>>>(d_rgb,d_gray,n);
    gaussian<<<grid,block>>>(d_gray,d_blur,width,height);
    sobel<<<grid,block>>>(d_blur,d_edges,width,height);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaMemcpy(gray.data(),d_gray,n,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(blur.data(),d_blur,n,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(edges.data(),d_edges,n,cudaMemcpyDeviceToHost));

    auto gpuEnd = chrono::high_resolution_clock::now();
    double gpuTime =
        chrono::duration<double,milli>(gpuEnd-gpuStart).count();

    ofstream out("results/edges.pgm",ios::binary);
    out << "P5\n" << width << " " << height << "\n255\n";
    out.write((char*)edges.data(),n);
    out.close();

    double cpuTime =
        chrono::duration<double,milli>(cpuEnd-cpuStart).count();

    cout << "\nCUDA IMAGE PROCESSING RESULTS\n";
    cout << "Image size: " << width << " x " << height << endl;
    cout << "CPU grayscale time: " << cpuTime << " ms" << endl;
    cout << "GPU pipeline time: " << gpuTime << " ms" << endl;
    cout << "Output saved: results/edges.pgm" << endl;

    CHECK(cudaFree(d_rgb));
    CHECK(cudaFree(d_gray));
    CHECK(cudaFree(d_blur));
    CHECK(cudaFree(d_edges));

    return 0;
}
