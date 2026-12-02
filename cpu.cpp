
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <cmath>
using namespace std;

int main() {
    ifstream file("input.ppm", ios::binary);

    string magic;
    int width, height, maxValue;

    file >> magic >> width >> height >> maxValue;
    file.get();

    int n = width * height;
    vector<unsigned char> rgb(3*n);
    file.read((char*)rgb.data(), 3*n);
    file.close();

    vector<unsigned char> gray(n), blur(n), edges(n);

    auto start = chrono::high_resolution_clock::now();

    // Grayscale conversion
    for(int i=0; i<n; i++) {
        int r=rgb[3*i], g=rgb[3*i+1], b=rgb[3*i+2];
        gray[i] = (unsigned char)(0.299*r + 0.587*g + 0.114*b);
    }

    // Gaussian blur
    int kernel[3][3]={{1,2,1},{2,4,2},{1,2,1}};

    for(int y=0; y<height; y++) {
        for(int x=0; x<width; x++) {
            int sum=0;

            for(int dy=-1; dy<=1; dy++)
                for(int dx=-1; dx<=1; dx++) {
                    int px=max(0,min(width-1,x+dx));
                    int py=max(0,min(height-1,y+dy));
                    sum += gray[py*width+px]*kernel[dy+1][dx+1];
                }

            blur[y*width+x]=sum/16;
        }
    }

    // Sobel edge detection
    int gx[3][3]={{-1,0,1},{-2,0,2},{-1,0,1}};
    int gy[3][3]={{-1,-2,-1},{0,0,0},{1,2,1}};

    for(int y=0; y<height; y++) {
        for(int x=0; x<width; x++) {
            int sx=0, sy=0;

            for(int dy=-1; dy<=1; dy++)
                for(int dx=-1; dx<=1; dx++) {
                    int px=max(0,min(width-1,x+dx));
                    int py=max(0,min(height-1,y+dy));
                    int p=blur[py*width+px];

                    sx += p*gx[dy+1][dx+1];
                    sy += p*gy[dy+1][dx+1];
                }

            edges[y*width+x]=(unsigned char)
                min(255.0,sqrt((double)(sx*sx+sy*sy)));
        }
    }

    auto end = chrono::high_resolution_clock::now();

    double time = chrono::duration<double,milli>(end-start).count();

    cout << "CPU complete pipeline time: " << time << " ms" << endl;

    return 0;
}
