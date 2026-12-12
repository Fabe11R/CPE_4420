#include <opencv2/opencv.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

void grayscale(const cv::Mat& frame, cv::Mat& gray, int startRow, int endRow) {
    const int cols = frame.cols;

    for (int i = startRow; i < endRow; ++i) {
        const cv::Vec3b* inputRow = frame.ptr<cv::Vec3b>(i);
        uchar* outputRow = gray.ptr<uchar>(i);

        for (int j = 0; j < cols; ++j) {
            const cv::Vec3b& pixel = inputRow[j];

            // BGR grayscale conversion (Rec.709 weights, scaled to sum to 256)
            const int value =
                pixel[0] * 19 +
                pixel[1] * 183 +
                pixel[2] * 54;

            outputRow[j] = static_cast<uchar>(value >> 8);
        }
    }
}

// startRow/endRow are OUTPUT rows (0 .. gray.rows - 3)
void sobel(const cv::Mat& gray, cv::Mat& output, int startRow, int endRow) {
    const int cols = gray.cols;

    for (int outY = startRow; outY < endRow; ++outY) {
        // Output row outY corresponds to input row outY + 1.
        const int y = outY + 1;

        const uchar* previous = gray.ptr<uchar>(y - 1);
        const uchar* current  = gray.ptr<uchar>(y);
        const uchar* next     = gray.ptr<uchar>(y + 1);

        uchar* outputRow = output.ptr<uchar>(outY);

        for (int x = 1; x < cols - 1; ++x) {
            const int gx =
                -previous[x - 1] + previous[x + 1]
                - 2 * current[x - 1] + 2 * current[x + 1]
                - next[x - 1] + next[x + 1];

            const int gy =
                -previous[x - 1] - 2 * previous[x]
                - previous[x + 1]
                + next[x - 1] + 2 * next[x]
                + next[x + 1];

            const int magnitude =
                std::min(255, std::abs(gx) + std::abs(gy));

            outputRow[x - 1] = static_cast<uchar>(magnitude);
        }
    }
}

int main(int argc, char* argv[])
{
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <video_path> <thread_count>\n";
        return 1;
    }

    const std::string videoPath = argv[1];
    int threadCount = 0;

    try {
        threadCount = std::stoi(argv[2]);
    }
    catch (const std::exception&) {
        std::cerr << "Error: thread_count must be an integer.\n";
        return 1;
    }

    if (threadCount < 1) {
        std::cerr << "Error: thread_count must be at least 1.\n";
        return 1;
    }

    cv::VideoCapture video(videoPath);

    if (!video.isOpened()) {
        std::cerr << "Error: Could not open video: "
                  << videoPath << '\n';
        return 1;
    }

    cv::namedWindow("Video", cv::WINDOW_NORMAL);
    cv::resizeWindow("Video", 960, 540);

    double totalGrayscaleTime = 0.0;
    double totalSobelTime = 0.0;
    double totalFrameTime = 0.0;

    int frameCount = 0;
    cv::Mat frame;

    while (video.read(frame)) {
        if (frame.empty()) {
            break;
        }

        const int rows = frame.rows;
        const int sobelRows = rows - 2;   // Sobel output has no border rows

        if (sobelRows < 1 || frame.cols < 3) {
            std::cerr << "Error: frame too small for Sobel.\n";
            break;
        }

        // Never use more threads than there are rows to split.
        const int grayThreads  = std::min(threadCount, rows);
        const int sobelThreads = std::min(threadCount, sobelRows);

        cv::Mat gray(rows, frame.cols, CV_8UC1);
        cv::Mat sobelImage(sobelRows, frame.cols - 2, CV_8UC1);

        const auto frameStart = std::chrono::steady_clock::now();

        // ==========================================
        // GRAYSCALE
        // ==========================================
        const auto grayscaleStart = std::chrono::steady_clock::now();
        {
            std::vector<std::thread> threads;
            threads.reserve(static_cast<std::size_t>(grayThreads));

            for (int i = 0; i < grayThreads; ++i) {
                const int startRow = i * rows / grayThreads;
                const int endRow = (i + 1) * rows / grayThreads;

                threads.emplace_back(grayscale, std::cref(frame), std::ref(gray), startRow, endRow);
            }

            for (std::thread& thread : threads) {
                thread.join();
            }
        }
        const auto grayscaleEnd = std::chrono::steady_clock::now();

        // ==========================================
        // SOBEL
        // ==========================================
        const auto sobelStart = std::chrono::steady_clock::now();
        {
            std::vector<std::thread> threads;
            threads.reserve(static_cast<std::size_t>(sobelThreads));

            for (int i = 0; i < sobelThreads; ++i) {
                // Split the OUTPUT rows (rows - 2), not the input rows.
                const int startRow = i * sobelRows / sobelThreads;
                const int endRow = (i + 1) * sobelRows / sobelThreads;

                threads.emplace_back(sobel, std::cref(gray), std::ref(sobelImage), startRow, endRow);
            }

            for (std::thread& thread : threads) {
                thread.join();
            }
        }
        const auto sobelEnd = std::chrono::steady_clock::now();

        const auto frameEnd = std::chrono::steady_clock::now();

        // ==========================================
        // TIMING
        // ==========================================
        const double grayscaleTime =
            std::chrono::duration<double, std::milli>(grayscaleEnd - grayscaleStart).count();

        const double sobelTime =
            std::chrono::duration<double, std::milli>(sobelEnd - sobelStart).count();

        const double frameTime =
            std::chrono::duration<double, std::milli>(frameEnd - frameStart).count();

        totalGrayscaleTime += grayscaleTime;
        totalSobelTime += sobelTime;
        totalFrameTime += frameTime;

        ++frameCount;

        cv::imshow("Video", sobelImage);

        if (cv::waitKey(1) == 'q') {
            break;
        }
    }

    // ==========================================
    // PERFORMANCE RESULTS
    // ==========================================
    if (frameCount > 0) {
        const double avgGray = totalGrayscaleTime / frameCount;
        const double avgSobel = totalSobelTime / frameCount;
        const double avgFrame = totalFrameTime / frameCount;

        std::cout
            << "\n========================================\n"
            << "       PERFORMANCE RESULTS\n"
            << "========================================\n"
            << "Thread count: " << threadCount << '\n'
            << "Frames processed: " << frameCount << "\n\n"

            << "----- Grayscale -----\n"
            << "Average grayscale time: " << avgGray << " ms\n"
            << "Grayscale FPS: " << 1000.0 / avgGray << "\n\n"

            << "----- Sobel -----\n"
            << "Average Sobel time: " << avgSobel << " ms\n"
            << "Sobel FPS: " << 1000.0 / avgSobel << "\n\n"

            << "----- Overall Processing -----\n"
            << "Average frame processing time: " << avgFrame << " ms\n"
            << "Overall FPS: " << 1000.0 / avgFrame << '\n'

            << "========================================\n";
    }
    else {
        std::cout << "No frames were processed.\n";
    }

    video.release();
    cv::destroyAllWindows();

    return 0;
}
