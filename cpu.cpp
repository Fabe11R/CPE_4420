#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

enum class Stage {
    None,
    Grayscale,
    Sobel,
    Stop
};

struct Job {
    Stage stage = Stage::None;
    const cv::Mat* input = nullptr;
    cv::Mat* output = nullptr;

    // The row range refers to output rows for the current stage.
    int startRow = 0;
    int endRow = 0;

    int completedWorkers = 0;
    unsigned long generation = 0;
    bool stopping = false;

    std::mutex mutex;
    std::condition_variable workAvailable;
    std::condition_variable workCompleted;
};

static void grayscale(const cv::Mat& frame,
                      cv::Mat& output,
                      int startRow,
                      int endRow) {
    const int cols = frame.cols;

    for (int i = startRow; i < endRow; ++i) {
        const cv::Vec3b* inputRow = frame.ptr<cv::Vec3b>(i);
        uchar* outputRow = output.ptr<uchar>(i);

        for (int j = 0; j < cols; ++j) {
            const cv::Vec3b& pixel = inputRow[j];

            const int value =
                pixel[0] * 18 +
                pixel[1] * 183 +
                pixel[2] * 54;

            outputRow[j] = static_cast<uchar>(value >> 8);
        }
    }
}

static void sobel(const cv::Mat& gray,
                  cv::Mat& output,
                  int startRow,
                  int endRow) {
    const int cols = gray.cols;

    // startRow/endRow refer to output rows. Each output row maps to
    // the center input row one row below it.
    for (int outY = startRow; outY < endRow; ++outY) {
        const int y = outY + 1;

        const uchar* previous = gray.ptr<uchar>(y - 1);
        const uchar* current  = gray.ptr<uchar>(y);
        const uchar* next     = gray.ptr<uchar>(y + 1);
        uchar* outputRow = output.ptr<uchar>(outY);

        for (int x = 1; x < cols - 1; ++x) {
            const int gx =
                -previous[x - 1] + previous[x + 1]
                -2 * current[x - 1] + 2 * current[x + 1]
                -next[x - 1] + next[x + 1];

            const int gy =
                -previous[x - 1] - 2 * previous[x] - previous[x + 1]
                +next[x - 1] + 2 * next[x] + next[x + 1];

            const int magnitude = std::min(255, std::abs(gx) + std::abs(gy));
            outputRow[x - 1] = static_cast<uchar>(magnitude);
        }
    }
}

static void workerFunction(int threadId, int threadCount, Job& job) {
    unsigned long lastGeneration = 0;

    while (true) {
        Stage stage;
        const cv::Mat* input;
        cv::Mat* output;
        int startRow;
        int endRow;
        unsigned long generation;

        {
            std::unique_lock<std::mutex> lock(job.mutex);

            job.workAvailable.wait(lock, [&] {
                return job.stopping || job.generation != lastGeneration;
            });

            if (job.stopping || job.stage == Stage::Stop) {
                return;
            }

            stage = job.stage;
            input = job.input;
            output = job.output;
            generation = job.generation;

            const int outputRows = output->rows;
            startRow = outputRows * threadId / threadCount;
            endRow = outputRows * (threadId + 1) / threadCount;

            lastGeneration = generation;
        }

        // Empty row ranges are fine if there are more threads than rows.
        if (startRow < endRow) {
            if (stage == Stage::Grayscale) {
                grayscale(*input, *output, startRow, endRow);
            } else if (stage == Stage::Sobel) {
                sobel(*input, *output, startRow, endRow);
            }
        }

        {
            std::lock_guard<std::mutex> lock(job.mutex);
            ++job.completedWorkers;

            if (job.completedWorkers == threadCount) {
                job.workCompleted.notify_one();
            }
        }
    }
}

static void runStage(Job& job,
                     Stage stage,
                     const cv::Mat& input,
                     cv::Mat& output,
                     int threadCount) {
    {
        std::lock_guard<std::mutex> lock(job.mutex);
        job.stage = stage;
        job.input = &input;
        job.output = &output;
        job.completedWorkers = 0;
        ++job.generation;
    }

    job.workAvailable.notify_all();

    {
        std::unique_lock<std::mutex> lock(job.mutex);
        job.workCompleted.wait(lock, [&] {
            return job.completedWorkers == threadCount;
        });

        // Stage becomes None only after all workers finish.
        job.stage = Stage::None;
    }
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <video_path> <thread_count>\n";
        return 1;
    }

    const std::string videoPath = argv[1];
    int threadCount = 0;

    try {
        threadCount = std::stoi(argv[2]);
    } catch (const std::exception&) {
        std::cerr << "Error: thread_count must be a positive integer.\n";
        return 1;
    }

    if (threadCount <= 0) {
        std::cerr << "Error: thread_count must be greater than zero.\n";
        return 1;
    }

    cv::VideoCapture video(videoPath);
    if (!video.isOpened()) {
        std::cerr << "Error: Could not open video: " << videoPath << '\n';
        return 1;
    }

    cv::namedWindow("Video", cv::WINDOW_NORMAL);
    cv::resizeWindow("Video", 960, 540);

    Job job;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threadCount));

    for (int i = 0; i < threadCount; ++i) {
        workers.emplace_back(workerFunction, i, threadCount, std::ref(job));
    }

    double totalGrayscaleTime = 0.0;
    double totalSobelTime = 0.0;
    double totalFrameTime = 0.0;
    int frameCount = 0;

    cv::Mat frame;
    bool quitRequested = false;

    while (!quitRequested && video.read(frame)) {
        if (frame.empty()) {
            break;
        }

        // This program expects a normal 3-channel BGR video frame.
        if (frame.type() != CV_8UC3) {
            std::cerr << "Error: Expected an 8-bit, 3-channel BGR frame.\n";
            break;
        }

        cv::Mat gray(frame.rows, frame.cols, CV_8UC1);
        cv::Mat sobelImage(frame.rows - 2, frame.cols - 2, CV_8UC1);

        const auto frameStart = std::chrono::steady_clock::now();

        const auto grayscaleStart = std::chrono::steady_clock::now();
        runStage(job, Stage::Grayscale, frame, gray, threadCount);
        const auto grayscaleEnd = std::chrono::steady_clock::now();

        const auto sobelStart = std::chrono::steady_clock::now();
        runStage(job, Stage::Sobel, gray, sobelImage, threadCount);
        const auto sobelEnd = std::chrono::steady_clock::now();

        const auto frameEnd = std::chrono::steady_clock::now();

        const double grayscaleTime =
            std::chrono::duration<double, std::milli>(
                grayscaleEnd - grayscaleStart).count();

        const double sobelTime =
            std::chrono::duration<double, std::milli>(
                sobelEnd - sobelStart).count();

        const double frameTime =
            std::chrono::duration<double, std::milli>(
                frameEnd - frameStart).count();

        totalGrayscaleTime += grayscaleTime;
        totalSobelTime += sobelTime;
        totalFrameTime += frameTime;
        ++frameCount;

        cv::imshow("Video", sobelImage);
        if (cv::waitKey(1) == 'q') {
            quitRequested = true;
        }
    }

    // Request shutdown and wake every persistent worker.
    {
        std::lock_guard<std::mutex> lock(job.mutex);
        job.stopping = true;
        job.stage = Stage::Stop;
        ++job.generation;
    }
    job.workAvailable.notify_all();

    for (std::thread& worker : workers) {
        if (worker.joinable()) {
            worker.join();
        }
    }

    if (frameCount > 0) {
        const double avgGray = totalGrayscaleTime / frameCount;
        const double avgSobel = totalSobelTime / frameCount;
        const double avgFrame = totalFrameTime / frameCount;

        std::cout << "\n========================================\n"
                  << "       PERFORMANCE RESULTS\n"
                  << "========================================\n"
                  << "Threads: " << threadCount << '\n'
                  << "Frames processed: " << frameCount << "\n\n"
                  << "----- Grayscale -----\n"
                  << "Average time: " << avgGray << " ms\n"
                  << "FPS (stage-equivalent): " << 1000.0 / avgGray << "\n\n"
                  << "----- Sobel -----\n"
                  << "Average time: " << avgSobel << " ms\n"
                  << "FPS (stage-equivalent): " << 1000.0 / avgSobel << "\n\n"
                  << "----- Overall processing -----\n"
                  << "Average time: " << avgFrame << " ms\n"
                  << "FPS (processing-only): " << 1000.0 / avgFrame << '\n'
                  << "========================================\n";
    }

    video.release();
    cv::destroyAllWindows();
    return 0;
}