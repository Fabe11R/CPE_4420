// lab_4_gpu.cpp - Grayscale + Sobel on the Raspberry Pi GPU (VideoCore VI/VII)
// using OpenGL ES 3.1 compute shaders, for comparison against the threaded CPU
// version in lab_4.cpp.
//
// Pipeline per frame:
//   decode (OpenCV, CPU)  ->  upload BGR to GPU  ->  grayscale shader
//   -> Sobel shader  ->  download result  ->  display (OpenCV)
//
// The grayscale image never leaves the GPU: only the BGR frame goes up and only
// the Sobel result comes back. The shaders use exactly the same integer math as
// the CPU code, so the output is checked against the CPU result pixel for pixel.
//
// Usage: ./lab_4_gpu <video_path> [max_frames]
//   max_frames (optional): stop after this many frames and print the results.

#include <opencv2/opencv.hpp>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>

using Clock = std::chrono::steady_clock;

static double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// ===================================================================
// CPU reference (same math as lab_4.cpp), used only to verify the GPU
// ===================================================================
static void cpuGrayscale(const cv::Mat& frame, cv::Mat& gray) {
    for (int i = 0; i < frame.rows; ++i) {
        const cv::Vec3b* in = frame.ptr<cv::Vec3b>(i);
        uchar* out = gray.ptr<uchar>(i);
        for (int j = 0; j < frame.cols; ++j) {
            const int v = in[j][0] * 19 + in[j][1] * 183 + in[j][2] * 54;
            out[j] = static_cast<uchar>(v >> 8);
        }
    }
}

static void cpuSobel(const cv::Mat& gray, cv::Mat& output) {
    const int cols = gray.cols;
    for (int outY = 0; outY < gray.rows - 2; ++outY) {
        const int y = outY + 1;
        const uchar* p = gray.ptr<uchar>(y - 1);
        const uchar* c = gray.ptr<uchar>(y);
        const uchar* n = gray.ptr<uchar>(y + 1);
        uchar* out = output.ptr<uchar>(outY);
        for (int x = 1; x < cols - 1; ++x) {
            const int gx = -p[x - 1] + p[x + 1] - 2 * c[x - 1] + 2 * c[x + 1] - n[x - 1] + n[x + 1];
            const int gy = -p[x - 1] - 2 * p[x] - p[x + 1] + n[x - 1] + 2 * n[x] + n[x + 1];
            out[x - 1] = static_cast<uchar>(std::min(255, std::abs(gx) + std::abs(gy)));
        }
    }
}

// ===================================================================
// GPU shaders
// ===================================================================
// Buffers hold bytes packed 4 per uint (little-endian, same layout as CPU
// memory). Each shader invocation produces 4 output pixels and writes one uint,
// so no two invocations ever write the same word.
//
// Binding points: 0 = BGR input, 1 = grayscale, 2 = Sobel output.

static const char* grayscaleSrc = R"(#version 310 es
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 0) readonly  buffer Bgr  { uint bgr[];  };
layout(std430, binding = 1) writeonly buffer Gray { uint gray[]; };

layout(location = 0) uniform int cols;
layout(location = 1) uniform int rows;
layout(location = 2) uniform int grayStride;   // uints per grayscale row

uint loadByte(uint idx) {
    return (bgr[idx >> 2] >> ((idx & 3u) * 8u)) & 0xFFu;
}

void main() {
    int w = int(gl_GlobalInvocationID.x);   // which group of 4 pixels in the row
    int y = int(gl_GlobalInvocationID.y);   // row
    if (w >= grayStride || y >= rows) return;

    uint word = 0u;
    for (int k = 0; k < 4; ++k) {
        int x = w * 4 + k;
        if (x < cols) {
            uint p = uint((y * cols + x) * 3);
            uint b = loadByte(p);
            uint g = loadByte(p + 1u);
            uint r = loadByte(p + 2u);
            uint v = (b * 19u + g * 183u + r * 54u) >> 8;
            word |= v << (uint(k) * 8u);
        }
    }
    gray[y * grayStride + w] = word;
}
)";

static const char* sobelSrc = R"(#version 310 es
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 1) readonly  buffer Gray { uint gray[];    };
layout(std430, binding = 2) writeonly buffer Out  { uint outData[]; };

layout(location = 0) uniform int cols;         // input (grayscale) width
layout(location = 1) uniform int rows;         // input (grayscale) height
layout(location = 2) uniform int grayStride;   // uints per grayscale row
layout(location = 3) uniform int outStride;    // uints per output row

int G(int x, int y) {
    return int((gray[y * grayStride + (x >> 2)] >> (uint(x & 3) * 8u)) & 0xFFu);
}

void main() {
    int w    = int(gl_GlobalInvocationID.x);   // which group of 4 output pixels
    int outY = int(gl_GlobalInvocationID.y);   // output row
    int outCols = cols - 2;
    int outRows = rows - 2;
    if (w >= outStride || outY >= outRows) return;

    int y = outY + 1;   // output row outY corresponds to input row outY + 1
    uint word = 0u;
    for (int k = 0; k < 4; ++k) {
        int outX = w * 4 + k;
        if (outX < outCols) {
            int x = outX + 1;
            int gx = -G(x - 1, y - 1) + G(x + 1, y - 1)
                     - 2 * G(x - 1, y) + 2 * G(x + 1, y)
                     - G(x - 1, y + 1) + G(x + 1, y + 1);
            int gy = -G(x - 1, y - 1) - 2 * G(x, y - 1) - G(x + 1, y - 1)
                     + G(x - 1, y + 1) + 2 * G(x, y + 1) + G(x + 1, y + 1);
            int m = min(255, abs(gx) + abs(gy));
            word |= uint(m) << (uint(k) * 8u);
        }
    }
    outData[outY * outStride + w] = word;
}
)";

// ===================================================================
// GL helpers
// ===================================================================
static bool checkGL(const char* where) {
    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        std::fprintf(stderr, "GL error 0x%x at %s\n", err, where);
        return false;
    }
    return true;
}

static GLuint buildProgram(const char* src, const char* name) {
    GLint ok;
    char log[2048];

    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        glGetShaderInfoLog(shader, sizeof log, nullptr, log);
        std::fprintf(stderr, "%s shader compile error:\n%s\n", name, log);
        return 0;
    }

    GLuint prog = glCreateProgram();
    glAttachShader(prog, shader);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    glDeleteShader(shader);
    if (!ok) {
        glGetProgramInfoLog(prog, sizeof log, nullptr, log);
        std::fprintf(stderr, "%s program link error:\n%s\n", name, log);
        return 0;
    }
    return prog;
}

static GLuint divUp(GLuint a, GLuint b) { return (a + b - 1) / b; }

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <video_path> [max_frames]\n";
        return 1;
    }
    const std::string videoPath = argv[1];
    int maxFrames = 0;   // 0 = process the whole video
    if (argc >= 3) {
        try {
            maxFrames = std::stoi(argv[2]);
        } catch (const std::exception&) {
            std::cerr << "Error: max_frames must be an integer.\n";
            return 1;
        }
    }

    // ---------- EGL / GLES setup (headless, no window needed) ----------
    EGLDisplay dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                           EGL_DEFAULT_DISPLAY, nullptr);
    if (dpy == EGL_NO_DISPLAY) {
        std::cerr << "Error: could not get an EGL display\n";
        return 1;
    }
    EGLint eglMajor, eglMinor;
    if (!eglInitialize(dpy, &eglMajor, &eglMinor)) {
        std::fprintf(stderr, "eglInitialize failed (0x%x)\n", eglGetError());
        return 1;
    }
    eglBindAPI(EGL_OPENGL_ES_API);
    const EGLint ctxAttribs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3,
        EGL_CONTEXT_MINOR_VERSION, 1,
        EGL_NONE
    };
    EGLContext ctx = eglCreateContext(dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, ctxAttribs);
    if (ctx == EGL_NO_CONTEXT ||
        !eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx)) {
        std::fprintf(stderr, "EGL context setup failed (0x%x)\n", eglGetError());
        return 1;
    }
    std::cout << "GPU: " << reinterpret_cast<const char*>(glGetString(GL_RENDERER))
              << " | " << reinterpret_cast<const char*>(glGetString(GL_VERSION)) << '\n';

    GLuint grayProg = buildProgram(grayscaleSrc, "Grayscale");
    GLuint sobelProg = buildProgram(sobelSrc, "Sobel");
    if (!grayProg || !sobelProg) return 1;

    GLint maxGroupsX, maxGroupsY;
    glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, 0, &maxGroupsX);
    glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, 1, &maxGroupsY);

    // ---------- Video ----------
    cv::VideoCapture video(videoPath);
    if (!video.isOpened()) {
        std::cerr << "Error: Could not open video: " << videoPath << '\n';
        return 1;
    }
    cv::namedWindow("Video", cv::WINDOW_NORMAL);
    cv::resizeWindow("Video", 960, 540);

    GLuint bufs[3];
    glGenBuffers(3, bufs);
    const GLuint bgrBuf = bufs[0], grayBuf = bufs[1], outBuf = bufs[2];

    // Sizes, set when the first frame arrives (and redone if the size changes)
    int cols = 0, rows = 0, outCols = 0, outRows = 0;
    GLuint grayStride = 0, outStride = 0;
    size_t bgrBytes = 0, outBytes = 0;
    GLuint grayGroupsX = 0, grayGroupsY = 0, sobelGroupsX = 0, sobelGroupsY = 0;

    double totUpload = 0, totGray = 0, totSobel = 0, totDownload = 0, totFrame = 0;
    int frameCount = 0;
    bool verified = false;

    cv::Mat frame, sobelImage;

    while (video.read(frame)) {
        if (frame.empty()) break;
        if (!frame.isContinuous()) frame = frame.clone();

        // ---------- (Re)allocate GPU buffers if the frame size changed ----------
        if (frame.cols != cols || frame.rows != rows) {
            cols = frame.cols;
            rows = frame.rows;
            outCols = cols - 2;
            outRows = rows - 2;
            if (outCols < 1 || outRows < 1) {
                std::cerr << "Error: frame too small for Sobel.\n";
                break;
            }
            grayStride = divUp(static_cast<GLuint>(cols), 4);     // uints per gray row
            outStride = divUp(static_cast<GLuint>(outCols), 4);   // uints per output row
            bgrBytes = static_cast<size_t>(rows) * cols * 3;
            const size_t bgrAlloc = (bgrBytes + 3) & ~static_cast<size_t>(3);
            const size_t grayBytes = static_cast<size_t>(rows) * grayStride * 4;
            outBytes = static_cast<size_t>(outRows) * outStride * 4;

            glBindBuffer(GL_SHADER_STORAGE_BUFFER, bgrBuf);
            glBufferData(GL_SHADER_STORAGE_BUFFER, bgrAlloc, nullptr, GL_STREAM_DRAW);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, grayBuf);
            glBufferData(GL_SHADER_STORAGE_BUFFER, grayBytes, nullptr, GL_DYNAMIC_COPY);
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, outBuf);
            glBufferData(GL_SHADER_STORAGE_BUFFER, outBytes, nullptr, GL_STREAM_READ);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bgrBuf);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, grayBuf);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, outBuf);
            if (!checkGL("buffer allocation")) return 1;

            glUseProgram(grayProg);
            glUniform1i(0, cols);
            glUniform1i(1, rows);
            glUniform1i(2, static_cast<GLint>(grayStride));

            glUseProgram(sobelProg);
            glUniform1i(0, cols);
            glUniform1i(1, rows);
            glUniform1i(2, static_cast<GLint>(grayStride));
            glUniform1i(3, static_cast<GLint>(outStride));
            if (!checkGL("uniform setup")) return 1;

            grayGroupsX = divUp(grayStride, 16);
            grayGroupsY = divUp(static_cast<GLuint>(rows), 16);
            sobelGroupsX = divUp(outStride, 16);
            sobelGroupsY = divUp(static_cast<GLuint>(outRows), 16);
            if (grayGroupsX > static_cast<GLuint>(maxGroupsX) ||
                grayGroupsY > static_cast<GLuint>(maxGroupsY) ||
                sobelGroupsX > static_cast<GLuint>(maxGroupsX) ||
                sobelGroupsY > static_cast<GLuint>(maxGroupsY)) {
                std::cerr << "Error: frame needs more workgroups than the GPU allows.\n";
                return 1;
            }

            sobelImage.create(outRows, outCols, CV_8UC1);
            std::cout << "Frame size: " << cols << "x" << rows << '\n';
        }

        const auto frameStart = Clock::now();

        // ---------- Upload BGR frame ----------
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, bgrBuf);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, bgrBytes, frame.data);
        glFinish();
        const auto uploadEnd = Clock::now();

        // ---------- Grayscale ----------
        glUseProgram(grayProg);
        glDispatchCompute(grayGroupsX, grayGroupsY, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);   // Sobel reads what grayscale wrote
        glFinish();
        const auto grayEnd = Clock::now();

        // ---------- Sobel ----------
        glUseProgram(sobelProg);
        glDispatchCompute(sobelGroupsX, sobelGroupsY, 1);
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);    // CPU read-back sees Sobel's writes
        glFinish();
        const auto sobelEnd = Clock::now();
        if (!checkGL("dispatch")) return 1;

        // ---------- Download result ----------
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, outBuf);
        void* mapped = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, outBytes, GL_MAP_READ_BIT);
        if (!mapped) {
            std::fprintf(stderr, "glMapBufferRange failed (0x%x)\n", glGetError());
            return 1;
        }
        // Output rows are padded to a multiple of 4 bytes; pass that row stride to OpenCV.
        cv::Mat gpuView(outRows, outCols, CV_8UC1, mapped, static_cast<size_t>(outStride) * 4);
        gpuView.copyTo(sobelImage);
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
        const auto downloadEnd = Clock::now();

        // ---------- Verify the first frame against the CPU version ----------
        if (!verified) {
            cv::Mat cpuGray(rows, cols, CV_8UC1);
            cv::Mat cpuOut(outRows, outCols, CV_8UC1);
            cpuGrayscale(frame, cpuGray);
            cpuSobel(cpuGray, cpuOut);
            cv::Mat diff;
            cv::absdiff(cpuOut, sobelImage, diff);
            const int mismatches = cv::countNonZero(diff);
            std::cout << "Verification (frame 1 vs CPU): "
                      << (mismatches == 0 ? "PASS" : "FAIL") << " - "
                      << mismatches << " of " << outRows * outCols
                      << " pixels differ\n";
            verified = true;
        }

        totUpload += ms_between(frameStart, uploadEnd);
        totGray += ms_between(uploadEnd, grayEnd);
        totSobel += ms_between(grayEnd, sobelEnd);
        totDownload += ms_between(sobelEnd, downloadEnd);
        totFrame += ms_between(frameStart, downloadEnd);
        ++frameCount;

        cv::imshow("Video", sobelImage);
        if (cv::waitKey(1) == 'q') break;
        if (maxFrames > 0 && frameCount >= maxFrames) break;
    }

    // ---------- Results ----------
    if (frameCount > 0) {
        const double avgUpload = totUpload / frameCount;
        const double avgGray = totGray / frameCount;
        const double avgSobel = totSobel / frameCount;
        const double avgDownload = totDownload / frameCount;
        const double avgFrame = totFrame / frameCount;
        const double avgKernels = avgGray + avgSobel;

        std::cout
            << "\n========================================\n"
            << "     GPU PERFORMANCE RESULTS (GLES)\n"
            << "========================================\n"
            << "Frames processed: " << frameCount << "\n\n"
            << "----- Transfers -----\n"
            << "Average upload time:   " << avgUpload << " ms\n"
            << "Average download time: " << avgDownload << " ms\n\n"
            << "----- Grayscale -----\n"
            << "Average grayscale time: " << avgGray << " ms\n"
            << "Grayscale FPS: " << 1000.0 / avgGray << "\n\n"
            << "----- Sobel -----\n"
            << "Average Sobel time: " << avgSobel << " ms\n"
            << "Sobel FPS: " << 1000.0 / avgSobel << "\n\n"
            << "----- Overall Processing -----\n"
            << "Kernels only (grayscale + Sobel): " << avgKernels << " ms ("
            << 1000.0 / avgKernels << " FPS)\n"
            << "Including transfers: " << avgFrame << " ms ("
            << 1000.0 / avgFrame << " FPS)\n"
            << "========================================\n";
    } else {
        std::cout << "No frames were processed.\n";
    }

    video.release();
    cv::destroyAllWindows();
    glDeleteBuffers(3, bufs);
    glDeleteProgram(grayProg);
    glDeleteProgram(sobelProg);
    eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(dpy, ctx);
    eglTerminate(dpy);
    return 0;
}