# CPE_4420

Welcome to the Final implementation of our Sobel Filter: 

Here is what you need to know:
    
    Four files are provided:
        CMakeLists.txt: the primary build file which is used to construct the executables
        cpu.cpp: File housing our persistent threads implementation
        gpu.cpp: File housing our implementation utilizing the gpu
        benchmark.cpp: File used to benchmark the other implementations
        bbb_sunflower_21060p_60fps_normal_mp4: Video file

    How do you build:
        1. clone repository
        2. create a new directory: mkdir build
        3. run: cmake -S . -B build 
            - This step sets up the build directory with all the components needed to create an
              executable. Utilizes the CMakeLists.txt file 
        4. lastly run: - cmake --build ./build
            - creates the actual exexutables which live in build directory

    After building you should find three executables within the build directory:
        1. cpu: executable for permanent threads
        2. gpu: executable for gpu implementation
        3. benchmark: executable for benchmark 

        Note:
          If you would like to make any changes you must run in the main directory:
              - cmake --build ./build
          This will update the executables with your changes

    In order to run any executable here is the format:
        Threaded:
            ./executable_name ~/path_to_video thread_count
        Non-threaded:
            ./executable_name ~/path_to_video

It is assumed the video file should already been obtained by the user
          
    
        
