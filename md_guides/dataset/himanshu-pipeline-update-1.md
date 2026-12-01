# New Himanshu Pipeline Update 1

Goal: Refactor the current himanshu pipeline's code, process to be more human interpretable, and add more features.

## Overview
1. Choosing the lines (input list).
   1. Option to choose the lines are chosen from data_download_methods/cell_split/elife-98405-fig1-data1-v2.xlsx - Cell type lines.csv, or any lines.
   2. Generate a reciept for valid lines given restrictions (3 channel, magnification, brain vs vnc, gender, alignment). Save reciept in data_download_methods/reciept/choosing/
   3. Can be run locally or HPC job
2. Downloading the lines
   1. Generate a reciept for the samples downloaded: line, size, file count, local location. Keep it in data_download_methods/reciept/downloaded/
   2. Run on HPC job
3. Post Processing
   1. right now we have PPP specific processing, but I want this to be more general. I want to be able to control the voxel size if needed, normalization, the output bit format, and file extension. 
   2. Run on HPC job
4. At the end, be able to have this pipeline as its own github repo for other users

## Features of the new pipeline:
 - [ ] Control over:
   - [ ] Normalization process
   - [ ] Magnification, 20x vs 63x
   - [ ] VNC vs brain
   - [ ] Female vs male vs unisex
   - [ ] output format, 8 bit vs 12 bit vs 16 bit
   - [ ] From himanshu's list or from broader database
   - [ ] Voxel resampling options