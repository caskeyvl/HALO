#!/usr/bin/env bash
# Download all pretrained models HALO needs into ./models (run from the repo root).
set -euo pipefail
mkdir -p models
cd models

HAILO_ZOO=https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.17.0/hailo8
OPENCV_ZOO=https://github.com/opencv/opencv_zoo/raw/main/models

fetch() { [ -f "$2" ] && echo "have $2" || { echo "get  $2"; curl -sSfL -o "$2" "$1"; }; }

# Hailo-8 (default backend): face detection + face embeddings
fetch "$HAILO_ZOO/scrfd_10g.hef"             scrfd_10g.hef
fetch "$HAILO_ZOO/arcface_mobilefacenet.hef" arcface_mobilefacenet.hef

# CPU baseline (benchmark comparison): OpenCV YuNet + SFace
fetch "$OPENCV_ZOO/face_detection_yunet/face_detection_yunet_2023mar.onnx"     face_detection_yunet_2023mar.onnx
fetch "$OPENCV_ZOO/face_recognition_sface/face_recognition_sface_2021dec.onnx" face_recognition_sface_2021dec.onnx
