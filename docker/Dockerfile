# Built on top of the image Train and Serve RT-DETR ran on (supervisely/rt-detr:1.0.7, whose full
# recipe is this file at v1.0.4), so CUDA, torch, onnx, imgaug and the model weights stay identical
# and only the Supervisely SDK changes. numpy and opencv-python stay at the 1.0.7 versions:
# torch 2.0.1 and imgaug 0.4.0 do not work with numpy 2.
FROM supervisely/rt-detr:1.0.7

RUN python3 -m pip install supervisely==6.73.486 numpy==1.26.4 opencv-python==4.11.0.86
RUN python3 -m pip install supervisely[model-benchmark]==6.73.486 numpy==1.26.4 opencv-python==4.11.0.86

LABEL python_sdk_version="6.73.486"
