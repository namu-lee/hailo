```
python scripts/compile.py --images_path /local/shared_with_docker/Dataset/Classification/Calibration_Images --onnx_path /local/shared_with_docker/Model/Classification/regnet_x_800mf_opset10.onnx --model_script /local/shared_with_docker/hailo_model_scripts/imagenet_02.alls regnet_x_800mf_c0o2

python scripts/compile.py --images_path /local/shared_with_docker/Dataset/Classification/Calibration_Images --onnx_path /local/shared_with_docker/Model/Classification/regnet_x_800mf_opset10.onnx --model_script /local/shared_with_docker/hailo_model_scripts/imagenet_12.alls regnet_x_800mf_c1o2

python scripts/compile.py --images_path /local/shared_with_docker/Dataset/Classification/Calibration_Images --onnx_path /local/shared_with_docker/Model/Classification/regnet_x_800mf_opset10.onnx --model_script /local/shared_with_docker/hailo_model_scripts/imagenet_32.alls regnet_x_800mf_c3o2

python scripts/compile.py --images_path /local/shared_with_docker/Dataset/Classification/Calibration_Images --onnx_path /local/shared_with_docker/Model/Classification/regnet_x_800mf_opset10.onnx --model_script /local/shared_with_docker/hailo_model_scripts/imagenet_22.alls regnet_x_800mf_c2o2

python scripts/compile.py --images_path /local/shared_with_docker/Dataset/Classification/Calibration_Images --onnx_path /local/shared_with_docker/Model/Classification/regnet_x_800mf_opset10.onnx --model_script /local/shared_with_docker/hailo_model_scripts/imagenet_42.alls regnet_x_800mf_c4o2

python scripts/compile.py --images_path /local/shared_with_docker/Dataset/Classification/Calibration_Images --onnx_path /local/shared_with_docker/Model/Classification/regnet_x_800mf_opset10.onnx --model_script /local/shared_with_docker/hailo_model_scripts/imagenet_52.alls regnet_x_800mf_c5o2
```

```
hailo profiler --hef /local/shared_with_docker/Model/Classification/regnet_x_800mf_c2o2.hef /local/shared_with_docker/Model/Classification/regnet_x_800mf_c2o2.har

export i=8954 && hailo profiler --hef remote/Model/Classification/regnet_x_800mf_c0.${i}o2.hef remote/Model/Classification/regnet_x_800mf_c0.${i}o2.har --out-path profiler/regnet_x_800mf_c0.${i}o2.html
````
