
CUDA_VISIBLE_DEVICES=1 accelerate launch val.py         --config run_configs/val/val_terediff_realtext.yaml \
                                                        --config_testr testr/configs/TESTR/TESTR_R_50_Polygon.yaml \
