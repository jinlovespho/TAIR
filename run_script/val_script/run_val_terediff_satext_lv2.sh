
CUDA_VISIBLE_DEVICES=0 accelerate launch val.py         --config run_configs/val/val_terediff_satext_lv2.yaml \
                                                        --config_testr testr/configs/TESTR/TESTR_R_50_Polygon.yaml \
