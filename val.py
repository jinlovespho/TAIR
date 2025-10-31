import re
import os
import cv2
import json
import argparse
import wandb
import pyiqa
import numpy as np
from PIL import Image 
from tqdm import tqdm
from omegaconf import OmegaConf
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs

import torch
import torch.nn as nn
import torch.nn.functional as F 
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torchvision.utils import save_image 

from accelerate.utils import set_seed
from terediff.utils.common import instantiate_from_config, text_to_image
from terediff.dataset.utils import encode, decode 
from terediff.model import ControlLDM, Diffusion
from terediff.sampler import SpacedSampler
import initialize


def main(args):
    

    # set accelerator, seed, device, config
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(split_batches=False, kwargs_handlers=[kwargs])
    set_seed(25, device_specific=False)
    device = accelerator.device
    gen = torch.Generator(device)
    cfg = OmegaConf.load(args.config)
    
    
    # safety check 
    val_data_name = cfg.dataset.val_dataset_name
    assert val_data_name in ['realtext', 'satext_lv3', 'satext_lv2', 'satext_lv1']
    
    
    # load logging tools and ckpt directory
    if accelerator.is_main_process:
        _, _, exp_name, _ = initialize.load_experiment_settings(accelerator, cfg)
        
    
    
    if cfg.prompter_args.text_cond_prompt == 'pred_vlm':
        
        if cfg.dataset.val_dataset_name == 'realtext':
            vlm_captioner = cfg.data.val.realtext.vlm_captioner
        elif cfg.dataset.val_dataset_name == 'satext_lv3':
            vlm_captioner = cfg.data.val.satext_lv3.vlm_captioner
        elif cfg.dataset.val_dataset_name == 'satext_lv2':
            vlm_captioner = cfg.data.val.satext_lv2.vlm_captioner
        elif cfg.dataset.val_dataset_name == 'satext_lv1':
            vlm_captioner = cfg.data.val.satext_lv1.vlm_captioner
        cfg.vlm_captioner = vlm_captioner
        exp_name = f'{exp_name}__{vlm_captioner}'
    exp_name=f'{exp_name}__{cfg.exp_args.msg}'
    cfg.exp_name = exp_name
    
    
    
    # load data annotation
    if cfg.dataset.val_dataset_name == 'realtext' or \
        cfg.dataset.val_dataset_name == 'satext_lv1' or \
            cfg.dataset.val_dataset_name == 'satext_lv2' or \
                cfg.dataset.val_dataset_name == 'satext_lv3':

        gt_imgs = sorted(os.listdir(f'{cfg.dataset.gt_img_path}'))  
        lq_imgs = sorted(os.listdir(f'{cfg.dataset.lq_img_path}'))
        
        gt_imgs = sorted([img for img in gt_imgs if img.endswith('.jpg')])
        lq_imgs = sorted([img for img in lq_imgs if img.endswith('.jpg')])
        
        gt_imgs_path = sorted([f'{cfg.dataset.gt_img_path}/{img}' for img in gt_imgs])
        lq_imgs_path = sorted([f'{cfg.dataset.lq_img_path}/{img}' for img in lq_imgs])
        len_val_ds = len(gt_imgs)
        
        model_H = cfg.model_args.model_H
        model_W = cfg.model_args.model_W
        
        # load llava caption
        if cfg.prompter_args.use_llava_prompt:
            llava_anns = json.load(open(cfg.prompter_args.llava_prompt_dir, 'r'))
            # llava_dic={}
            # f = open(cfg.prompter_args.llava_prompt_dir, 'r')
            # llava = csv.reader(f)
            # llava = sorted(list(llava))

            # for lva in llava:
            #     lva_id=lva[0]
            #     lva_prompt=lva[1].split(',')[0]
            #     llava_dic[lva_id]=lva_prompt
        
        # load json 
        json_path = cfg.dataset.gt_ann_path 
        with open(json_path, 'r') as f:
            json_data = json.load(f)
            json_data = sorted(json_data.items())
        
        val_gt_json = {}
        for idx, (img_id, img_anns) in enumerate(json_data):
            anns = img_anns['0']['text_instances']
                
            boxes=[]
            texts=[]
            text_encs=[]
            polys=[]
            prompts=[]
            
            for ann in anns:
                # process text 
                text = ann['text']
                count=0
                for char in text:
                    # only allow OCR english vocab: range(32,127)
                    if 32 <= ord(char) and ord(char) < 127:
                        count+=1
                        # print(char, ord(char))
                if count == len(text) and count < 26:
                    texts.append(text)
                    text_encs.append(encode(text))
                    assert text == decode(encode(text)), 'check text encoding !'
                else:
                    continue
                
                # process box
                box_xyxy = ann['bbox']
                boxes.append(box_xyxy)
                # process polygon
                poly = np.array(ann['polygon']).astype(np.int32)    # 16 2
                # scale poly
                poly_scaled = poly / np.array([model_W, model_H])
                polys.append(poly_scaled)

            # check is anns are properly processed
            assert len(boxes) == len(texts) == len(text_encs) == len(polys), f" Check len"
            if len(boxes) == 0 or len(polys) == 0:
                    continue
            
            # process prompt
            caption = [f'"{txt}"' for txt in texts]
            # prompt = f"A high-quality photo containing the word {', '.join(caption) }."
            if cfg.prompter_args.prompt_style == 'CAPTION':
                prompt = f"A realistic scene where the texts {', '.join(caption) } appear clearly on signs, boards, buildings, or other objects."
            elif cfg.prompter_args.prompt_style == 'TAG':
                prompt = f"{', '.join(caption)}"
            
            # if cfg.prompter_args.use_llava_prompt:
            #     # prompt = llava_dic[img_id]
            #     prompt = llava_anns[img_id]['vlm_output']

            prompts.append(prompt)

            val_gt_json[img_id] = {
                'boxes': boxes,
                'texts': texts,
                'text_encs': text_encs,
                'polys': polys,
                'gtprompts': prompts
            }
    
    else:
        # load demo images from demo_imgs/ folder
        gt_imgs_path = sorted([f"{cfg.dataset.gt_img_path}/{img}" for img in os.listdir(cfg.dataset.gt_img_path) if img.endswith(".jpg")])
        lq_imgs_path = sorted([f"{cfg.dataset.lq_img_path}/{img}" for img in os.listdir(cfg.dataset.lq_img_path) if img.endswith(".jpg")])

      
    # load models
    models, _ = initialize.load_model(accelerator, device, args, cfg)
    

    # setup ddpm
    diffusion: Diffusion = instantiate_from_config(cfg.model.diffusion)
    diffusion.to(device)
    sampler = SpacedSampler(diffusion.betas, diffusion.parameterization, rescale_cfg=False)


    # setup model accelerator    
    models = {k: accelerator.prepare(v) for k, v in models.items()}


    # unwrap cldm from accelerator for proper model saving
    pure_cldm: ControlLDM = accelerator.unwrap_model(models['cldm'])


    # SR metrics
    metric_psnr = pyiqa.create_metric('psnr', device=device)
    metric_ssim = pyiqa.create_metric('ssimc', device=device)
    metric_lpips = pyiqa.create_metric('lpips', device=device)
    metric_dists = pyiqa.create_metric('dists', device=device)
    metric_niqe = pyiqa.create_metric('niqe', device=device)
    metric_musiq = pyiqa.create_metric('musiq', device=device)
    metric_maniqa = pyiqa.create_metric('maniqa', device=device)
    metric_clipiqa = pyiqa.create_metric('clipiqa', device=device)

    # -------------------------------------------------------------------------
    # Initialize metric for full-image and cropped-image evaluation
    # -------------------------------------------------------------------------
    
    metrics={}
    
    # ===== Full image metrics =====
    metrics[f'{val_data_name}_full_psnr'] = []
    metrics[f'{val_data_name}_full_ssim'] = []
    metrics[f'{val_data_name}_full_lpips'] = []
    metrics[f'{val_data_name}_full_dists'] = []
    metrics[f'{val_data_name}_full_niqe'] = []
    metrics[f'{val_data_name}_full_musiq'] = []
    metrics[f'{val_data_name}_full_maniqa'] = []
    metrics[f'{val_data_name}_full_clipiqa'] = []

    # Min–max normalized (full)
    metrics[f'{val_data_name}_full_norm_psnr'] = []
    metrics[f'{val_data_name}_full_norm_ssim'] = []
    metrics[f'{val_data_name}_full_norm_lpips'] = []
    metrics[f'{val_data_name}_full_norm_dists'] = []
    metrics[f'{val_data_name}_full_norm_niqe'] = []
    metrics[f'{val_data_name}_full_norm_musiq'] = []
    metrics[f'{val_data_name}_full_norm_maniqa'] = []
    metrics[f'{val_data_name}_full_norm_clipiqa'] = []


    # ===== Cropped region metrics =====
    metrics[f'{val_data_name}_crop_psnr'] = []
    metrics[f'{val_data_name}_crop_ssim'] = []
    metrics[f'{val_data_name}_crop_lpips'] = []
    metrics[f'{val_data_name}_crop_dists'] = []
    metrics[f'{val_data_name}_crop_niqe'] = []
    metrics[f'{val_data_name}_crop_musiq'] = []
    metrics[f'{val_data_name}_crop_maniqa'] = []
    metrics[f'{val_data_name}_crop_clipiqa'] = []

    # Min–max normalized (crop)
    metrics[f'{val_data_name}_crop_norm_psnr'] = []
    metrics[f'{val_data_name}_crop_norm_ssim'] = []
    metrics[f'{val_data_name}_crop_norm_lpips'] = []
    metrics[f'{val_data_name}_crop_norm_dists'] = []
    metrics[f'{val_data_name}_crop_norm_niqe'] = []
    metrics[f'{val_data_name}_crop_norm_musiq'] = []
    metrics[f'{val_data_name}_crop_norm_maniqa'] = []
    metrics[f'{val_data_name}_crop_norm_clipiqa'] = []


    # set seed for identical generation for validation sampling noise
    gen.manual_seed(25)
    
    
    # put model on eval
    for model in models.values():
        if isinstance(model, nn.Module):
            model.eval()
    
    
    # set VLM 
    if cfg.prompter_args.use_vlm_prompt:
        vlm_model = models['vlm_model']
        vlm_processor = models['vlm_processor']
    else:
        vlm_model = None 
        vlm_processor = None 
    

    # For val_gt (range [-1, 1])
    preprocess_gt = T.Compose([
        T.Resize(size=(512, 512), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    # For val_lq (range [0, 1])
    preprocess_lq = T.Compose([
        T.Resize(size=(512, 512), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor()
    ])
    
    
    # print experiment info
    print("=" * 80)
    print(f"{'Experiment Config':^80}")
    print("=" * 80)
    print(f"{'Mode':25}: {cfg.exp_args.mode}")
    print(f"{'Model Name':25}: {cfg.exp_args.model_name}")
    print(f"{'Checkpoint Path':25}: {cfg.exp_args.resume_ckpt_dir}")
    print(f"{'Image Restoration Sample Steps':25}: {cfg.exp_args.inf_sample_step}")
    print("------------- Prompter Args -------------")
    for k, v in cfg.prompter_args.items():
        print(f"{k:25}: {v}")
    print("----------------- VLM Args --------------")
    for k, v in cfg.vlm_args.items():
        print(f"{k:25}: {v}")
    print("=" * 80)
    
    inf_time=[]
    inf_time_modules={'img_restoration_module':[], 'text_spotting_module':[]}
    
    # print model param info 
    tot_model_params=0
    for model_name, model in models.items():
        if isinstance(model, nn.Module):
            num_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"{model_name:25}: {num_train_params/1e6:.2f}M trainable parameters")
            
            tot_params = sum(p.numel() for p in model.parameters())
            tot_model_params += tot_params
            print(f"{model_name:25}: {tot_params/1e6:.2f}M total parameters")
    print(f"{'Total Model Params':25}: {tot_model_params/1e6:.2f}M")
    print("=" * 80)
    
    unet = sum(p.numel() for p in models['cldm'].unet.parameters()) / 1e6
    vae = sum(p.numel() for p in models['cldm'].vae.parameters())   / 1e6
    clip = sum(p.numel() for p in models['cldm'].clip.parameters()) / 1e6
    controlnet = sum(p.numel() for p in models['cldm'].controlnet.parameters()) / 1e6
    print(f"{'UNet Params':25}: {unet:.2f}M")
    print(f"{'VAE Params':25}: {vae:.2f}M")
    print(f"{'CLIP Params':25}: {clip:.2f}M")
    print(f"{'ControlNet Params':25}: {controlnet:.2f}M")
    print(f"{'Total CLDM Params':25}: {unet + vae + clip + controlnet:.2f}M")
    print("=" * 80)
    
    # # eval for 50 images 
    # num_eval_img=50
    # gt_imgs_path = gt_imgs_path[:num_eval_img] if len(gt_imgs_path) > num_eval_img else gt_imgs_path
    # lq_imgs_path = lq_imgs_path[:num_eval_img] if len(lq_imgs_path) > num_eval_img else lq_imgs_path
    # len_val_ds = len(gt_imgs_path)
    # print(f"Total validation images: {len_val_ds}")
    # print(f"Total validation images: {len(gt_imgs_path)}")
    

    for val_batch_idx, (gt_img_path, lq_img_path) in enumerate(tqdm(zip(gt_imgs_path, lq_imgs_path), desc='val', total=len(gt_imgs_path))):
        
        
        gt_id = gt_img_path.split('/')[-1].split('.')[0]
        lq_id = lq_img_path.split('/')[-1].split('.')[0]
        assert gt_id == lq_id, f"gt_img_path: {gt_img_path}, lq_img_path: {lq_img_path} do not match"
        
        # eval only a subset of val img ids
        if (lq_id not in cfg.dataset.val_img_id) and (len(cfg.dataset.val_img_id) != 0):
            continue 
        
        # print exp ifo
        print('-------------------------------------------------')
        print(f' {val_data_name} - {lq_id} - using {cfg.prompter_args.text_cond_prompt}prompt') 
        
        
        gt_img = Image.open(gt_img_path)     # size: 512
        lq_img = Image.open(lq_img_path)     # size: 128
        
        val_gt = preprocess_gt(gt_img).unsqueeze(0).to(device)  # 1 3 512 512
        val_lq = preprocess_lq(lq_img).unsqueeze(0).to(device)  # 1 3 512 512
        val_bs, _, val_H, val_W = val_gt.shape
        
        
        # load gt annotation
        val_gt_text = val_gt_json[gt_id]['texts']
        val_gt_text_enc = val_gt_json[gt_id]['text_encs']
        val_gt_bbox = val_gt_json[gt_id]['boxes']
        val_gt_poly = val_gt_json[gt_id]['polys']
        val_gt_prompt = val_gt_json[gt_id]['gtprompts']
        
        
        # gt prompt 
        if cfg.prompter_args.text_cond_prompt == 'gt':
            texts = [f'"{t}"' for t in val_gt_text]
            if cfg.prompter_args.prompt_style == 'CAPTION':
                # val_init_prompt = [f'The image features the texts {", ".join(texts)} that appear clearly on signs, boards, buildings, or other objects.']
                val_init_prompt = f"A realistic scene where the texts {', '.join(texts) } appear clearly on signs, boards, buildings, or other objects."
            elif cfg.prompter_args.prompt_style == 'TAG':
                val_init_prompt = [f"{', '.join(texts)}"]
                
        # text spotting module prompt
        elif cfg.prompter_args.text_cond_prompt == 'pred_tsm':
            val_init_prompt = ['']
            
        # vlm prompt 
        elif cfg.prompter_args.text_cond_prompt == 'pred_vlm':
            val_init_prompt = [val_vlm_cap]
            
        # null prompt 
        elif cfg.prompter_args.text_cond_prompt == 'null':
            val_init_prompt = ['']
        
        
        
        
        
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        
        
        # inference 
        with torch.no_grad():
            val_clean = models['swinir'](val_lq)   
            val_cond = pure_cldm.prepare_condition(val_clean, val_init_prompt)
            
            M=1
            pure_noise = torch.randn((1, 4, 64, 64), generator=gen, device=device, dtype=torch.float32)
            models['testr'].test_score_threshold = 0.5   
            ts_model = models['testr']
            
            # precomputed vlm caption anns(qwen, llava)
            if cfg.prompter_args.use_llava_prompt:
                print('Using precomputed LLAVA prompt')
                vlm_caption_dir = cfg.prompter_args.llava_prompt_dir 
                caption_anns = json.load(open(vlm_caption_dir, 'r'))
            elif cfg.prompter_args.use_qwen_prompt:
                print('Using precomputed QWENVL prompt')
                vlm_caption_dir = cfg.prompter_args.qwen_prompt_dir 
                caption_anns = json.load(open(vlm_caption_dir, 'r'))
            else:
                caption_anns={}

            # sampling
            val_z, val_ts_result, val_vlm_result = sampler.val_sample(    
                model=models['cldm'],
                device=device,
                steps=cfg.exp_args.inf_sample_step,
                x_size=(val_bs, 4, int(val_H/8), int(val_W/8)),
                cond=val_cond,
                uncond=None,
                cfg_scale=1.0,
                x_T = pure_noise,
                progress=accelerator.is_main_process,
                cfg=cfg, 
                pure_cldm=pure_cldm,
                ts_model = ts_model,
                val_gt_text = val_gt_text,
                vlm_model=vlm_model,
                vlm_processor=vlm_processor,
                lq_img = val_lq,
                cleaned_img = val_clean,
                inf_time_modules=inf_time_modules,
                vis_args = cfg.vis_args,
                val_gt=val_gt,
                img_id = lq_id,
                caption_anns=caption_anns,
                init_prompt=val_init_prompt
            )
            
            
            # Now convert the list of strings to image
            # img_of_pred_text = text_to_image(lines)
            restored_img = torch.clamp((pure_cldm.vae_decode(val_z) + 1) / 2, min=0, max=1)   # 1 3 512 512
            save_image(restored_img, './vis_res.jpg')
            
            
            end.record()
            torch.cuda.synchronize()
            inf_time.append(start.elapsed_time(end) / 1000)  # in seconds
            
            inf_time_avg = np.mean(inf_time)
            print(f'len inf_time: {len(inf_time)}')
            # print('inf time: ', inf_time)
            print('avg inf time: ', inf_time_avg)
            print('-'*30)
            
            img_module_avg = np.mean(inf_time_modules['img_restoration_module']) / 1000
            ts_module_avg = np.mean(inf_time_modules['text_spotting_module']) / 1000
            print(f'img_restoration_module avg time: {img_module_avg:.4f} seconds')
            print(f'text_spotting_module avg time: {ts_module_avg:.4f} seconds')
            print('-'*30)
            
            

            # Save only the restored image
            res_save_path = f'{cfg.exp_args.save_output_dir}/{cfg.dataset.val_dataset_name}/{exp_name}/final_restored_img'
            os.makedirs(res_save_path, exist_ok=True)
            save_image(restored_img, f'{res_save_path}/{lq_id}.png')
            

            
            


            # ---------------------------------------
            #       image metric calculation
            # ---------------------------------------

            # restored pil img -> tensor 
            val_res_pt = restored_img       # 1 3 512 512 [0,1]
            val_res_pt = val_res_pt.to(device=accelerator.device, dtype=torch.float32).clamp(0.0, 1.0)   # 1 3 512 512 
            
            # gt pil img -> tensor 
            val_hq_pt = (val_gt + 1.0) / 2.0
            val_hq_pt = val_hq_pt.to(device=accelerator.device, dtype=torch.float32).clamp(0.0, 1.0)   # 1 3 512 512 
            
            # lq pil img -> tensor 
            val_lq_pt = val_lq
            val_lq_pt = val_lq_pt.to(device=accelerator.device, dtype=torch.float32).clamp(0.0, 1.0)   # 1 3 512 512 




            # ----------------------------------------------
            #   Eval on full image
            # ----------------------------------------------
            
            full_metrics = {
                'psnr': torch.mean(metric_psnr(val_res_pt, val_hq_pt)).item(),
                'ssim': torch.mean(metric_ssim(val_res_pt, val_hq_pt)).item(),
                'lpips': torch.mean(metric_lpips(val_res_pt, val_hq_pt)).item(),
                'dists': torch.mean(metric_dists(val_res_pt, val_hq_pt)).item(),
                'niqe': torch.mean(metric_niqe(val_res_pt, val_hq_pt)).item(),
                'musiq': torch.mean(metric_musiq(val_res_pt, val_hq_pt)).item(),
                'maniqa': torch.mean(metric_maniqa(val_res_pt, val_hq_pt)).item(),
                'clipiqa': torch.mean(metric_clipiqa(val_res_pt, val_hq_pt)).item()
            }
            for k, v in full_metrics.items():
                metrics[f'{val_data_name}_full_{k}'].append(v)

            # Min–max normalization
            val_res_pt_norm = (val_res_pt - val_res_pt.min()) / (val_res_pt.max() - val_res_pt.min() + 1e-8)
            val_hq_pt_norm = (val_hq_pt - val_hq_pt.min()) / (val_hq_pt.max() - val_hq_pt.min() + 1e-8)

            full_norm_metrics = {
                'psnr': torch.mean(metric_psnr(val_res_pt_norm, val_hq_pt_norm)).item(),
                'ssim': torch.mean(metric_ssim(val_res_pt_norm, val_hq_pt_norm)).item(),
                'lpips': torch.mean(metric_lpips(val_res_pt_norm, val_hq_pt_norm)).item(),
                'dists': torch.mean(metric_dists(val_res_pt_norm, val_hq_pt_norm)).item(),
                'niqe': torch.mean(metric_niqe(val_res_pt_norm, val_hq_pt_norm)).item(),
                'musiq': torch.mean(metric_musiq(val_res_pt_norm, val_hq_pt_norm)).item(),
                'maniqa': torch.mean(metric_maniqa(val_res_pt_norm, val_hq_pt_norm)).item(),
                'clipiqa': torch.mean(metric_clipiqa(val_res_pt_norm, val_hq_pt_norm)).item()
            }
            for k, v in full_norm_metrics.items():
                metrics[f'{val_data_name}_full_norm_{k}'].append(v)





            # ----------------------------------------------
            #   Eval on bbox cropped text regions
            # ----------------------------------------------
            bbox_metrics = {k: [] for k in ['crop_psnr','crop_ssim','crop_lpips','crop_dists', 'crop_niqe','crop_musiq','crop_maniqa','crop_clipiqa']}
            bbox_metrics_norm = {k: [] for k in ['crop_norm_psnr','crop_norm_ssim','crop_norm_lpips','crop_norm_dists', 'crop_norm_niqe','crop_norm_musiq','crop_norm_maniqa','crop_norm_clipiqa']}

            # Define a dictionary of metric functions
            metric_fn_dict = {
                'psnr': metric_psnr,
                'ssim': metric_ssim,
                'lpips': metric_lpips,
                'dists': metric_dists,
                'niqe': metric_niqe,
                'musiq': metric_musiq,
                'maniqa': metric_maniqa,
                'clipiqa': metric_clipiqa
            }

            MIN_SAFE_SIZE = 96
            val_bbox = val_gt_bbox
            for bbox in val_bbox:
                x1, y1, x2, y2 = map(int, bbox)
                res_crop = val_res_pt[:, :, y1:y2, x1:x2]
                hq_crop = val_hq_pt[:, :, y1:y2, x1:x2]

                Hc, Wc = res_crop.shape[-2:]
                if Hc < MIN_SAFE_SIZE or Wc < MIN_SAFE_SIZE:
                    crop_scale = max(MIN_SAFE_SIZE / Hc, MIN_SAFE_SIZE / Wc)
                    new_h, new_w = int(round(Hc * crop_scale)), int(round(Wc * crop_scale))
                    res_crop = F.interpolate(res_crop, size=(new_h, new_w), mode='bilinear', align_corners=False)
                    hq_crop  = F.interpolate(hq_crop, size=(new_h, new_w), mode='bilinear', align_corners=False)

                # Original metrics
                for k in bbox_metrics.keys():
                    metric_name = k.replace('crop_', '')
                    metric_fn = metric_fn_dict[metric_name]
                    bbox_metrics[k].append(torch.mean(metric_fn(res_crop, hq_crop)).item())

                # Normalized metrics
                res_crop_norm = (res_crop - res_crop.min()) / (res_crop.max() - res_crop.min() + 1e-8)
                hq_crop_norm = (hq_crop - hq_crop.min()) / (hq_crop.max() - hq_crop.min() + 1e-8)
                for k in bbox_metrics_norm.keys():
                    metric_name = k.replace('crop_norm_', '')
                    metric_fn = metric_fn_dict[metric_name]
                    bbox_metrics_norm[k].append(torch.mean(metric_fn(res_crop_norm, hq_crop_norm)).item())

            # Average metrics across bounding boxes
            for key, vals in bbox_metrics.items():
                metrics[f'{val_data_name}_{key}'].append(np.mean(vals))
            for key, vals in bbox_metrics_norm.items():
                metrics[f'{val_data_name}_{key}'].append(np.mean(vals))



            # ----------------------------------------------
            # Save image-level metrics to a text file 
            # ----------------------------------------------
            val_img_metric_save_path = f'{cfg.exp_args.save_output_dir}/{cfg.dataset.val_dataset_name}/{exp_name}/final_img_metric'
            os.makedirs(val_img_metric_save_path, exist_ok=True)
            save_file = f'{val_img_metric_save_path}/{lq_id}.txt'

            with open(save_file, "w") as f:
                f.write("\n" + "="*100 + "\n")
                f.write(f"Metrics for image: {lq_id}\n")
                # f.write(f"CFG guidance scale: {cfg.data.val.guidance_scale}\n")
                f.write(f"Using {cfg.prompter_args.text_cond_prompt}\n")
                f.write("="*100 + "\n")
                f.write(f"{'Metric':<10} | {'Full':>10} | {'Full (Norm)':>14} | {'Crop (Avg)':>12} | {'Crop Norm (Avg)':>16}\n")
                f.write("-"*100 + "\n")

                metrics_order = ['psnr','ssim','lpips','dists', 'niqe','musiq','maniqa','clipiqa']
                for m in metrics_order:
                    full_val = full_metrics[m]
                    full_norm_val = full_norm_metrics[m]
                    crop_val = np.mean(bbox_metrics[f'crop_{m}']) if f'crop_{m}' in bbox_metrics else 0.0
                    crop_norm_val = np.mean(bbox_metrics_norm[f'crop_norm_{m}']) if f'crop_norm_{m}' in bbox_metrics_norm else 0.0
                    f.write(f"{m.upper():<10} | {full_val:>10.4f} | {full_norm_val:>14.4f} | {crop_val:>12.4f} | {crop_norm_val:>16.4f}\n")
                f.write("="*100 + "\n")




            
            
            
            
            # prepare visualization
            val_save_path = f'{cfg.exp_args.save_output_dir}/{cfg.dataset.val_dataset_name}/{exp_name}/final_result'
            os.makedirs(val_save_path, exist_ok=True)
            
            # # lq 
            # val_lq_img = val_lq
            # val_lq_img = (val_lq_img + 1.0) / 2.0
            # gt 
            val_gt_img = val_gt
            val_gt_img = (val_gt_img + 1.0) / 2.0
            # restored
            val_res_img = restored_img.squeeze(dim=0).permute(1,2,0).cpu().detach().numpy()*255.0
            val_res_img = val_res_img.astype(np.uint8)

            # preprocess
            img_lq = val_lq.detach().permute(0,2,3,1).cpu().numpy() # b h w c
            img_gt = val_gt.detach().permute(0,2,3,1).cpu().numpy()

            vis_lq = img_lq[0] # h w c 
            # vis_lq = (vis_lq + 1.0)/2.0 * 255.0
            vis_lq = vis_lq * 255.0
            vis_lq = vis_lq.astype(np.uint8)
            vis_lq = vis_lq.copy()
            

            vis_gt = img_gt[0] # h w c
            vis_gt = (vis_gt + 1.0)/2.0 * 255.0
            vis_gt = vis_gt.astype(np.uint8)
            vis_gt2 = vis_gt.copy()
            
            
            if cfg.ocr_args.vis_ocr:    
                # prepare ocr visualization
                val_ocr_save_path = f'{cfg.exp_args.save_output_dir}/{cfg.dataset.val_dataset_name}/{exp_name}/final_ocr_result'
                os.makedirs(val_ocr_save_path, exist_ok=True)
                
                
                print('== logging val ocr results ===')
                print(f'- Evaluating {cfg.dataset.val_dataset_name} - {lq_id}')
                
                
                val_ocr_result = val_ts_result
                
                
                # ------------------ overlay gt ocr ------------------
                vis_gt = vis_gt.copy()
                gt_polys = val_gt_poly           # b 16 2
                gt_texts = val_gt_text
                for vis_img_idx in range(len(gt_polys)):
                    gt_poly = gt_polys[vis_img_idx] * 512.0   # 16 2       
                    gt_poly = gt_poly.astype(np.int32)
                    gt_txt = gt_texts[vis_img_idx]
                    cv2.polylines(vis_gt, [gt_poly], isClosed=True, color=(0,255,0), thickness=2)
                    cv2.putText(vis_gt, gt_txt, (gt_poly[0][0], gt_poly[0][1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
                # ------------------ overlay gt ocr ------------------
                
                
                vis_result = cv2.hconcat([vis_gt, vis_lq])
                # visualize ocr results per denoising timestep
                for ocr_res in val_ocr_result:
                    timeiter, ocr_res = next(iter(ocr_res.items()))
                    timeiter_int = int(timeiter.split('_')[-1])
                    
                    # ------------------ overlay pred ocr ------------------
                    vis_pred = vis_lq.copy()
                    vis_polys = ocr_res.polygons.view(-1,16,2)  # b 16 2
                    vis_recs = ocr_res.recs                     # b 25
                    for vis_img_idx in range(len(vis_polys)):
                        pred_poly = vis_polys[vis_img_idx]   # 16 2
                        pred_poly = np.array(pred_poly.detach().cpu()).astype(np.int32)         
                        pred_rec = vis_recs[vis_img_idx]     # 25
                        pred_txt = decode(pred_rec.tolist())
                        cv2.polylines(vis_pred, [pred_poly], isClosed=True, color=(0,255,0), thickness=2)
                        cv2.putText(vis_pred, pred_txt, (pred_poly[0][0], pred_poly[0][1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
                    h, w, _ = vis_pred.shape
                    cv2.putText(vis_pred, str(timeiter_int), (w-50, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
                    # ------------------ overlay pred ocr ------------------
                    
                    vis_result = cv2.hconcat([vis_result, vis_pred])
                cv2.imwrite(f'{val_ocr_save_path}/{lq_id}.jpg', vis_result[:,:,::-1])
                
                # save w/ restored results
                vis_result = cv2.hconcat([vis_lq, val_res_img, vis_gt2, vis_pred, vis_gt])
                cv2.imwrite(f'{val_save_path}/{lq_id}.jpg', vis_result[:,:,::-1])
            
            else:
                ## -------------------- visualize only restored results -------------------- 
                vis_result = cv2.hconcat([vis_lq, val_res_img, vis_gt2])
                cv2.imwrite(f'{val_save_path}/{lq_id}.jpg', vis_result[:,:,::-1])
            

            

    # --------------------------------------------------
    #       Full image metric calculation
    # --------------------------------------------------
    full_tot_val_psnr = np.array(metrics[f'{val_data_name}_full_psnr']).mean()
    full_tot_val_ssim = np.array(metrics[f'{val_data_name}_full_ssim']).mean()
    full_tot_val_lpips = np.array(metrics[f'{val_data_name}_full_lpips']).mean()
    full_tot_val_dists = np.array(metrics[f'{val_data_name}_full_dists']).mean()
    full_tot_val_niqe = np.array(metrics[f'{val_data_name}_full_niqe']).mean()
    full_tot_val_musiq = np.array(metrics[f'{val_data_name}_full_musiq']).mean()
    full_tot_val_maniqa = np.array(metrics[f'{val_data_name}_full_maniqa']).mean()
    full_tot_val_clipiqa = np.array(metrics[f'{val_data_name}_full_clipiqa']).mean()
    
    # min max normalized metric calculation
    full_norm_tot_val_psnr = np.array(metrics[f'{val_data_name}_full_norm_psnr']).mean()
    full_norm_tot_val_ssim = np.array(metrics[f'{val_data_name}_full_norm_ssim']).mean()
    full_norm_tot_val_lpips = np.array(metrics[f'{val_data_name}_full_norm_lpips']).mean()
    full_norm_tot_val_dists = np.array(metrics[f'{val_data_name}_full_norm_dists']).mean()
    full_norm_tot_val_niqe = np.array(metrics[f'{val_data_name}_full_norm_niqe']).mean()
    full_norm_tot_val_musiq = np.array(metrics[f'{val_data_name}_full_norm_musiq']).mean()
    full_norm_tot_val_maniqa = np.array(metrics[f'{val_data_name}_full_norm_maniqa']).mean()
    full_norm_tot_val_clipiqa = np.array(metrics[f'{val_data_name}_full_norm_clipiqa']).mean()



    # --------------------------------------------------
    #       Cropped image metric calculation
    # --------------------------------------------------
    crop_tot_val_psnr = np.array(metrics[f'{val_data_name}_crop_psnr']).mean()
    crop_tot_val_ssim = np.array(metrics[f'{val_data_name}_crop_ssim']).mean()
    crop_tot_val_lpips = np.array(metrics[f'{val_data_name}_crop_lpips']).mean()
    crop_tot_val_dists = np.array(metrics[f'{val_data_name}_crop_dists']).mean()
    crop_tot_val_niqe = np.array(metrics[f'{val_data_name}_crop_niqe']).mean()
    crop_tot_val_musiq = np.array(metrics[f'{val_data_name}_crop_musiq']).mean()
    crop_tot_val_maniqa = np.array(metrics[f'{val_data_name}_crop_maniqa']).mean()
    crop_tot_val_clipiqa = np.array(metrics[f'{val_data_name}_crop_clipiqa']).mean()
    
    # min max normalized metric calculation
    crop_norm_tot_val_psnr = np.array(metrics[f'{val_data_name}_crop_norm_psnr']).mean()
    crop_norm_tot_val_ssim = np.array(metrics[f'{val_data_name}_crop_norm_ssim']).mean()
    crop_norm_tot_val_lpips = np.array(metrics[f'{val_data_name}_crop_norm_lpips']).mean()
    crop_norm_tot_val_dists = np.array(metrics[f'{val_data_name}_crop_norm_dists']).mean()
    crop_norm_tot_val_niqe = np.array(metrics[f'{val_data_name}_crop_norm_niqe']).mean()
    crop_norm_tot_val_musiq = np.array(metrics[f'{val_data_name}_crop_norm_musiq']).mean()
    crop_norm_tot_val_maniqa = np.array(metrics[f'{val_data_name}_crop_norm_maniqa']).mean()
    crop_norm_tot_val_clipiqa = np.array(metrics[f'{val_data_name}_crop_norm_clipiqa']).mean()


    # -------------------------------------------------------------------------
    # Print and log combined FULL + CROP evaluation results
    # -------------------------------------------------------------------------
    if accelerator.is_main_process:
        output_lines = []
        output_lines.append("\n" + "="*100)
        output_lines.append(f"Validation Results for '{val_data_name}' Dataset")
        output_lines.append("="*100)
        output_lines.append(f"{'Metric':<10} | {'Full':>10} | {'Full (Norm)':>14} | {'Crop':>10} | {'Crop (Norm)':>14}")
        output_lines.append("-"*100)
        output_lines.append(f"{'PSNR':<10} | {full_tot_val_psnr:>10.4f} | {full_norm_tot_val_psnr:>14.4f} | {crop_tot_val_psnr:>10.4f} | {crop_norm_tot_val_psnr:>14.4f}")
        output_lines.append(f"{'SSIM':<10} | {full_tot_val_ssim:>10.4f} | {full_norm_tot_val_ssim:>14.4f} | {crop_tot_val_ssim:>10.4f} | {crop_norm_tot_val_ssim:>14.4f}")
        output_lines.append(f"{'LPIPS':<10} | {full_tot_val_lpips:>10.4f} | {full_norm_tot_val_lpips:>14.4f} | {crop_tot_val_lpips:>10.4f} | {crop_norm_tot_val_lpips:>14.4f}")
        output_lines.append(f"{'DISTS':<10} | {full_tot_val_dists:>10.4f} | {full_norm_tot_val_dists:>14.4f} | {crop_tot_val_dists:>10.4f} | {crop_norm_tot_val_dists:>14.4f}")
        output_lines.append(f"{'NIQE':<10} | {full_tot_val_niqe:>10.4f} | {full_norm_tot_val_niqe:>14.4f} | {crop_tot_val_niqe:>10.4f} | {crop_norm_tot_val_niqe:>14.4f}")
        output_lines.append(f"{'MUSIQ':<10} | {full_tot_val_musiq:>10.4f} | {full_norm_tot_val_musiq:>14.4f} | {crop_tot_val_musiq:>10.4f} | {crop_norm_tot_val_musiq:>14.4f}")
        output_lines.append(f"{'MANIQA':<10} | {full_tot_val_maniqa:>10.4f} | {full_norm_tot_val_maniqa:>14.4f} | {crop_tot_val_maniqa:>10.4f} | {crop_norm_tot_val_maniqa:>14.4f}")
        output_lines.append(f"{'CLIPIQA':<10} | {full_tot_val_clipiqa:>10.4f} | {full_norm_tot_val_clipiqa:>14.4f} | {crop_tot_val_clipiqa:>10.4f} | {crop_norm_tot_val_clipiqa:>14.4f}")
        output_lines.append("="*100 + "\n")

        # Print to console
        for line in output_lines:
            print(line)

        # Save to text file
        val_metric_save_path = f'{cfg.exp_args.save_output_dir}/{val_data_name}/{exp_name}'
        os.makedirs(val_metric_save_path, exist_ok=True)
        save_path = f"{val_metric_save_path}/final_{val_data_name}_metric.txt"
        with open(save_path, "w") as f:
            for line in output_lines:
                f.write(line + "\n")

        # ---------------------------------------------------------------------
        # Log to WandB
        # ---------------------------------------------------------------------
        if cfg.log_args.log_tool == 'wandb':
            wandb.log({
                # --- Full Image ---
                f'val_metric_{val_data_name}_full/psnr': full_tot_val_psnr,
                f'val_metric_{val_data_name}_full/ssim': full_tot_val_ssim,
                f'val_metric_{val_data_name}_full/lpips': full_tot_val_lpips,
                f'val_metric_{val_data_name}_full/dists': full_tot_val_dists,
                f'val_metric_{val_data_name}_full/niqe': full_tot_val_niqe,
                f'val_metric_{val_data_name}_full/musiq': full_tot_val_musiq,
                f'val_metric_{val_data_name}_full/maniqa': full_tot_val_maniqa,
                f'val_metric_{val_data_name}_full/clipiqa': full_tot_val_clipiqa,

                f'val_metric_{val_data_name}_full_norm/psnr': full_norm_tot_val_psnr,
                f'val_metric_{val_data_name}_full_norm/ssim': full_norm_tot_val_ssim,
                f'val_metric_{val_data_name}_full_norm/lpips': full_norm_tot_val_lpips,
                f'val_metric_{val_data_name}_full_norm/dists': full_norm_tot_val_dists,
                f'val_metric_{val_data_name}_full_norm/niqe': full_norm_tot_val_niqe,
                f'val_metric_{val_data_name}_full_norm/musiq': full_norm_tot_val_musiq,
                f'val_metric_{val_data_name}_full_norm/maniqa': full_norm_tot_val_maniqa,
                f'val_metric_{val_data_name}_full_norm/clipiqa': full_norm_tot_val_clipiqa,

                # --- Cropped Region ---
                f'val_metric_{val_data_name}_crop/psnr': crop_tot_val_psnr,
                f'val_metric_{val_data_name}_crop/ssim': crop_tot_val_ssim,
                f'val_metric_{val_data_name}_crop/lpips': crop_tot_val_lpips,
                f'val_metric_{val_data_name}_crop/dists': crop_tot_val_dists,
                f'val_metric_{val_data_name}_crop/niqe': crop_tot_val_niqe,
                f'val_metric_{val_data_name}_crop/musiq': crop_tot_val_musiq,
                f'val_metric_{val_data_name}_crop/maniqa': crop_tot_val_maniqa,
                f'val_metric_{val_data_name}_crop/clipiqa': crop_tot_val_clipiqa,

                f'val_metric_{val_data_name}_crop_norm/psnr': crop_norm_tot_val_psnr,
                f'val_metric_{val_data_name}_crop_norm/ssim': crop_norm_tot_val_ssim,
                f'val_metric_{val_data_name}_crop_norm/lpips': crop_norm_tot_val_lpips,
                f'val_metric_{val_data_name}_crop_norm/dists': crop_norm_tot_val_dists,
                f'val_metric_{val_data_name}_crop_norm/niqe': crop_norm_tot_val_niqe,
                f'val_metric_{val_data_name}_crop_norm/musiq': crop_norm_tot_val_musiq,
                f'val_metric_{val_data_name}_crop_norm/maniqa': crop_norm_tot_val_maniqa,
                f'val_metric_{val_data_name}_crop_norm/clipiqa': crop_norm_tot_val_clipiqa,
            })


    print(f"Total validation images: {len_val_ds}")
    print(f"Total validation time: {np.sum(inf_time)} seconds")
    print(f"Average validation time: {inf_time_avg} seconds")
    print(f'Average image restoration module time: {img_module_avg} s')
    print(f'Average text spotting module time: {ts_module_avg} s')
    
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument('--config_testr', type=str)
    args = parser.parse_args()
    main(args)