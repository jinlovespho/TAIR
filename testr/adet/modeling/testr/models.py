import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from testr.adet.layers.deformable_transformer import DeformableTransformer

from testr.adet.layers.pos_encoding import PositionalEncoding1D
from testr.adet.utils.misc import NestedTensor, inverse_sigmoid_offset, nested_tensor_from_tensor_list, sigmoid_offset
from testr.adet.layers.pos_encoding import PositionalEncoding2D


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k)
                                    for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

class TESTR(nn.Module):
    """
    Same as :class:`detectron2.modeling.ProposalNetwork`.
    Use one stage detector and a second stage for instance-wise prediction.
    """
    def __init__(self, cfg):
        super().__init__()
        self.device = torch.device(cfg.MODEL.DEVICE)

        # fmt: off
        self.d_model                 = cfg.MODEL.TRANSFORMER.HIDDEN_DIM
        self.nhead                   = cfg.MODEL.TRANSFORMER.NHEADS
        self.num_encoder_layers      = cfg.MODEL.TRANSFORMER.ENC_LAYERS
        self.num_decoder_layers      = cfg.MODEL.TRANSFORMER.DEC_LAYERS
        self.dim_feedforward         = cfg.MODEL.TRANSFORMER.DIM_FEEDFORWARD
        self.dropout                 = cfg.MODEL.TRANSFORMER.DROPOUT
        self.activation              = "relu"
        self.return_intermediate_dec = True
        self.num_feature_levels      = cfg.MODEL.TRANSFORMER.NUM_FEATURE_LEVELS
        self.dec_n_points            = cfg.MODEL.TRANSFORMER.ENC_N_POINTS
        self.enc_n_points            = cfg.MODEL.TRANSFORMER.DEC_N_POINTS
        self.num_proposals           = cfg.MODEL.TRANSFORMER.NUM_QUERIES
        self.pos_embed_scale         = cfg.MODEL.TRANSFORMER.POSITION_EMBEDDING_SCALE
        self.num_ctrl_points         = cfg.MODEL.TRANSFORMER.NUM_CTRL_POINTS
        self.num_classes             = 1
        self.max_text_len            = cfg.MODEL.TRANSFORMER.NUM_CHARS
        self.voc_size                = cfg.MODEL.TRANSFORMER.VOC_SIZE
        self.sigmoid_offset          = not cfg.MODEL.TRANSFORMER.USE_POLYGON

        self.text_pos_embed   = PositionalEncoding1D(self.d_model, normalize=True, scale=self.pos_embed_scale)
        # fmt: on
        
        self.transformer = DeformableTransformer(
            d_model=self.d_model, nhead=self.nhead, num_encoder_layers=self.num_encoder_layers,
            num_decoder_layers=self.num_decoder_layers, dim_feedforward=self.dim_feedforward,
            dropout=self.dropout, activation=self.activation, return_intermediate_dec=self.return_intermediate_dec,
            num_feature_levels=self.num_feature_levels, dec_n_points=self.dec_n_points, 
            enc_n_points=self.enc_n_points, num_proposals=self.num_proposals,
        )
        self.ctrl_point_class = nn.Linear(self.d_model, self.num_classes)
        self.ctrl_point_coord = MLP(self.d_model, self.d_model, 2, 3)
        self.bbox_coord = MLP(self.d_model, self.d_model, 4, 3)
        self.bbox_class = nn.Linear(self.d_model, self.num_classes)
        self.text_class = nn.Linear(self.d_model, self.voc_size + 1)

        # shared prior between instances (objects)
        self.ctrl_point_embed = nn.Embedding(self.num_ctrl_points, self.d_model)
        self.text_embed = nn.Embedding(self.max_text_len, self.d_model)

        num_channels = [1280, 1280, 640, 320]
        self.diff_feat_proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(num_channels[i], self.d_model, kernel_size=1),     # 1x1 projection
                nn.GroupNorm(32, self.d_model),
                nn.GELU(),

                nn.Conv2d(self.d_model, self.d_model, kernel_size=3, padding=1),  # 3x3 conv
                nn.GroupNorm(32, self.d_model),
                nn.GELU(),
            )
            for i in range(len(num_channels))
        ])

        self.aux_loss = cfg.MODEL.TRANSFORMER.AUX_LOSS

        prior_prob = 0.01
        bias_value = -np.log((1 - prior_prob) / prior_prob)
        self.ctrl_point_class.bias.data = torch.ones(self.num_classes) * bias_value
        self.bbox_class.bias.data = torch.ones(self.num_classes) * bias_value
        nn.init.constant_(self.ctrl_point_coord.layers[-1].weight.data, 0)
        nn.init.constant_(self.ctrl_point_coord.layers[-1].bias.data, 0)
        for proj in self.diff_feat_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

        num_pred = self.num_decoder_layers
        self.ctrl_point_class = nn.ModuleList(
            [self.ctrl_point_class for _ in range(num_pred)])
        self.ctrl_point_coord = nn.ModuleList(
            [self.ctrl_point_coord for _ in range(num_pred)])
        self.transformer.decoder.bbox_embed = None

        nn.init.constant_(self.bbox_coord.layers[-1].bias.data[2:], 0.0)
        self.transformer.bbox_class_embed = self.bbox_class
        self.transformer.bbox_embed = self.bbox_coord

        self.to(self.device)
        self.pos_enc_2d= PositionalEncoding2D(128, normalize=True)


    def forward(self, samples):
        
        extracted_feats = samples
        pos = [self.pos_enc_2d(x) for x in extracted_feats]
        
        
        
        # # quan_min = 0.1
        # # quan_max = 0.9 
        
        # quan_min = 0.2
        # quan_max = 0.8 
        
        
        # # quan_min = 0.4
        # # quan_max = 0.6 
        
        # # quan_min = 0.3
        # # quan_max = 0.7 
        
        # # quan_min = 0.0
        # # quan_max = 0.8 
        
        # # quan_min = 0.2
        # # quan_max = 1.0 
        
                
        # # clamp feat values 
        # feat_min = extracted_feats[0].quantile(quan_min)
        # feat_max = extracted_feats[0].quantile(quan_max)
        # # extracted_feats[0] = torch.clamp(extracted_feats[0], feat_min, feat_max)    # 1 c h w  
        # extracted_feats[0] = torch.clip(extracted_feats[0], feat_min, feat_max)    # 1 c h w  
        # for i in range(1, len(extracted_feats)):
        #     # clamp feat values 
        #     feat_min = extracted_feats[i].quantile(quan_min)
        #     feat_max = extracted_feats[i].quantile(quan_max)
        #     # extracted_feats[i] = torch.clamp(extracted_feats[i], feat_min, feat_max)    # 1 c h w 
        #     extracted_feats[i] = torch.clip(extracted_feats[i], feat_min, feat_max)    # 1 c h w 
            

        srcs = []
        masks = []
        for l, feat in enumerate(extracted_feats):
            b, _, feat_H, feat_W = feat.shape
            srcs.append(self.diff_feat_proj[l](feat))
            masks.append(torch.zeros(b, feat_H, feat_W).to(bool).to(feat.device))
        
    

        
        # from torchvision.utils import save_image 
        # import torch.nn.functional as F 
        
        
        # quan_min = 0.2
        # quan_max = 0.8 
        
        # print(f'Before Extracted feat0 min: ', extracted_feats[0].min())
        # print(f'Before Extracted feat0 max: ', extracted_feats[0].max())
        # print(f'Before Extracted feat0 mean: ', extracted_feats[0].mean())
        # print(f'Before Extracted feat0 median: ', extracted_feats[0].median())
        # print()
        
        # # clamp feat values 
        # feat_min = extracted_feats[0].quantile(quan_min)
        # feat_max = extracted_feats[0].quantile(quan_max)
        # extracted_feats[0] = torch.clamp(extracted_feats[0], feat_min, feat_max)    # 1 c h w 
        
        # print(f'After Extracted feat0 min: ', extracted_feats[0].min())
        # print(f'After Extracted feat0 max: ', extracted_feats[0].max())
        # print(f'After Extracted feat0 mean: ', extracted_feats[0].mean())
        # print(f'After Extracted feat0 median: ', extracted_feats[0].median())
        # print('-'*50)
        # print()
        
        # vis_feat = extracted_feats[0].mean(dim=1).unsqueeze(dim=1)  # 1 1 h w 
        # vis_feat = (vis_feat-vis_feat.min())/(vis_feat.max()-vis_feat.min())    # [0,1]
        # vis_feat = F.interpolate(vis_feat, (512,512), mode='bilinear', align_corners=False) # 1 1 512 512
        
        # vis0 = vis_feat
        
        # for i in range(1, len(extracted_feats)):
            
        #     print(f'Before Extracted feat{i} min: ', extracted_feats[i].min())
        #     print(f'Before Extracted feat{i} max: ', extracted_feats[i].max())
        #     print(f'Before Extracted feat{i} mean: ', extracted_feats[i].mean())
        #     print(f'Before Extracted feat{i} median: ', extracted_feats[i].median())
        #     print()
            
        #     # clamp feat values 
        #     feat_min = extracted_feats[i].quantile(quan_min)
        #     feat_max = extracted_feats[i].quantile(quan_max)
        #     extracted_feats[i] = torch.clamp(extracted_feats[i], feat_min, feat_max)    # 1 c h w 
            
        #     print(f'After Extracted feat{i} min: ', extracted_feats[i].min())
        #     print(f'After Extracted feat{i} max: ', extracted_feats[i].max())
        #     print(f'After Extracted feat{i} mean: ', extracted_feats[i].mean())
        #     print(f'After Extracted feat{i} median: ', extracted_feats[i].median())
        #     print('-'*50)
        #     print()
            
        #     vis_feat = extracted_feats[i].mean(dim=1).unsqueeze(dim=1)  # 1 1 h w 
        #     vis_feat = (vis_feat-vis_feat.min())/(vis_feat.max()-vis_feat.min())    # [0,1]
        #     vis_feat = F.interpolate(vis_feat, (512,512), mode='bilinear', align_corners=False) # 1 1 512 512
            
        #     vis0 = torch.concat([vis0, vis_feat], dim=3)
        # # save_image(vis0, f'./vis_feat_{quan_min}_{quan_max}.jpg')
        
    
    
        
        # srcs = []
        # masks = []
        # for l, feat in enumerate(extracted_feats):
        #     b, _, feat_H, feat_W = feat.shape
        #     srcs.append(self.diff_feat_proj[l](feat))
        #     masks.append(torch.zeros(b, feat_H, feat_W).to(bool).to(feat.device))
        
        
        
        # # # clamp feat values 
        # # feat_min = srcs[0].quantile(quan_min)
        # # feat_max = srcs[0].quantile(quan_max)
        # # srcs[0] = torch.clamp(srcs[0], feat_min, feat_max)    # 1 c h w 
        
        # vis_feat = srcs[0].mean(dim=1).unsqueeze(dim=1)  # 1 1 h w 
        # vis_feat = (vis_feat-vis_feat.min())/(vis_feat.max()-vis_feat.min())    # [0,1]
        # vis_feat = F.interpolate(vis_feat, (512,512), mode='bilinear', align_corners=False) # 1 1 512 512
        
        # vis1 = vis_feat
        
        # for i in range(1, len(srcs)):
            
        #     # # clamp feat values 
        #     # feat_min = srcs[i].quantile(quan_min)
        #     # feat_max = srcs[i].quantile(quan_max)
        #     # srcs[i] = torch.clamp(srcs[i], feat_min, feat_max)    # 1 c h w 
            
        #     vis_feat = srcs[i].mean(dim=1).unsqueeze(dim=1)  # 1 1 h w 
        #     vis_feat = (vis_feat-vis_feat.min())/(vis_feat.max()-vis_feat.min())    # [0,1]
        #     vis_feat = F.interpolate(vis_feat, (512,512), mode='bilinear', align_corners=False) # 1 1 512 512
            
        #     vis1 = torch.concat([vis1, vis_feat], dim=3)
        # # save_image(vis1, f'./vis_src_{quan_min}_{quan_max}.jpg')
        
        # # save both feat and src
        # vis = torch.concat([vis0, vis1], dim=2)
        # save_image(vis, f'./vis_{quan_min}_{quan_max}.jpg')
            


        '''
            (Pdb) extracted_feats[0].shape - torch.Size([1, 1280, 16, 16])
            (Pdb) extracted_feats[1].shape - torch.Size([1, 1280, 32, 32])
            (Pdb) extracted_feats[2].shape - torch.Size([1, 640, 64, 64])
            (Pdb) extracted_feats[3].shape - torch.Size([1, 320, 64, 64])
            
            after applying conv layer
            
            (Pdb) srcs[0].shape - torch.Size([1, 256, 16, 16])
            (Pdb) srcs[1].shape - torch.Size([1, 256, 32, 32])
            (Pdb) srcs[2].shape - torch.Size([1, 256, 64, 64])
            (Pdb) srcs[3].shape - torch.Size([1, 256, 64, 64])
        '''
        
        

        ctrl_point_embed = self.ctrl_point_embed.weight[None, ...].repeat(self.num_proposals, 1, 1)                     
        text_pos_embed = self.text_pos_embed(self.text_embed.weight)[None, ...].repeat(self.num_proposals, 1, 1)        
        text_embed = self.text_embed.weight[None, ...].repeat(self.num_proposals, 1, 1)                                 

        hs, hs_text, init_reference, inter_references, enc_outputs_class, enc_outputs_coord_unact, enc_box_ref_point = self.transformer(
            srcs, masks, pos, ctrl_point_embed, text_embed, text_pos_embed, text_mask=None)

        outputs_classes = []
        outputs_coords = []
        outputs_texts = []
        for lvl in range(hs.shape[0]):
            if lvl == 0:
                reference = init_reference
            else:
                reference = inter_references[lvl - 1]
            reference = inverse_sigmoid_offset(reference, offset=self.sigmoid_offset)
            outputs_class = self.ctrl_point_class[lvl](hs[lvl])
            tmp = self.ctrl_point_coord[lvl](hs[lvl])
            if reference.shape[-1] == 2:
                tmp += reference[:, :, None, :]
            else:
                assert reference.shape[-1] == 4
                tmp += reference[:, :, None, :2]
            outputs_texts.append(self.text_class(hs_text[lvl]))
            outputs_coord = sigmoid_offset(tmp, offset=self.sigmoid_offset)
            outputs_classes.append(outputs_class)
            outputs_coords.append(outputs_coord)

        # breakpoint()
        outputs_class = torch.stack(outputs_classes)    
        outputs_coord = torch.stack(outputs_coords)     
        outputs_text = torch.stack(outputs_texts)       

        out = {'pred_logits': outputs_class[-1],        
               'pred_ctrl_points': outputs_coord[-1],   
               'pred_texts': outputs_text[-1]}          
        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(
                outputs_class, outputs_coord, outputs_text)

        enc_outputs_coord = enc_outputs_coord_unact.sigmoid()
        out['enc_outputs'] = {
            'pred_logits': enc_outputs_class, 'pred_boxes': enc_outputs_coord, 'pred_filtered_boxes': enc_box_ref_point}
        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord, outputs_text):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{'pred_logits': a, 'pred_ctrl_points': b, 'pred_texts': c}
                for a, b, c in zip(outputs_class[:-1], outputs_coord[:-1], outputs_text[:-1])]