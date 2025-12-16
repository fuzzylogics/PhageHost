import numpy as np
from ml_collections import ConfigDict
from functools import partial
from copy import deepcopy
from collections import defaultdict
import gc

# PyTorch and Lightning imports
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
# from tensorboardX import SummaryWriter

# ESM imports
from esm.pretrained import load_model_and_alphabet

# Local imports
from .esm_modules import load_esm_state_dicts
from .modules import TransformerEncoder_Custom, TransformerEncoderLayer_Custom, LinearWithLoRA
# from .utils import apply_fn_recursively, merge_batch
# Constants
from .utils import Alphabet
# from .state_dict_loading import ModuleWithCustomStatedictLoading, ModuleSkipMixin

# class MotiFormer(ModuleWithCustomStatedictLoading, ModuleSkipMixin, pl.LightningModule):

    # def forward(self, batch):
    #     protein_tokens = batch["protein"]["tokens"]
    #     protein_mask = batch["protein"]["mask"]
    #     dna_tokens = batch["dna"]["tokens"]
    #     dna_mask = batch["dna"]["mask"]

    #     # get embeddings
    #     with torch.no_grad():
    #         protein_embeddings = self.encoder(protein_tokens, repr_layers=[self.esm_representation_layer_idx])\
    #             ["representations"][self.esm_representation_layer_idx]
    #     protein_embeddings = self.protein_embedding_processor(protein_embeddings)
    #     # esm uses Rope, from cross-attention we need our own positional embeddings
    #     protein_positional_embeddings = self.protein_positional_embeddings(torch.arange(protein_tokens.shape[1], device=protein_tokens.device))
    #     protein_embeddings = protein_embeddings + protein_positional_embeddings

    #     # get dna embeddings
    #     dna_embeddings = self.dna_embeddings(dna_tokens)
    #     dna_positional_embeddings = self.dna_positional_encodings(torch.arange(dna_tokens.shape[1], device=dna_tokens.device))
    #     dna_embeddings = dna_embeddings + dna_positional_embeddings

    #     # decoder
    #     assert dna_mask.dtype == torch.bool
    #     dna_mask = torch.zeros_like(dna_mask, dtype=dna_embeddings.dtype).masked_fill(~dna_mask, float('-inf'))
    #     assert protein_mask.dtype == torch.bool
    #     protein_mask = torch.zeros_like(protein_mask, dtype=protein_embeddings.dtype).masked_fill(~protein_mask, float('-inf'))
    #     x = self.decoder(dna_embeddings, protein_embeddings, 
    #                           tgt_mask=self.generate_square_subsequent_mask(dna_tokens.shape[1], dna_tokens.device),
    #                           memory_mask=None,
    #                           tgt_key_padding_mask=dna_mask, 
    #                             memory_key_padding_mask=protein_mask, 
    #                             tgt_is_causal=True, memory_is_causal=False)
        
    #     # output layer
    #     x = self.next_token_head(x)

    #     return x
    # def validation_step(self, batch, batch_idx):
    #     logits = self(batch)
    #     logits = logits[:, :-1].contiguous()
    #     target = batch["dna"]["tokens"]
    #     target = target[:, 1:].contiguous()
    #     ignore_index = self.dna_alphabet.get_idx("<pad>")
    #     # calculate loss
    #     loss = F.cross_entropy(logits.view(-1, len(self.dna_alphabet)), target.view(-1), ignore_index=ignore_index)
    #     self.log('val_loss', loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch["protein"]["tokens"].shape[0])
    #     perplexity = torch.exp(loss)
    #     self.log('val_perplexity', perplexity, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch["protein"]["tokens"].shape[0])

    #     return loss
    
    # def configure_optimizers(self):
    #     optimizer = torch.optim.Adam(self.parameters(), lr=self.traininig_cfg.lr)
    #     # warmup scheduler
    #     scheduler = torch.optim.lr_scheduler.LinearLR(optimizer,
    #                                                   start_factor=self.traininig_cfg.warmup_init_factor,
    #                                                   total_iters=self.traininig_cfg.warmup_steps,
    #                                                   )
    #     return [optimizer], [scheduler]




class ProteinEmbedder(pl.LightningModule):
    def __init__(self, 
                 model_cfg: ConfigDict,
                 training_cfg: ConfigDict,
                 inference_cfg: ConfigDict,
                 **kwargs,
                 ):
        super().__init__()
        self.model_id = kwargs.get("model_id", self.__class__.__name__)
        self.tb = kwargs.get("tb", None)
        self.model_cfg = model_cfg
        self.training_cfg = training_cfg
        self.inference_cfg = inference_cfg
        
        #
        self.save_prediction = kwargs.get("save_prediction", False)
        self.save_attention = kwargs.get("save_attention", False)
        self.save_embeddings = kwargs.get("save_embeddings", [])

        # 
        self.protein_alphabet = Alphabet.from_architecture(kwargs["protein_alphabet_name"])
        self.protein_alphabet_size = len(self.protein_alphabet)

        # load pretrained encoder
        if self.model_cfg.get('use_esm_pretrained', False):
            self.encoder, _, _ = load_esm_state_dicts(self.model_cfg.esm.esm_model_path)
        else:
            from .esm_modules import ESM2
            self.encoder = ESM2()


        self.esm_representation_layer_idx = self.model_cfg.esm.esm_representation_layer_idx
        self.protein_embedding_dim = self.encoder.embed_tokens.weight.shape[1]
        for param in self.encoder.contact_head.parameters():
            param.requires_grad = False
        for param in self.encoder.lm_head.parameters():
            param.requires_grad = False
        
        # 
        self.train_esm = False if self.training_cfg is None else self.training_cfg.get("train_esm", False)
        self.lora_esm = self.model_cfg.get("lora_esm", False)
        if self.lora_esm:
            assert self.train_esm or self.training_cfg is None
            # freeze original
            for param in self.encoder.layers.parameters():
                param.requires_grad = False
            # 
            assign_lora = partial(LinearWithLoRA, 
                                  rank=self.model_cfg.lora_rank, alpha=self.model_cfg.lora_alpha, 
                                  dropout=self.model_cfg.lora_dropout)
            for lyr in self.encoder.layers:
                if self.model_cfg.lora_query:
                    lyr.self_attn.q_proj = assign_lora(lyr.self_attn.q_proj)
                if self.model_cfg.lora_key:
                    lyr.self_attn.k_proj = assign_lora(lyr.self_attn.k_proj)
                if self.model_cfg.lora_value:
                    lyr.self_attn.v_proj = assign_lora(lyr.self_attn.v_proj)
                if self.model_cfg.lora_projection:
                    lyr.self_attn.out_proj = assign_lora(lyr.self_attn.out_proj)
                if self.model_cfg.lora_mlp:
                    lyr.fc1 = assign_lora(lyr.fc1)
                    lyr.fc2 = assign_lora(lyr.fc2)
        
        # mlm
        self.use_mlm = self.model_cfg.get('use_mlm', False)
        self.mlm_loss_scale = self.training_cfg.get('mlm_loss', 1.0) if self.training_cfg is not None else 1.0
        if self.use_mlm:
            # copy mlm_head
            if self.model_cfg.get('use_esm_mlm_head', False):
                assert self.esm_representation_layer_idx == 33 and self.model_cfg.get('embedding_dim', 1280) == 1280
                self.mlm_head = deepcopy(self.encoder.lm_head)
                if self.training_cfg and self.training_cfg.get('mlm_loss', 0) > 0:
                    for param in self.mlm_head.parameters():
                        param.requires_grad = True
            else:
                self.mlm_head = nn.Linear(self.model_cfg.get('embedding_dim', 1280), self.protein_alphabet_size)
        self.inference_use_mlm = False if self.inference_cfg is None else self.inference_cfg.get('use_mlm', False)

        # epoch outputs
        # each key in *_step_outputs is a list appended at _*_step(), detached and kept on each device,
        # all_gather, calculation, logging, saving, clearing handled by various callbacks,
        # at epoch end, entire lists are cleared. 
        # Items with different sizes cannot be all_gathered, which should be dealt with on respective ranks.
        self.step_outputs = {
            'training': {
                'ids': [],
                'mlm': [],
                'embeddings': [],
                'attentions': [],
            },
            'validation': {
                'ids': [],
                'mlm': [],
                'embeddings': [],
                'attentions': [],
            },
            'test': {
                'ids': [],
                'mlm': [],
                'embeddings': [],
                'attentions': [],
            },
        }
            
        
    def _forward_encoder(self, protein_tokens, return_attention=False):
        
        esm_context = torch.enable_grad() if (self.train_esm and self.training) else torch.no_grad()
        with esm_context:
            esm_res = self.encoder(protein_tokens, 
                                              repr_layers=[self.esm_representation_layer_idx],
                                              return_contacts=False,
                                              need_head_weights=return_attention,
                                              )
            protein_embeddings = esm_res["representations"][self.esm_representation_layer_idx]
        res = {
            'protein_embeddings': protein_embeddings,
        }
        if return_attention:
            res['attentions'] = {'encoder': 
                                 esm_res['head_weights']}
        return res
        
    
    def _embedding_to_single_embedding(self, embedding, tokens,
                                       method='cls'):
        if method in ['cls', 'bos', '0', 0]:
            return embedding[:, 0, :]
        elif method == 'eos':
            mask = tokens == self.protein_alphabet.get_idx("<eos>")
            return (embedding * mask[..., None]).sum(dim=-2) / mask.sum(dim=-1)[..., None]
        elif method == 'mean':
            mask = tokens != self.protein_alphabet.get_idx("<pad>")
            return (embedding * mask[..., None]).sum(dim=-2) / mask.sum(dim=-1)[..., None]
        elif method == 'residue_mean':
            mask = ~(tokens == self.protein_alphabet.get_idx("<cls>")) & \
                   ~(tokens == self.protein_alphabet.get_idx("<eos>")) & \
                   ~(tokens == self.protein_alphabet.get_idx("<pad>"))
            return (embedding * mask[..., None]).sum(dim=-2) / mask.sum(dim=-1)[..., None]
        else:
            raise ValueError(f"Unknown method: {method}")

            

    def forward(self, batch,
                use_mlm=False,
                mlm_mask=None,
                mlm_probability=None,
                return_attention=False,
                ):
        protein_tokens = batch["protein"]["tokens"]
        protein_padding_mask = ~(protein_tokens == self.protein_alphabet.get_idx("<pad>")) # padded positions are False

        if use_mlm:
            if mlm_mask is None:
                mlm_mask = torch.rand(protein_tokens.shape, device=protein_tokens.device) < mlm_probability
            mlm_mask = mlm_mask & protein_padding_mask # only mask the non-padded positions
            protein_tokens = protein_tokens.masked_fill(mlm_mask, self.protein_alphabet.get_idx("<mask>"))
        res = self._forward_encoder(protein_tokens, return_attention=return_attention)
        if use_mlm:
            res['mlm'] = {
                'mask': mlm_mask,
                'per_token_logits': self.mlm_head(res['protein_embeddings']),
            }
        return res

    
    def _mlm_loss(self, 
                  logits, targets, 
                  mask, ignore_index,
                  ):
        loss = F.cross_entropy(logits.view(-1, self.protein_alphabet_size), 
                               targets.view(-1), 
                               ignore_index=ignore_index, 
                               reduction='none',
                               )
        loss = loss.view(targets.shape)
        loss = loss * mask
        loss = loss.sum() / (mask.sum() + 1e-8)
        return loss

    def _forward_mlm_head(self, batch, fwd_outputs, context=torch.no_grad()):
        res = {}
        with context:
            loss_unscaled = self._mlm_loss(
                                            logits=fwd_outputs['mlm']['per_token_logits'],
                                            targets=batch["protein"]["tokens"],
                                            mask=fwd_outputs['mlm']['mask'],
                                            ignore_index=self.protein_alphabet.get_idx("<pad>"),
            )
        with torch.no_grad():
            res['loss_unscaled'] = loss_unscaled.detach()
            res['correct_masked_token_count'] = (
                (fwd_outputs['mlm']['per_token_logits'].argmax(dim=-1) == batch["protein"]["tokens"]) \
            & fwd_outputs['mlm']['mask'] \
            ).sum().detach()
            res['masked_token_count'] = fwd_outputs['mlm']['mask'].sum().detach()
        return loss_unscaled, res


    def on_train_epoch_start(self):
        if self.training_cfg.disable_train_on_epoch_0 and self.current_epoch == 0:
            self.automatic_optimization = False
            self.training_context = torch.no_grad()
        else:
            self.automatic_optimization = True
            self.training_context = torch.enable_grad()

    # def training_step(self, batch, batch_idx):
    #     # if self.training_cfg.disable_train_on_epoch_0 and self.current_epoch == 0:
    #     #     context = torch.no_grad()
    #     # else:
    #     #     context = torch.enable_grad()
    #     with self.training_context:
    #         res = {
    #             'loss': 0,
    #         }
    #         self.step_outputs['training']['ids'].append(batch['protein']['id'])
        
    #         fwd_outputs = self.forward(batch, 
    #                         use_mlm=self.use_mlm,
    #                         mlm_probability=self.training_cfg.mlm_probability,
    #                         return_attention=False)
    #         if self.use_mlm:
    #             mlm_loss_unscaled, res['mlm'] = self._forward_mlm_head(batch, fwd_outputs, context=self.training_context)
    #             res['loss'] += self.mlm_loss_scale * mlm_loss_unscaled
    #             self.step_outputs['training']['mlm'].append(res['mlm'])
    #         # lightning logging
    #         self.log('train_loss', res['loss'], 
    #                 on_step=True, on_epoch=True, prog_bar=True, 
    #                 batch_size=batch["protein"]["tokens"].shape[0])
    #     return res

    # def validation_step(self, batch, batch_idx):
    #     res = self._eval_step(batch,
    #                            use_mlm=self.use_mlm, mlm_probability=self.training_cfg.mlm_probability,
    #                            )
    #     self.log('val_loss', res['loss'],
    #              on_step=True, on_epoch=True, prog_bar=True, 
    #              batch_size=batch["protein"]["tokens"].shape[0])
    #     return res
    
    # def test_step(self, batch, batch_idx):
    #     use_mlm = self.inference_use_mlm
    #     mlm_probability = self.training_cfg.get("mlm_probability", None) if self.inference_cfg is None \
    #         else self.inference_cfg.get('mlm_probability', None)
    #     res = self._eval_step(batch,
    #                            use_mlm=use_mlm, mlm_probability=mlm_probability,
    #                            )
    #     self.log('test_loss', res['loss'],
    #              on_step=True, on_epoch=True, prog_bar=True, 
    #              batch_size=batch["protein"]["tokens"].shape[0])
    #     return res

    # def log_mlm_benchmark(self,
    #                       step_outputs, step_type,
    #                       metrics_dicts,
    #                       ):
    #     if 'mlm' in step_outputs and step_outputs['mlm'] != []:
    #         mlm_step_outputs = step_outputs['mlm']
    #         mlm_step_outputs = self.all_gather(mlm_step_outputs)
    #         # if self.global_rank == 0:
    #         mlm_step_outputs = merge_batch(mlm_step_outputs)
    #         # calculate metrics
    #         total_mlm_correct = mlm_step_outputs['correct_masked_token_count'].sum()
    #         total_mlm_masked_token = mlm_step_outputs['masked_token_count'].sum()
    #         epoch_mlm_loss = (mlm_step_outputs['loss_unscaled'] * mlm_step_outputs['masked_token_count']).sum() / mlm_step_outputs['masked_token_count'].sum()
            
    #         # Collect loss metrics
    #         metrics_dicts[f"loss/{step_type}"]["mlm"] = self.mlm_loss_scale * epoch_mlm_loss
    #         metrics_dicts[f"loss/mlm"][step_type] = self.mlm_loss_scale * epoch_mlm_loss
            
    #         # mlm specific metrics
    #         mlm_perplexity = torch.exp(epoch_mlm_loss)
    #         mlm_accuracy = total_mlm_correct / total_mlm_masked_token
            
    #         # Collect perplexity and accuracy metrics
    #         metrics_dicts[f"mlm_perplexity/{self.model_id}"][step_type] = mlm_perplexity
    #         metrics_dicts[f"mlm_accuracy/{self.model_id}"][step_type] = mlm_accuracy
                


    # def on_validation_epoch_end(self):
    #     if self.tb is None: self.tb = self.logger.experiment
    #     metrics_dicts = defaultdict(dict)
    #     # lr
    #     for i, param_group in enumerate(self.trainer.optimizers[0].param_groups):
    #         metrics_dicts['lr'][f"group_{i}"] = param_group['lr']
    #     # mlm
    #     for step_type in ['training', 'validation']:
    #         self.log_mlm_benchmark(self.step_outputs[step_type], step_type, metrics_dicts)
    #     # to tb
    #     if self.global_rank == 0:
    #         for key, value in metrics_dicts.items():
    #             self.tb.add_scalars(key, value, self.current_epoch)
    #     torch.cuda.synchronize()
    #     # reset
    #     self.reset_all_step_outputs_cache()
        
    # def reset_all_step_outputs_cache(self):
    #     # reset
    #     for step_type in self.step_outputs:
    #         for key in self.step_outputs[step_type]:
    #             self.step_outputs[step_type][key].clear()
    #     # clear cache
    #     torch.cuda.empty_cache()
    #     gc.collect()




class ProteinClassifier(ProteinEmbedder):
    def __init__(self, 
                 model_cfg: ConfigDict,
                 training_cfg: ConfigDict,
                 inference_cfg: ConfigDict,
                 **kwargs,
                 ):
        super().__init__(model_cfg, training_cfg, inference_cfg, **kwargs)
        self.classification_loss_scale = training_cfg.get("classification_loss", 1.0) if training_cfg is not None else 1.0

        self.use_additional_encoder = self.model_cfg.get("use_additional_encoder", False)
        # additional encoder and classifier
        if not self.use_additional_encoder:
            self.classifier = nn.Linear(self.protein_embedding_dim, self.model_cfg.num_classes)        
        else:
            self.protein_embedding_processor = nn.Linear(self.protein_embedding_dim, self.model_cfg.embedding_dim)
            self.protein_positional_embeddings = nn.Embedding(self.model_cfg.max_encoder_length, self.model_cfg.embedding_dim)

            self.classifier_encoder = TransformerEncoder_Custom(
                TransformerEncoderLayer_Custom(
                    d_model=self.model_cfg.embedding_dim,
                    nhead=self.model_cfg.nhead,
                    dim_feedforward=self.model_cfg.dim_feedforward,
                    dropout=self.model_cfg.dropout,
                    batch_first=True,
                ),
                num_layers=self.model_cfg.num_layers
            )
            self.classifier = nn.Linear(self.model_cfg.embedding_dim, self.model_cfg.num_classes)
        self.step_outputs['training']['classification'] = []
        self.step_outputs['validation']['classification'] = []
        self.step_outputs['test']['classification'] = []

    # def _forward_to_embedding(self, protein_tokens, protein_padding_mask, return_attention=False):
    #     res = super()._forward_encoder(protein_tokens, return_attention=return_attention)
    #     # res: {'protein_embeddings': ...,
    #     #       'attentions': {'encoder': ...}}
    #     if self.use_additional_encoder:
    #         protein_embeddings = self.protein_embedding_processor(res['protein_embeddings'])
    #         # esm uses Rope, for e.g. cross-attention, we need our own positional embeddings
    #         protein_positional_embeddings = self.protein_positional_embeddings(torch.arange(protein_tokens.shape[1], device=protein_tokens.device))
    #         protein_embeddings = protein_embeddings + protein_positional_embeddings

    #         assert protein_padding_mask.dtype == torch.bool
    #         protein_padding_mask = torch.zeros_like(protein_padding_mask, dtype=protein_embeddings.dtype).masked_fill(~protein_padding_mask, float('-inf'))
    #         if return_attention:
    #             assert getattr(self.classifier_encoder, 'forward_w_att', None) is not None
    #             protein_embeddings, att = self.classifier_encoder.forward_w_att(protein_embeddings, src_key_padding_mask=protein_padding_mask)
    #             res['attentions']['classifier'] = att
    #         else:
    #             protein_embeddings = self.classifier_encoder(protein_embeddings, src_key_padding_mask=protein_padding_mask)
    #         res['protein_embeddings'] = protein_embeddings # protein_embeddings replaced
    #     return res
    
    def forward(self, batch,
                use_mlm=False,
                mlm_mask=None,
                mlm_probability=None,
                return_attention=False,
                ):
        res = super().forward(batch,
                              use_mlm=use_mlm,
                              mlm_mask=mlm_mask,
                              mlm_probability=mlm_probability,
                              return_attention=return_attention,
                              )
        embedding_for_classification = res['protein_embeddings']
        # classifier
        embedding_for_classification = self._embedding_to_single_embedding(embedding_for_classification, 
                                                                          batch["protein"]["tokens"],
                                                                          method=self.model_cfg.classify_token,
                                                                          )
        res['class_logits'] = self.classifier(embedding_for_classification)
        return res

    def _classification_loss(self, logits, targets, weights):
        loss = F.cross_entropy(logits, targets.long(), reduction='none')
        if weights is not None:
            loss = loss * weights
        return loss.mean()


    def _forward_classification_head(self, batch, 
                                     class_logits,
                                    #  fwd_outputs,
                                    context=torch.no_grad(),
                                     ):
        res = {}
        # class_logits = fwd_outputs['class_logits']
        target = batch["label"]
        weights = batch.get("weight", None)
        with context:
            loss_unscaled = self._classification_loss(class_logits, target, weights)
        with torch.no_grad():
            res['loss_unscaled'] = loss_unscaled.detach()
            res["total"] = target.shape[0]
            res["correct"] = (class_logits.argmax(dim=-1) == target).detach().sum()
            res["pos_correct"] = ((class_logits.argmax(dim=-1) == target) & (target == 1)).detach().sum()
            res["pos_total"] = (target == 1).detach().sum()
            if "group" in batch:
                in_group = batch["group"].bool()
                res["in_group_correct"]= ((class_logits.argmax(dim=-1) == target) & in_group).detach().sum()
                res["in_group_total"] = in_group.detach().sum()
                res["in_group_pos_correct"] = ((class_logits.argmax(dim=-1) == target) & in_group & (target == 1)).detach().sum()
                res["in_group_pos_total"] = (in_group & (target == 1)).detach().sum()
            for group_repr, in_group in batch.items():
                if group_repr.startswith("custom_group_"):
                    in_group = batch[group_repr].bool()
                    res[f"{group_repr}_correct"] = ((class_logits.argmax(dim=-1) == target) & in_group).detach().sum()
                    res[f"{group_repr}_total"] = in_group.detach().sum()
        return loss_unscaled, res


    
    # def log_classification_benchmark(self,
    #                                  step_outputs, step_type,
    #                                  metrics_dicts,
    #                                  ):
        
    #     if 'classification' in step_outputs and step_outputs['classification'] != []:
    #         cls_outs = step_outputs['classification']
    #         cls_outs = self.all_gather(cls_outs) # all_gather should be called on all ranks
    #         # if self.global_rank == 0:
    #         cls_outs = merge_batch(cls_outs)
    #         # loss
    #         classifcation_loss = (cls_outs['loss_unscaled']*cls_outs['total']).sum() / cls_outs['total'].sum()
    #         metrics_dicts[f"loss/{step_type}"]["classification"] = self.classification_loss_scale*classifcation_loss
    #         metrics_dicts[f"loss/classification"][step_type] = self.classification_loss_scale*classifcation_loss
    #         # classification specific metrics
    #         if "total" in cls_outs and "correct" in cls_outs:
    #             total = cls_outs["total"].sum()
    #             total_correct = cls_outs["correct"].sum()
    #             metrics_dicts[f"{step_type}_accuracy/{self.model_id}"]["total"] = total_correct/total
    #             metrics_dicts[f"accuracy({self.model_id})/total"][step_type] = total_correct/total
    #             self.log(f"{step_type}_accuracy", total_correct/total, sync_dist=True)
    #         if "pos_total" in cls_outs and "pos_correct" in cls_outs:
    #             total_pos_correct = cls_outs["pos_correct"].sum()
    #             total_pos = cls_outs["pos_total"].sum()
    #             metrics_dicts[f"{step_type}_accuracy/{self.model_id}"]["pos"] = total_pos_correct/total_pos
    #             metrics_dicts[f"accuracy({self.model_id})/pos"][step_type] = total_pos_correct/total_pos
    #         if "in_group_total" in cls_outs and "in_group_correct" in cls_outs:
    #             total_in_group_correct = cls_outs["in_group_correct"].sum()
    #             total_in_group = cls_outs["in_group_total"].sum()
    #             metrics_dicts[f"{step_type}_accuracy/{self.model_id}"]["in_grp"] = total_in_group_correct/total_in_group
    #             metrics_dicts[f"accuracy({self.model_id})/in_grp"][step_type] = total_in_group_correct/total_in_group
    #         if "in_group_pos_total" in cls_outs and "in_group_pos_correct" in cls_outs:
    #             total_in_group_pos_correct = cls_outs["in_group_pos_correct"].sum()
    #             total_in_group_pos = cls_outs["in_group_pos_total"].sum()
    #             metrics_dicts[f"{step_type}_accuracy/{self.model_id}"]["pos_in_grp"] = total_in_group_pos_correct/total_in_group_pos
    #             metrics_dicts[f"accuracy({self.model_id})/pos_in_grp"][step_type] = total_in_group_pos_correct/total_in_group_pos
    #         for group_repr in [k for k in cls_outs.keys() if "custom_group_" in k and "_correct" in k]:
    #             total_group_correct = cls_outs[f"{group_repr}"].sum()
    #             total_group = cls_outs[f"{group_repr.replace('_correct', '_total')}"].sum()
    #             metrics_dicts[f"{step_type}_accuracy/{self.model_id}"][group_repr.replace("_correct", "").replace("custom_group_", "")] = total_group_correct/total_group
    #             metrics_dicts[f"accuracy({self.model_id})/{group_repr.replace('_correct', '').replace('custom_group_', '')}"][step_type] = total_group_correct/total_group



    # def on_validation_epoch_end(self):
    #     if self.tb is None: self.tb = self.logger.experiment
    #     metrics_dicts = defaultdict(dict)
    #     # lr
    #     for i, param_group in enumerate(self.trainer.optimizers[0].param_groups):
    #         metrics_dicts['lr'][f"group_{i}"] = param_group['lr']
    #     # mlm
    #     for step_type in ['training', 'validation']:
    #         self.log_mlm_benchmark(self.step_outputs[step_type], step_type, metrics_dicts)
    #         self.log_classification_benchmark(self.step_outputs[step_type], step_type, metrics_dicts)
    #     # to tb
    #     if self.global_rank == 0:
    #         for key, value in metrics_dicts.items():
    #             self.tb.add_scalars(key, value, self.current_epoch)
    #     torch.cuda.synchronize()
    #     # reset
    #     self.reset_all_step_outputs_cache()
        
    



# # moved to contrastive repository
# class ProteinContrastiveLearningModel(ProteinClassifier):
    
#     def log_contrastive_benchmark(self,
#                                     step_outputs, step_type,
#                                     metrics_dicts,
#                                     ):
#         if 'contrastive' in step_outputs and step_outputs['contrastive'] != []:
#             contrastive_step_outputs = step_outputs['contrastive']
#             contrastive_step_outputs = self.all_gather(contrastive_step_outputs)
#             # if self.global_rank == 0:
#             contrastive_step_outputs = merge_batch(contrastive_step_outputs)
#             # loss
#             contrastive_epoch_loss = (contrastive_step_outputs['loss_unscaled'] * contrastive_step_outputs['n_pos_pairs']).sum() \
#                 / (contrastive_step_outputs['n_pos_pairs'].sum() + 1e-8)
#             metrics_dicts[f"loss/{step_type}"]["contrastive"] = self.contrastive_loss_scale*contrastive_epoch_loss
#             metrics_dicts[f"loss/contrastive"][step_type] = self.contrastive_loss_scale*contrastive_epoch_loss
#             # contrastive specific metrics
#             if 'auroc' in contrastive_step_outputs:
#                 contrastive_epoch_auroc = (contrastive_step_outputs['auroc'] * contrastive_step_outputs['n_rows']).sum() \
#                     / (contrastive_step_outputs['n_rows'].sum() + 1e-8)
#                 metrics_dicts[f"contrastive_auroc/{self.model_id}"][step_type] = contrastive_epoch_auroc
#             if 'in_group_loss_unscaled' in contrastive_step_outputs:
#                 contrastive_in_group_epoch_loss = (contrastive_step_outputs['in_group_loss_unscaled'] * contrastive_step_outputs['in_group_n_pos_pairs']).sum() \
#                     / (contrastive_step_outputs['in_group_n_pos_pairs'].sum() + 1e-8)
#                 metrics_dicts[f"contrastive_loss_unscaled/{self.model_id}"][step_type] = contrastive_epoch_loss
#                 metrics_dicts[f"contrastive_loss_unscaled/{self.model_id}"][f"{step_type}_in_group"] = contrastive_in_group_epoch_loss
#             if 'in_group_auroc' in contrastive_step_outputs:
#                 contrastive_in_group_epoch_auroc = (contrastive_step_outputs['in_group_auroc'] * contrastive_step_outputs['in_group_n_rows']).sum() \
#                     / (contrastive_step_outputs['in_group_n_rows'].sum() + 1e-8)
#                 metrics_dicts[f"contrastive_auroc/{self.model_id}"][f"{step_type}_in_group"] = contrastive_in_group_epoch_auroc

#     def on_validation_epoch_end(self):
#         if self.tb is None: self.tb = self.logger.experiment
#         metrics_dicts = defaultdict(dict)
#         # lr
#         for i, param_group in enumerate(self.trainer.optimizers[0].param_groups):
#             metrics_dicts['lr'][f"group_{i}"] = param_group['lr']
#         for step_type in ['training', 'validation']:
#             self.log_mlm_benchmark(self.step_outputs[step_type], step_type, metrics_dicts)
#             self.log_contrastive_benchmark(self.step_outputs[step_type], step_type, metrics_dicts)
#             self.log_classification_benchmark(self.step_outputs[step_type], step_type, metrics_dicts)
#         # to tb
#         if self.global_rank == 0:
#             for key, value in metrics_dicts.items():
#                 self.tb.add_scalars(key, value, self.current_epoch)
#         torch.cuda.synchronize()
#         # reset
#         self.reset_all_step_outputs_cache()

#     def configure_optimizers(self):
#         # different learning rate
#         esm_params = [p for n, p in self.named_parameters() if ".encoder." in n]
#         contrastive_params = [p for n, p in self.named_parameters() if "converter." in n]
#         meta_params = [p for n, p in self.named_parameters() if ".meta_encoder." in n]
#         mlm_params = [p for n, p in self.named_parameters() if ".mlm_head." in n]
#         other_params = [p for n, p in self.named_parameters() if "converter." not in n and ".encoder." not in n and ".meta_encoder." not in n and ".mlm_head." not in n]
#         optimizer = torch.optim.Adam([
#             {'params': esm_params, 'lr': self.training_cfg.get('lr_esm', self.training_cfg.lr)},
#             {'params': contrastive_params, 'lr': self.training_cfg.get('lr_contrastive', self.training_cfg.lr)},
#             {'params': meta_params, 'lr': self.training_cfg.get('lr_meta', self.training_cfg.lr)},
#             {'params': mlm_params, 'lr': self.training_cfg.get('lr_mlm_head', self.training_cfg.lr)},
#             {'params': other_params, 'lr': self.training_cfg.lr},
#         ])
#         # warmup scheduler
#         scheduler = torch.optim.lr_scheduler.LinearLR(optimizer,
#                                                       start_factor=self.training_cfg.warmup_init_factor,
#                                                       total_iters=self.training_cfg.warmup_steps,
#                                                       )
#         return [optimizer], [scheduler]
        
    


# old version

# class ProteinClassifier(ModuleWithCustomStatedictLoading, ModuleSkipMixin, pl.LightningModule):
#     def __init__(self, 
#                  model_cfg: ConfigDict,
#                  training_cfg: ConfigDict,
#                  inference_cfg: ConfigDict,
#                  **kwargs,
#                  ):
#         super().__init__()
#         self.model_id = kwargs.get("model_id", self.__class__.__name__)
#         self.tb = kwargs.get("tb", None)
#         self.model_cfg = model_cfg
#         self.training_cfg = training_cfg
#         self.inference_cfg = inference_cfg

#         self.save_prediction = kwargs.get("save_prediction", False)
#         self.save_attention = kwargs.get("save_attention", False)
#         self.save_embeddings = kwargs.get("save_embeddings", [])

#         # protein alphabet
#         self.protein_alphabet = Alphabet.from_architecture(kwargs["protein_alphabet_name"])
#         self.protein_alphabet_size = len(self.protein_alphabet)

#         # load pretrained encoder
#         self.encoder, _, _ = load_esm_state_dicts(self.model_cfg.esm.esm_model_path)
#         self.esm_representation_layer_idx = self.model_cfg.esm.esm_representation_layer_idx
#         self.protein_embedding_dim = self.encoder.embed_tokens.weight.shape[1]
#         for param in self.encoder.contact_head.parameters():
#             param.requires_grad = False
#         for param in self.encoder.lm_head.parameters():
#             param.requires_grad = False
        
#         # train esm
#         self.train_esm = False if not self.training_cfg else self.get('training_cfg', {}).get("train_esm", False)
#         self.lora_esm = self.model_cfg.get("lora_esm", False)
#         if self.lora_esm:
#             assert self.train_esm or self.training_cfg is None
#             # freeze original encoder parameters
#             for param in self.encoder.layers.parameters():
#                 param.requires_grad = False
#             # replace the linear layers with LoRA
#             assign_lora = partial(LinearWithLoRA, 
#                                   rank=self.model_cfg.lora_rank, alpha=self.model_cfg.lora_alpha, 
#                                   dropout=self.model_cfg.lora_dropout)
#             for lyr in self.encoder.layers:
#                 if self.model_cfg.lora_query:
#                     lyr.self_attn.q_proj = assign_lora(lyr.self_attn.q_proj)
#                 if self.model_cfg.lora_key:
#                     lyr.self_attn.k_proj = assign_lora(lyr.self_attn.k_proj)
#                 if self.model_cfg.lora_value:
#                     lyr.self_attn.v_proj = assign_lora(lyr.self_attn.v_proj)
#                 if self.model_cfg.lora_projection:
#                     lyr.self_attn.out_proj = assign_lora(lyr.self_attn.out_proj)
#                 if self.model_cfg.lora_mlp:
#                     lyr.fc1 = assign_lora(lyr.fc1)
#                     lyr.fc2 = assign_lora(lyr.fc2)
        
#         # mlm
#         # if self.traininig_cfg.get('mlm_loss', 0) > 0:
#         self.use_mlm = self.model_cfg.get('use_mlm', False)
#         if self.use_mlm:
#             # copy the mlm_head from esm
#             if self.model_cfg.get('use_esm_mlm_head', False):
#                 assert self.esm_representation_layer_idx == 33 and self.model_cfg.get('embedding_dim', 1280) == 1280
#                 self.mlm_head = deepcopy(self.encoder.lm_head)
#                 if self.training_cfg is not None and self.get('training_cfg', {}).get('mlm_loss', 0) > 0:
#                     for param in self.mlm_head.parameters():
#                         param.requires_grad = True
#             else:
#                 self.mlm_head = nn.Linear(self.model_cfg.get('embedding_dim', 1280), self.protein_alphabet_size)
#         self.inference_use_mlm = False if self.inference_cfg is None else self.inference_cfg.get('use_mlm', False)

#         self.use_additional_encoder = self.model_cfg.get("use_additional_encoder", False)
#         # additional encoder and classifier
#         if not self.use_additional_encoder:
#             self.classifier = nn.Linear(self.protein_embedding_dim, self.model_cfg.num_classes)        
#         else:
#             self.protein_embedding_processor = nn.Linear(self.protein_embedding_dim, self.model_cfg.embedding_dim)
#             self.protein_positional_embeddings = nn.Embedding(self.model_cfg.max_encoder_length, self.model_cfg.embedding_dim)

#             self.classifier_encoder = TransformerEncoder_Custom(
#                 TransformerEncoderLayer_Custom(
#                     d_model=self.model_cfg.embedding_dim,
#                     nhead=self.model_cfg.nhead,
#                     dim_feedforward=self.model_cfg.dim_feedforward,
#                     dropout=self.model_cfg.dropout,
#                     batch_first=True,
#                 ),
#                 num_layers=self.model_cfg.num_layers
#             )
#             self.classifier = nn.Linear(self.model_cfg.embedding_dim, self.model_cfg.num_classes)

#         # epoch outputs
#         self.all_train_step_outputs = []
#         self.all_val_step_outputs = []



#     def forward(self, batch,
#                 use_mlm=False,
#                 mlm_mask=None,
#                 mlm_probability=None,
#                 return_attention=False,
#                 ):
#         protein_tokens = batch["protein"]["tokens"]
#         protein_padding_mask = batch["protein"]["mask"] # padded positions are False
#         # if self.use_mlm:
#         if use_mlm:
#             if mlm_mask is None:
#                 mlm_mask = torch.rand(protein_tokens.shape, device=protein_tokens.device) < mlm_probability
#             mlm_mask = mlm_mask & protein_padding_mask # only mask the non-padded positions
#             protein_tokens = protein_tokens.masked_fill(mlm_mask, self.protein_alphabet.get_idx("<mask>"))
        
#         # return_attention = self.save_attention if not self.training else False
#         res = self._forward_to_embedding(protein_tokens, protein_padding_mask, return_attention=return_attention)
#         if self.model_cfg.classify_token in ['cls', 'bos', '0', 0]:
#             x = res['protein_embeddings'][:, 0, :]
#         elif self.model_cfg.classify_token == 'mean':
#             x = (res['protein_embeddings']*protein_padding_mask[..., None]).sum(dim=-2) / protein_padding_mask.sum(dim=-1)[..., None]
#         else:
#             raise NotImplementedError
#         res['class_logits'] = self.classifier(x)
#         if use_mlm:
#             res['mlm_mask'] = mlm_mask
#             res['token_logits'] = self.mlm_head(res['protein_embeddings'])
#         return res
    
        

#     def _forward_to_embedding(self, protein_tokens, protein_padding_mask, return_attention=False):
        
#         esm_context = torch.enable_grad() if (self.train_esm and self.training) else torch.no_grad()
#         with esm_context:
#             esm_res = self.encoder(protein_tokens, 
#                                               repr_layers=[self.esm_representation_layer_idx],
#                                               return_contacts=False,
#                                               need_head_weights=return_attention,
#                                               )
#             protein_embeddings = esm_res["representations"][self.esm_representation_layer_idx]
#         if not self.use_additional_encoder:
#             return {
#                 'protein_embeddings': protein_embeddings,
#                 'attentions': {
#                     'encoder': esm_res['attentions'],
#                     'classifier': None,
#                 } if return_attention else None
#             }
#         else:
#             protein_embeddings = self.protein_embedding_processor(protein_embeddings)
#             # esm uses Rope, from cross-attention we need our own positional embeddings
#             protein_positional_embeddings = self.protein_positional_embeddings(torch.arange(protein_tokens.shape[1], device=protein_tokens.device))
#             protein_embeddings = protein_embeddings + protein_positional_embeddings

#             assert protein_padding_mask.dtype == torch.bool
#             protein_padding_mask = torch.zeros_like(protein_padding_mask, dtype=protein_embeddings.dtype).masked_fill(~protein_padding_mask, float('-inf'))
#             if return_attention:
#                 assert getattr(self.classifier_encoder, 'forward_w_att', None) is not None
#                 x, att = self.classifier_encoder.forward_w_att(protein_embeddings, src_key_padding_mask=protein_padding_mask)
#             else:
#                 x = self.classifier_encoder(protein_embeddings, src_key_padding_mask=protein_padding_mask)
#             return {
#                 'protein_embeddings': x,
#                 'attentions': {
#                     'encoder': esm_res['attentions'],
#                     'classifier': att if return_attention else None,
#                 } if return_attention else None
#             }
    
    
#     def _loss(self, logits, batch):
#         target = batch["label"]
#         weight = batch.get("weight", None)
#         loss = F.cross_entropy(logits, target.long(), reduction='none')
#         if weight is not None:
#             loss = loss * weight
#         return loss.mean()
    
#     def _mlm_loss(self, token_logits, mlm_mask, batch):
#         target = batch["protein"]["tokens"]
#         ignore_index = self.protein_alphabet.get_idx("<pad>")
#         loss = F.cross_entropy(token_logits.view(-1, self.protein_alphabet_size), target.view(-1), ignore_index=ignore_index, reduction='none')
#         loss = loss.view(target.shape)
#         loss = loss * mlm_mask
#         loss = loss.sum() / (mlm_mask.sum() + 1e-8)
#         return loss


    
#     def on_train_epoch_start(self):
#         if self.training_cfg.disable_train_on_epoch_0:
#             self.automatic_optimization = False if self.current_epoch==0 else True


#     def training_step(self, batch, batch_idx):
#         if self.training_cfg.disable_train_on_epoch_0 and self.current_epoch == 0:
#             context = torch.no_grad()
#         else:
#             context = torch.enable_grad()
#         with context:
#             outputs = self(batch, 
#                             use_mlm=self.use_mlm,
#                             mlm_probability=self.training_cfg.mlm_probability,
#                             return_attention=False)
#             target = batch["label"]
#             # calculate loss
#             loss = self._loss(outputs['class_logits'], batch)
#             if self.use_mlm:
#                 mlm_loss = self._mlm_loss(outputs['token_logits'], outputs['mlm_mask'], batch)
#                 class_loss = loss
#                 mlm_correct_token = ((outputs['token_logits'].argmax(dim=-1) == batch["protein"]["tokens"]) & outputs['mlm_mask']).sum()
#                 mlm_total_token = outputs['mlm_mask'].sum()
#                 loss = loss + self.training_cfg.mlm_loss * mlm_loss
#         with torch.no_grad():
#             correct = (outputs['class_logits'].argmax(dim=-1) == target).sum()
#             self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch["protein"]["tokens"].shape[0])
#         res = {
#             "loss": loss,
#             "correct": correct,
#             "total": target.shape[0],
#         }
#         if self.use_mlm:
#             res['mlm_loss'] = mlm_loss
#             res['class_loss'] = class_loss
#             res['mlm_correct_token'] = mlm_correct_token
#             res['mlm_total_token'] = mlm_total_token
#         self.all_train_step_outputs.append({k: v.detach() if type(v) == torch.Tensor else v for k, v in res.items()})
#         return res
    
#     def _eval_step(self, batch, 
#                    use_mlm=False, mlm_mask=None, mlm_probability=None,
#                    save_prediction=False, save_embeddings=[], save_attention=False):
#         res = {}

#         forward_res = self(batch,
#                             use_mlm=use_mlm,
#                             mlm_mask=mlm_mask,
#                             mlm_probability=mlm_probability,
#                             return_attention=save_attention,
#                             )
#         class_logits = forward_res['class_logits']

#         # if not "label" in batch:
#         #     return res
#         if "label" in batch:
#             target = batch["label"]
            
#             # calculate loss
#             loss = self._loss(class_logits, batch)
#             self.log('val_loss', loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=batch["protein"]["tokens"].shape[0])
#             res["loss"] = loss

#             res["total"] = target.shape[0]
#             res["correct"] = (class_logits.argmax(dim=-1) == target).detach().sum()
#             res["pos_correct"] = ((class_logits.argmax(dim=-1) == target) & (target == 1)).detach().sum()
#             res["pos_total"] = (target == 1).detach().sum()
            
#             if "group" in batch:
#                 in_group = batch["group"].bool()
#                 res["in_group_correct"]= ((class_logits.argmax(dim=-1) == target) & in_group).detach().sum()
#                 res["in_group_total"] = in_group.detach().sum()
#                 res["in_group_pos_correct"] = ((class_logits.argmax(dim=-1) == target) & in_group & (target == 1)).detach().sum()
#                 res["in_group_pos_total"] = (in_group & (target == 1)).detach().sum()

#             for group_repr, in_group in batch.items():
#                 if group_repr.startswith("custom_group_"):
#                     in_group = batch[group_repr].bool()
#                     res[f"{group_repr}_correct"] = ((class_logits.argmax(dim=-1) == target) & in_group).detach().sum()
#                     res[f"{group_repr}_total"] = in_group.detach().sum()
#                     # res[f"{group_repr}_pos_correct"] = ((logits.argmax(dim=-1) == target) & in_group & (target == 1)).detach().sum()
#                     # res[f"{group_repr}_pos_total"] = (in_group & (target == 1)).detach().sum()

#         if self.use_mlm and forward_res.get('mlm_mask', None) is not None:
#             mlm_loss = self._mlm_loss(forward_res['token_logits'], forward_res['mlm_mask'], batch)
#             res['mlm_loss'] = mlm_loss
#             res['class_loss'] = res['loss']
#             res['loss'] = res['loss'] + self.training_cfg.mlm_loss * mlm_loss
#             res['mlm_correct_token'] = ((forward_res['token_logits'].argmax(dim=-1) == batch["protein"]["tokens"]) & forward_res['mlm_mask']).sum()
#             res['mlm_total_token'] = forward_res['mlm_mask'].sum()

#         # self.all_val_step_outputs.append({k: v.detach() if type(v) == torch.Tensor else v for k, v in res.items()})
#         self.all_val_step_outputs.append(apply_fn_recursively(res, lambda x: x.detach().cpu()))

#         if save_prediction:
#             res['predictions'] = {
#                 "logits": apply_fn_recursively(class_logits, lambda x: x.detach().cpu()),
#                 "id": batch['protein']['id'],
#             }
        
#         if save_embeddings:
#             res['embeddings'] = {
#                 "id": batch['protein']['id'],
#             }
#             if 'full' in save_embeddings:
#                 res['embeddings']['full'] = apply_fn_recursively(forward_res['protein_embeddings'], lambda x: x.detach().cpu())

#         if save_attention:
#             res['attention'] = {
#                 "attentions": apply_fn_recursively(forward_res['attentions'], lambda x: x.detach().cpu()),
#                 "id": batch['protein']['id'],
#             }

#         res = apply_fn_recursively(res, lambda x: x.detach())
#         return res
    

#     def validation_step(self, batch, batch_idx):
#         return self._eval_step(batch, save_prediction=self.save_prediction, 
#                                use_mlm=self.use_mlm, mlm_probability=self.training_cfg.mlm_probability,
#                                save_attention=self.save_attention)
    
#     def test_step(self, batch, batch_idx):
#         use_mlm = self.inference_use_mlm
#         mlm_probability = self.get('training_cfg', {}).get("mlm_probability", None) if self.inference_cfg is None \
#             else self.inference_cfg.get('mlm_probability', None)
#         return self._eval_step(batch,
#                                 use_mlm=use_mlm, mlm_probability=mlm_probability,
#                                save_prediction=self.save_prediction, 
#                                save_embeddings=self.save_embeddings,
#                                save_attention=self.save_attention)

    
#     def on_validation_epoch_end(self):
#         # lr
#         if self.tb is None: self.tb = self.logger.experiment
#         for i, param_group in enumerate(self.trainer.optimizers[0].param_groups):
#             self.tb.add_scalar(f"lr/group_{i}", param_group['lr'], self.current_epoch)
#         # val
#         if self.all_val_step_outputs != []:
#             val_outputs = self.all_val_step_outputs
#             val_outputs = self.all_gather(val_outputs)
#             val_outputs = {k: torch.cat([output[k] for output in val_outputs], dim=0) for k in val_outputs[0].keys()}
#             total_correct = val_outputs["correct"].sum()
#             total = val_outputs["total"].sum()
#             total_in_group_correct = val_outputs["in_group_correct"].sum()
#             total_in_group = val_outputs["in_group_total"].sum()
#             total_pos_correct = val_outputs["pos_correct"].sum()
#             total_pos = val_outputs["pos_total"].sum()
#             total_in_group_pos_correct = val_outputs["in_group_pos_correct"].sum()
#             total_in_group_pos = val_outputs["in_group_pos_total"].sum()
#             if self.tb is None: self.tb = self.logger.experiment
#             self.tb.add_scalars(f"val_accuracy/{self.model_id}", {
#                 'total': total_correct/total,
#                 'in_grp': total_in_group_correct/total_in_group,
#                 'out_grp(pos)': (total_correct-total_in_group_correct)/(total-total_in_group),
#                 'pos': total_pos_correct/total_pos,
#                 'neg(in_grp)': (total_correct-total_pos_correct)/(total-total_pos),
#                 'pos_in_grp': total_in_group_pos_correct/total_in_group_pos,
                
#             }, self.current_epoch)
#             for group_repr in [k for k in val_outputs.keys() if "custom_group_" in k and "_correct" in k]:
#                 total_group_correct = val_outputs[f"{group_repr}"].sum()
#                 total_group = val_outputs[f"{group_repr.replace('_correct', '_total')}"].sum()
#                 self.tb.add_scalars(f"val_accuracy/{self.model_id}", {
#                     group_repr.replace("_correct", "").replace("custom_group_", ""): total_group_correct/total_group,
#                 }, self.current_epoch)
#             # mlm
#             if self.use_mlm:
#                 total_mlm_correct = val_outputs['mlm_correct_token'].sum()
#                 total_mlm_masked_token = val_outputs['mlm_total_token'].sum()
#                 epoch_mlm_loss = (val_outputs['mlm_loss'] * val_outputs['mlm_total_token']).sum() / (total_mlm_masked_token + 1e-8)
#                 mlm_perplexity_val = torch.exp(epoch_mlm_loss)
#                 mlm_accuracy_val = total_mlm_correct / total_mlm_masked_token
#                 # self.tb.add_scalars(f"val_mlm/{self.model_id}", {
#                 #     'perplexity': mlm_perplexity_val,
#                 #     'accuracy': mlm_accuracy_val,
#                 # }, self.current_epoch)

#         # train vs val
#         if self.all_train_step_outputs != []:
#             tr_outputs = self.all_train_step_outputs
#             tr_outputs = self.all_gather(tr_outputs)
#             tr_outputs = {k: torch.cat([output[k] for output in tr_outputs], dim=0) for k in tr_outputs[0].keys()}
#             total_correct_train = tr_outputs["correct"].sum()
#             total_train = tr_outputs["total"].sum()
#             if self.tb is None: self.tb = self.logger.experiment
#             self.tb.add_scalars(f"accuracy/{self.model_id}", {
#                 'val': total_correct/total,
#                 'train': total_correct_train/total_train,
#             }, self.current_epoch)
#             # mlm
#             if self.use_mlm:
#                 total_mlm_correct_train = tr_outputs['mlm_correct_token'].sum()
#                 total_mlm_masked_token_train = tr_outputs['mlm_total_token'].sum()
#                 epoch_mlm_loss_train = (tr_outputs['mlm_loss'] * tr_outputs['mlm_total_token']).sum() / (total_mlm_masked_token_train + 1e-8)
#                 mlm_perplexity_train = torch.exp(epoch_mlm_loss_train)
#                 mlm_accuracy_train = total_mlm_correct_train / total_mlm_masked_token_train
#                 # self.tb.add_scalars(f"train_mlm/{self.model_id}", {
#                 #     'perplexity': mlm_perplexity_train,
#                 #     'accuracy': mlm_accuracy_train,
#                 # }, self.current_epoch)
#                 self.tb.add_scalars(f"mlm_perplexity/{self.model_id}", {
#                     'val': mlm_perplexity_val,
#                     'train': mlm_perplexity_train,
#                 }, self.current_epoch)
#                 self.tb.add_scalars(f"mlm_accuracy/{self.model_id}", {
#                     'val': mlm_accuracy_val,
#                     'train': mlm_accuracy_train,
#                 }, self.current_epoch)
#         # reset
#         self.all_train_step_outputs = []
#         self.all_val_step_outputs = []
#         # clear cache
#         torch.cuda.empty_cache()


#     def configure_optimizers(self):
#         # different learning rate
#         esm_params = [p for n, p in self.named_parameters() if ".encoder." in n]
#         classifier_params = [p for n, p in self.named_parameters() if ".classifier." in n]   
#         mlm_params = [p for n, p in self.named_parameters() if ".mlm_head." in n]
#         other_params = [p for n, p in self.named_parameters() if ".classifier." not in n and ".mlm_head." not in n and ".encoder." not in n]
#         optimizer = torch.optim.Adam([
#             {'params': esm_params, 'lr': self.get('training_cfg', {}).get('lr_esm', self.training_cfg.lr)},
#             {'params': classifier_params, 'lr': self.get('training_cfg', {}).get('lr_classifier', self.training_cfg.lr)},
#             {'params': mlm_params, 'lr': self.get('training_cfg', {}).get('lr_mlm_head', self.training_cfg.lr)},
#             {'params': other_params, 'lr': self.training_cfg.lr},
#         ])
#         # warmup scheduler
#         scheduler = torch.optim.lr_scheduler.LinearLR(optimizer,
#                                                       start_factor=self.training_cfg.warmup_init_factor,
#                                                       total_iters=self.training_cfg.warmup_steps,
#                                                       )
#         return [optimizer], [scheduler]

